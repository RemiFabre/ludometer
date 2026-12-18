"""Supervised training of a net on a weighted mix of corpora (distillation, seed refresh).

    python -m ludometer.train.mixtrain \
        --base runs/big_t/checkpoints/ckpt-000000.pt \
        --data data/cloud/corpus2.npz:0.6 runs/porc_w-p0905-2038/checkpoints/replay.npz:0.4 \
        --steps 20000 --batch-size 1024 --lr 2e-4 --out runs/big_t2

Why this exists next to ``Trainer.pretrain`` and ``finetune``: pretraining
reads one corpus and always starts a fresh net; ``finetune`` mixes a human set
with rehearsal but ignores the search values. This trains any checkpoint (or a
fresh net from ``--config``) on several corpora at once, each sampled with its
own weight, with exactly the trainer's loss (policy CE masked by
``policy_mask``, value MSE against ``(1 - w) * outcome + w * search value`` with
``w = --value-search-weight`` where ``search_mask`` says the row has one, masked
margin MSE), Adam, a cosine learning rate and checkpoints in the normal format,
so ``mcts:<out>/checkpoints/ckpt-XXXXXX.pt`` loads in the gauntlet unchanged.

A held-out slice of each corpus (``--holdout`` rows) is scored at every
checkpoint, so over-fitting shows up in ``<out>/mixtrain.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ludometer.train.net import load_net, make_net, net_config_from_dict, save_checkpoint

__all__ = ["main"]

KEYS = ("states", "policies", "values", "value_mask", "margins", "margin_mask", "policy_mask", "search_values", "search_mask")


class Corpus:
    """One npz held in RAM; rows sampled uniformly; a fixed hold-out tail."""

    def __init__(
        self, path: Path, weight: float, holdout: int, seed: int, policy_only: bool = False
    ) -> None:
        self.path = path
        self.weight = weight
        with np.load(path) as d:
            n = len(d["states"])
            cols = {}
            for k in KEYS:
                if k in d.files:
                    cols[k] = np.ascontiguousarray(d[k])
        ones = np.ones(n, dtype=np.float32)
        cols.setdefault("margins", np.zeros(n, dtype=np.float32))
        cols.setdefault("margin_mask", np.zeros(n, dtype=np.float32))
        cols.setdefault("policy_mask", ones)
        cols.setdefault("search_values", np.zeros(n, dtype=np.float32))
        cols.setdefault("search_mask", np.zeros(n, dtype=np.float32))
        # policy_only: the corpus teaches moves, not values (e.g. expert rows kept
        # only for the experts' side, whose outcomes are mostly wins: a biased sample)
        cols["value_mask"] = np.zeros(n, dtype=np.float32) if policy_only else ones
        if policy_only:
            cols["margin_mask"] = np.zeros(n, dtype=np.float32)
        self.cols = cols
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        h = min(holdout, n // 10)
        self.hold = np.sort(perm[:h])
        self.train = perm[h:]
        self.rng = rng
        self.n = n

    def sample(self, k: int) -> dict[str, np.ndarray]:
        idx = self.train[self.rng.integers(0, len(self.train), size=k)]
        return {key: col[idx] for key, col in self.cols.items()}

    def holdout(self) -> dict[str, np.ndarray]:
        return {key: col[self.hold] for key, col in self.cols.items()}


def losses(net, b: dict[str, np.ndarray], device, w_search: float):
    x = torch.from_numpy(b["states"]).to(device)
    tp = torch.from_numpy(b["policies"]).to(device)
    tv = torch.from_numpy(b["values"]).to(device)
    if w_search > 0:
        sv = torch.from_numpy(b["search_values"]).to(device)
        sw = torch.from_numpy(b["search_mask"]).to(device) * w_search
        tv = (1.0 - sw) * tv + sw * sv
    logits, value, margin, _aux = net.forward_aux(x)
    logp = torch.log_softmax(logits, dim=-1)
    pw = torch.from_numpy(b["policy_mask"]).to(device)
    loss_p = (-(tp * logp).sum(dim=1) * pw).sum() / pw.sum().clamp(min=1.0)
    vw = torch.from_numpy(b["value_mask"]).to(device)
    loss_v = ((value - tv).square() * vw).sum() / vw.sum().clamp(min=1.0)
    loss_m = torch.zeros((), device=device)
    if margin is not None:
        tm = torch.from_numpy(b["margins"]).to(device)
        mw = torch.from_numpy(b["margin_mask"]).to(device)
        loss_m = ((margin - tm).square() * mw).sum() / mw.sum().clamp(min=1.0)
    return loss_p, loss_v, loss_m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ludometer.train.mixtrain")
    p.add_argument("--base", type=Path, help="checkpoint to start from")
    p.add_argument("--config", type=Path, help="fresh net from this configs/*.json instead")
    p.add_argument(
        "--data", nargs="+", required=True,
        help="path.npz[:weight[:policy]] ... (':policy' = no value/margin loss on that corpus)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-min", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--value-search-weight", type=float, default=0.5)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--holdout", type=int, default=20000)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=20261218)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.base:
        net, payload = load_net(args.base, device=args.device)
    else:
        cfg = json.loads(args.config.read_text())
        net = make_net(net_config_from_dict(cfg))
        net.to(device)
    out = args.out
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = (out / "mixtrain.jsonl").open("a", encoding="utf-8")

    corpora = []
    for i, spec in enumerate(args.data):
        path, _, rest = spec.partition(":")
        w, _, flag = rest.partition(":")
        t0 = time.time()
        c = Corpus(Path(path), float(w or 1.0), args.holdout, args.seed + i, flag == "policy")
        corpora.append(c)
        print(f"loaded {path}: {c.n:,} rows (weight {c.weight}) in {time.time() - t0:.0f}s", flush=True)
    total_w = sum(c.weight for c in corpora)
    shares = [c.weight / total_w for c in corpora]
    per = [max(1, round(args.batch_size * s)) for s in shares]
    print(f"rows per batch: {per}", flush=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * frac))

    def evaluate() -> list[dict[str, float]]:
        net.eval()
        res = []
        with torch.no_grad():
            for c in corpora:
                h = c.holdout()
                n = len(h["states"])
                sums = np.zeros(3)
                for s in range(0, n, 4096):
                    chunk = {k: v[s : s + 4096] for k, v in h.items()}
                    lp, lv, lm = losses(net, chunk, device, args.value_search_weight)
                    m = len(chunk["states"])
                    sums += np.array([lp.item(), lv.item(), lm.item()]) * m
                res.append({"corpus": c.path.name, **dict(zip(("p", "v", "m"), (sums / max(1, n)).round(4).tolist()))})
        net.train()
        return res

    def save(step: int) -> None:
        name = f"ckpt-{step:06d}"
        save_checkpoint(
            out / "checkpoints" / f"{name}.pt",
            net,
            extra={"run": out.name, "checkpoint": name,
                   "mixtrain": {"base": str(args.base), "data": args.data, "step": step, "lr": args.lr}},
        )
        ev = evaluate()
        rec = {"step": step, "t": round(time.time() - t_start), "holdout": ev}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    t_start = time.time()
    print(json.dumps({"start": True, "holdout": evaluate()}), flush=True)
    net.train()
    acc = np.zeros(3)
    acc_n = 0
    for step in range(1, args.steps + 1):
        parts = [c.sample(k) for c, k in zip(corpora, per)]
        batch = {k: np.concatenate([b[k] for b in parts]) for k in KEYS}
        lp, lv, lm = losses(net, batch, device, args.value_search_weight)
        loss = lp + args.value_weight * lv + args.margin_weight * lm
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        if step % 100 == 0:
            acc += np.array([lp.item(), lv.item(), lm.item()])
            acc_n += 1
        if step % 1000 == 0:
            rate = step / (time.time() - t_start)
            print(f"step {step} train p/v/m {(acc / max(1, acc_n)).round(4).tolist()} lr {lr_at(step):.2e} {rate:.1f} steps/s", flush=True)
            acc[:] = 0
            acc_n = 0
        if step % args.save_every == 0 or step == args.steps:
            save(step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
