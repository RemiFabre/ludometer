"""Search every decision of the expert games on the Rust tree; write training rows.

    python -m ludometer.cloud.label_rs --positions data/cloud/bga_positions_20k.json.gz \
        --ckpt runs/porc_w-p0905-2038/checkpoints/ckpt-096768.pt --sims 1024 \
        --device mps --half --out data/cloud/expert_lapis1024.npz [--fpu-parent] [--part 0/4]

The same rows as :func:`ludometer.cloud.label.label_game` (policy target = the
search's visit distribution, value = the game's outcome for the mover, search
value = the root estimate, margins and final walls from the game), but searched
with :class:`ludometer.opening.atlas.RustLabeler` (hundreds of positions in one
forward pass, the tree in Rust) instead of the Python batch labeler, so a GPU
labels the whole corpus in an hour instead of a fleet in a night. The output is
a replay-buffer npz that ``mixtrain`` and ``--pretrain`` read directly.

In a cloud job: ``--net hub:<run>`` fetches the published weights and
``--upload <hub spec>`` puts the npz on the hub under ``labels/``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from ludometer.cloud.label import load_positions, replay_positions
from ludometer.train.selfplay import margin_targets

__all__ = ["main"]


def _net(args):
    import torch

    from ludometer.train.net import load_net, make_net, net_config_from_dict

    if args.ckpt:
        net, _ = load_net(args.ckpt)
        return net
    from ludometer.cloud.hub import fetch_weights, hub_from_spec

    hub = hub_from_spec(args.weights, os.environ.get("HF_TOKEN"))
    with tempfile.TemporaryDirectory() as td:
        got = fetch_weights(hub, args.net.split(":", 1)[1], 0, td)
    if got is None:
        raise SystemExit(f"no weights for {args.net}")
    _v, nc, weights = got
    net = make_net(net_config_from_dict(nc))
    net.load_numpy_state_dict(weights)
    torch.set_num_threads(1)
    return net


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ludometer.cloud.label_rs")
    p.add_argument("--positions", type=Path, required=True)
    p.add_argument("--ckpt", default="", help="local checkpoint")
    p.add_argument("--net", default="", help="hub:<run> (with --weights)")
    p.add_argument("--weights", default="model:RemiFabre/rl-experiment-weights")
    p.add_argument("--sims", type=int, default=1024)
    p.add_argument("--slots", type=int, default=1024, help="positions searched at once")
    p.add_argument("--device", default="mps")
    p.add_argument("--half", action="store_true")
    p.add_argument("--fpu-parent", action="store_true")
    p.add_argument("--c-puct", type=float, default=1.4)
    p.add_argument("--chance-children", type=int, default=4)
    p.add_argument("--part", default="0/1", help="k/n: this job's interleaved slice of the games")
    p.add_argument("--limit", type=int, default=0, help="first N games of the slice (smoke)")
    p.add_argument("--chunk", type=int, default=400, help="games per search batch")
    p.add_argument("--search-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upload", default="", help="hub spec to put the npz on (under labels/)")
    args = p.parse_args(argv)

    from ludometer.opening.atlas import RustLabeler
    from ludometer.train.selfplay_rust import RustBatchEvaluator

    k, n = (int(x) for x in args.part.split("/"))
    games = load_positions(args.positions)[k::n]
    if args.limit:
        games = games[: args.limit]
    net = _net(args)
    evaluator = RustBatchEvaluator(net, device=args.device, half=args.half)
    config = {
        "c_puct": args.c_puct,
        "chance_children": args.chance_children,
        "fpu_parent": bool(args.fpu_parent),
        "fpu_reduction": 0.2,
        "dirichlet_eps": 0.0,
        # Leaves per tree per round (virtual loss): the Python loop over trees is the
        # cost, so 8 leaves per call is ~8x the throughput; ramp keeps the first
        # visits sequential (never more than root visits / 16).
        "search_batch": args.search_batch,
        "search_batch_ramp": 16,
    }
    labeler = RustLabeler(evaluator, config, slots=args.slots, sims=args.sims, seed=args.seed)
    cols: dict[str, list[np.ndarray]] = {k: [] for k in (
        "states", "policies", "values", "margins", "margin_mask", "aux", "aux_mask",
        "policy_mask", "search_values", "search_mask")}
    t0 = time.monotonic()
    skipped = 0
    for start in range(0, len(games), args.chunk):
        block = games[start : start + args.chunk]
        per_game = []
        all_states = []
        for g in block:
            try:
                states, movers, final = replay_positions(g)
            except ValueError:
                skipped += 1
                continue
            per_game.append((g, states, movers, final))
            all_states.extend(states)
        results = labeler.label(all_states)
        if len(results) != len(all_states):
            raise SystemExit("labeler dropped positions")
        at = 0
        for g, states, movers, final in per_game:
            res = results[at : at + len(states)]
            at += len(states)
            t = len(states)
            signs = np.array([1.0 if m == 0 else -1.0 for m in movers], dtype=np.float32)
            walls = [final.wall_summary(0), final.wall_summary(1)]
            aux = np.stack([np.array(walls[m] + walls[1 - m], dtype=np.uint8) for m in movers])
            cols["states"].append(np.stack([s.encode() for s in states]).astype(np.float32))
            cols["policies"].append(np.stack([np.asarray(r["policy"], dtype=np.float32) for r in res]))
            cols["values"].append((g.outcome * signs).astype(np.float32))
            cols["margins"].append(margin_targets(g.scores[0] - g.scores[1], movers))
            cols["margin_mask"].append(np.ones(t, dtype=np.float32))
            cols["aux"].append(np.packbits(aux, axis=1))
            cols["aux_mask"].append(np.ones(t, dtype=np.float32))
            cols["policy_mask"].append(np.ones(t, dtype=np.float32))
            cols["search_values"].append(np.array([float(r["value"]) for r in res], dtype=np.float32))
            cols["search_mask"].append(np.ones(t, dtype=np.float32))
        done = min(start + args.chunk, len(games))
        rows = sum(len(x) for x in cols["values"])
        el = time.monotonic() - t0
        print(f"[label_rs] {done}/{len(games)} games, {rows:,} rows, {labeler.evals:,} evals, "
              f"{labeler.evals / max(el, 1e-9):,.0f} evals/s, {el / 60:.1f} min", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    meta = np.array([len(games) - skipped, sum(len(x) for x in cols["values"]), args.sims, 0, 0], dtype=np.int64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, meta=meta, **out)
    info = {"games": len(games) - skipped, "skipped": skipped, "rows": int(meta[1]), "sims": args.sims,
            "net": args.ckpt or args.net, "fpu_parent": bool(args.fpu_parent), "part": args.part,
            "minutes": round((time.monotonic() - t0) / 60, 1)}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(f"[label_rs] wrote {args.out}: {json.dumps(info)}", flush=True)
    if args.upload:
        from ludometer.cloud.hub import hub_from_spec

        hub = hub_from_spec(args.upload, os.environ.get("HF_TOKEN"))
        hub.put(args.out, f"labels/{args.out.name}")
        print(f"[label_rs] uploaded labels/{args.out.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
