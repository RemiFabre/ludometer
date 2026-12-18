"""Agent specs -> instances, shared by the GUI, arena, and eval.

Spec strings:
    "random" | "greedy" | "heuristic"
    "mcts:<checkpoint_path>?sims=<n>"   (neural agent; requires ludometer.train)
    "best?sims=<n>"                     (highest-Elo checkpoint on disk)

Both neural specs also take ``&think=<seconds>``: a per-move wall-clock budget
for the search, which the GUI uses to give the AI real thinking time. It is
off by default, so the trainer and the arena keep searching a fixed sim count.

``best`` resolves at load time by scanning ``runs/*/elo.jsonl`` for the
highest-rated checkpoint whose ``.pt`` file still exists, so "play the strongest
model" keeps working while a run is training: every new game picks up the newest
strongest checkpoint. The resolved choice is attached to the agent as
``agent.spec_info`` (kind/path/run/checkpoint/elo/sims) so the GUI can tell the
human who they are facing.

``load_agent`` raises ``ValueError`` for anything it cannot parse and lets the
underlying error through for a checkpoint that exists but cannot be loaded, so
callers (the GUI) can show the reason verbatim.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, NamedTuple

from ludometer.agents.greedy import GreedyAgent
from ludometer.agents.heuristic import HeuristicAgent
from ludometer.agents.random_agent import RandomAgent

__all__ = [
    "BASELINES",
    "BEST_SIMS",
    "BEST_SPEC",
    "DEFAULT_SIMS",
    "BestCheckpoint",
    "find_best_checkpoint",
    "load_agent",
    "runs_dir",
]

BASELINES = ("random", "greedy", "heuristic")
DEFAULT_SIMS = 200
BEST_SPEC = "best"
BEST_SIMS = 400  # a human-vs-AI game wants strength; the arena wants throughput
RUNS_ENV = "LUDOMETER_RUNS_DIR"

# repo layout: <root>/ludometer/agents/registry.py and <root>/runs/
_REPO_ROOT = Path(__file__).resolve().parents[2]


class BestCheckpoint(NamedTuple):
    """The highest-Elo checkpoint found on disk."""

    path: Path
    elo: float
    run: str
    ckpt: str


def runs_dir() -> Path:
    """Where runs live: ``$LUDOMETER_RUNS_DIR`` if set, else ``<repo>/runs``."""
    override = os.environ.get(RUNS_ENV)
    return Path(override).expanduser() if override else _REPO_ROOT / "runs"


def find_best_checkpoint(root: str | os.PathLike[str] | None = None) -> BestCheckpoint:
    """Best rated checkpoint under ``root`` (default :func:`runs_dir`).

    Scans every ``<root>/*/elo.jsonl``, keeps the highest ``elo`` whose
    ``checkpoints/<ckpt>.pt`` exists, and returns ``(path, elo, run, ckpt)``.
    Unparsable or half-written JSONL lines are skipped — the trainer appends to
    these files while we read them. Raises ``FileNotFoundError`` when nothing
    usable is there yet.
    """
    base = Path(root).expanduser() if root is not None else runs_dir()
    best: BestCheckpoint | None = None
    logs = sorted(base.glob("*/elo.jsonl")) if base.is_dir() else []
    for log in logs:
        run_dir = log.parent
        try:
            lines = log.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a torn last line while the trainer appends
            if not isinstance(record, dict):
                continue
            name = record.get("ckpt")
            elo = record.get("elo")
            if not isinstance(name, str) or not name:
                continue
            if isinstance(elo, bool) or not isinstance(elo, (int, float)):
                continue
            if best is not None and float(elo) <= best.elo:
                continue
            path = run_dir / "checkpoints" / f"{name}.pt"
            if not path.is_file():
                continue
            best = BestCheckpoint(path, float(elo), run_dir.name, name)
    if best is None:
        raise FileNotFoundError(
            f"no rated checkpoints found under {base} — train a run first "
            "(uv run ludometer-train ...) or pick a baseline opponent; "
            "'best' needs a runs/<run>/elo.jsonl entry whose "
            "checkpoints/<ckpt>.pt is still on disk"
        )
    return best


def _parse_options(query: str, default_sims: int) -> tuple[int, float | None]:
    """Read ``sims=<n>`` and the optional ``think=<seconds>`` out of a spec query.

    ``think`` is the GUI's per-move time budget: with it set the search runs
    until the clock is spent and ``sims`` is only an upper bound.
    """
    sims, think, _engine = _parse_options_engine(query, default_sims)
    return sims, think


def _parse_options_engine(
    query: str, default_sims: int
) -> tuple[int, float | None, str | None]:
    """``_parse_options`` plus ``engine=python|rust`` (the search implementation)."""
    sims = default_sims
    think: float | None = None
    engine: str | None = None
    for part in query.split("&"):
        if not part:
            continue
        key, _, value = part.partition("=")
        if key == "sims":
            try:
                sims = int(value)
            except ValueError:
                raise ValueError(f"sims must be an integer, got {value!r}") from None
            if sims < 1:
                raise ValueError(f"sims must be >= 1, got {sims}")
        elif key == "think":
            try:
                think = float(value)
            except ValueError:
                raise ValueError(f"think must be a number, got {value!r}") from None
            if think < 0:
                raise ValueError(f"think must be >= 0, got {think}")
        elif key == "engine":
            if value not in ("python", "rust"):
                raise ValueError(f"engine must be python or rust, got {value!r}")
            engine = value
        else:
            raise ValueError(
                f"unknown option {key!r} (only sims=, think= and engine= are supported)"
            )
    return sims, think, engine


def _parse_sims(query: str, default: int) -> int:
    """Back-compat shim: just the ``sims=`` value."""
    return _parse_options(query, default)[0]


def _load_hybrid(spec: str, seed: int | None):
    """``hybrid:<opening ckpt>|<main ckpt>?k=<n|all>&temp=<t>&sims=&think=&engine=``."""
    rest = spec[len("hybrid:") :]
    paths, _, query = rest.partition("?")
    opening_path, sep, main_path = paths.partition("|")
    if not sep or not opening_path or not main_path:
        raise ValueError("hybrid spec needs two checkpoints: hybrid:<opening>|<main>?k=3")
    k: int | None = 3
    temperature = 0.0
    main_query = []
    for part in query.split("&"):
        if not part:
            continue
        key, _, value = part.partition("=")
        if key == "k":
            k = None if value == "all" else int(value)
        elif key == "temp":
            temperature = float(value)
        else:
            main_query.append(part)
    sims, think, engine = _parse_options_engine("&".join(main_query), DEFAULT_SIMS)
    from ludometer.agents.hybrid import HybridOpeningAgent, PolicyAgent
    from ludometer.train.mcts_agent import MCTSAgent, _cached_net  # lazy: needs torch

    opening = PolicyAgent(_cached_net(opening_path, "cpu"), temperature=temperature, seed=seed)
    extra = {} if engine is None else {"engine": engine}
    main = MCTSAgent.from_checkpoint(main_path, sims=sims, seed=seed, **extra)
    main.set_time_budget(think)
    agent = HybridOpeningAgent(opening, main, k=k, name=f"hybrid:k={'all' if k is None else k}")
    agent.spec_info = {"kind": "hybrid", "spec": spec, "k": k, "opening": opening_path, "main": main_path,
                       "sims": sims, "think_s": think, "engine": main.engine, "temperature": temperature}
    return agent


def load_agent(spec: str, seed: int | None = None):
    """Build the agent described by ``spec`` (see the module docstring)."""
    if not isinstance(spec, str):
        raise TypeError(f"agent spec must be a string, got {type(spec).__name__}")
    spec = spec.strip()
    # the baselines take `seed` as a plain int; None means "system entropy"
    kwargs = {} if seed is None else {"seed": int(seed)}
    if spec == "random":
        return RandomAgent(**kwargs)
    if spec == "greedy":
        return GreedyAgent(**kwargs)
    if spec == "heuristic":
        return HeuristicAgent(**kwargs)
    if spec == BEST_SPEC or spec.startswith(BEST_SPEC + "?"):
        sims, think = _parse_options(spec.partition("?")[2], BEST_SIMS)
        best = find_best_checkpoint()
        from ludometer.train.mcts_agent import MCTSAgent  # lazy: needs torch

        agent = MCTSAgent.from_checkpoint(
            best.path, sims=sims, seed=seed, name=f"best:{best.ckpt}"
        )
        agent.set_time_budget(think)
        agent.spec_info = {
            "kind": "best",
            "spec": spec,
            "resolved_spec": f"mcts:{best.path}?sims={sims}",
            "path": str(best.path),
            "run": best.run,
            "checkpoint": best.ckpt,
            "elo": best.elo,
            "sims": sims,
            "think_s": think,
        }
        return agent
    if spec.startswith("hybrid:"):
        return _load_hybrid(spec, seed)
    if spec.startswith("mcts:"):
        rest = spec[len("mcts:") :]
        path, _, query = rest.partition("?")
        if not path:
            raise ValueError("mcts spec needs a checkpoint path: mcts:<path>?sims=<n>")
        # ``fpu=parent`` (2026-12-18): the search values untried moves at the node's
        # mean minus 0.2 (MCTSConfig.fpu_parent) instead of the constant 0.
        # ``cfg.<field>=<value>``: any other MCTSConfig number (c_puct, fpu_reduction,
        # ...), for search-setting matches.
        from dataclasses import fields as _fields
        from dataclasses import replace as _replace

        from ludometer.train.mcts import MCTSConfig as _MC

        parts = [q for q in query.split("&") if q]
        overrides: dict[str, Any] = {}
        if "fpu=parent" in parts:
            overrides["fpu_parent"] = True
        types = {f.name: f.type for f in _fields(_MC)}
        for q in parts:
            if q.startswith("cfg."):
                key, _, value = q[4:].partition("=")
                if key not in types or key == "sims":
                    raise ValueError(f"unknown search setting {key!r}")
                t = str(types[key])
                overrides[key] = (value in ("1", "true", "True")) if t in ("bool", "<class 'bool'>") else (
                    int(value) if t in ("int", "<class 'int'>") else float(value))
        query = "&".join(q for q in parts if q != "fpu=parent" and not q.startswith("cfg."))
        sims, think, engine = _parse_options_engine(query, DEFAULT_SIMS)
        from ludometer.train.mcts_agent import MCTSAgent  # lazy: needs torch

        extra = {} if engine is None else {"engine": engine}
        agent = MCTSAgent.from_checkpoint(path, sims=sims, seed=seed, **extra)
        if overrides:
            agent.mcts.config = _replace(agent.mcts.config, **overrides)
        agent.set_time_budget(think)
        agent.spec_info = {
            "kind": "mcts",
            "spec": spec,
            "resolved_spec": spec,
            "path": path,
            "checkpoint": Path(path).stem,
            "sims": sims,
            "think_s": think,
            "engine": agent.engine,
        }
        return agent
    raise ValueError(
        f"unknown agent spec: {spec!r}; expected one of {', '.join(BASELINES)}, "
        f"{BEST_SPEC}[?sims=<n>] or mcts:<checkpoint>?sims=<n>"
    )
