"""Run a width x learning-rate x seed grid and append one JSON line per finished run.

Resumable: runs already present in --out are skipped, so an interrupted sweep (or a shelved cloud
instance) loses at most the runs in progress.

Example (toy, local GPU):
  python -m ddtest.sweep --dataset mnist --model mlp --widths 2,4,8,16,32 --lrs 3e-4,1e-3,3e-3 \
      --seeds 0,1,2 --epochs 300 --out results/toy/runs.jsonl --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields
from pathlib import Path

from .train import RunConfig

_DATA_CACHE: dict = {}


def _key(cfg: dict) -> str:
    """Every setting except the device identifies a run, so changing any flag never skips work."""
    return json.dumps({k: (float(v) if k == "lr" else v) for k, v in sorted(cfg.items()) if k != "device"})


def _job(cfg_dict: dict) -> dict:
    # Imported here so each spawned worker initializes CUDA itself.
    from . import data as data_mod
    from .train import run

    cfg = RunConfig(**cfg_dict)
    dkey = (cfg.dataset, cfg.n_train, cfg.n_val, cfg.noise, cfg.seed)
    if dkey not in _DATA_CACHE:
        _DATA_CACHE[dkey] = data_mod.load(cfg.dataset, cfg.n_train, cfg.n_val, cfg.noise, data_seed=cfg.seed)
    return run(cfg, _DATA_CACHE[dkey])


def _git_commit() -> str:
    if os.environ.get("DD_GIT"):   # set by scripts/cloud.py: js2 push-code does not copy .git
        return os.environ["DD_GIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).parent).decode().strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--widths", required=True, help="comma-separated widths")
    ap.add_argument("--lrs", required=True, help="comma-separated learning rates")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    for f in fields(RunConfig):
        if f.name in ("width", "lr", "seed"):
            continue
        if f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name.replace('_', '-')}", action="store_true", default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=typ, default=f.default)
    a = ap.parse_args(argv)

    base = {f.name: getattr(a, f.name) for f in fields(RunConfig) if f.name not in ("width", "lr", "seed")}
    jobs = [dict(base, width=int(w), lr=float(lr), seed=int(s))
            for s in a.seeds.split(",") for lr in a.lrs.split(",") for w in a.widths.split(",")]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(_key(json.loads(line)["config"]))
    todo = [j for j in jobs if _key(j) not in done]
    print(f"{len(jobs)} runs in grid, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)

    meta = {"git": _git_commit(), "host": platform.node()}

    # Download once here; parallel workers downloading into the same folder could corrupt files.
    if todo and todo[0]["dataset"] in ("mnist", "cifar10"):
        from . import data as data_mod
        data_mod.load(todo[0]["dataset"], todo[0]["n_train"], todo[0]["n_val"], todo[0]["noise"], data_seed=0)

    def write(rec):
        rec.update(meta)
        with out.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        c, f = rec["config"], rec["final"]
        print(f"w={c['width']:>4} lr={c['lr']:.0e} seed={c['seed']}  train_err={f['train_err']:.3f} "
              f"test_err={f['test_err']:.3f}  ({rec['time_s']:.0f}s)", flush=True)

    failed = []

    def report_failure(job, err):
        failed.append(job)
        print(f"FAILED w={job['width']} lr={job['lr']:.0e} seed={job['seed']}: {err!r}", flush=True)

    if a.workers <= 1:
        for j in todo:
            try:
                write(_job(j))
            except Exception as err:  # keep going: one bad run must not cost the rest of the sweep
                report_failure(j, err)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(_job, j): j for j in todo}
            for fut in as_completed(futs):
                try:
                    write(fut.result())
                except Exception as err:
                    report_failure(futs[fut], err)
    if failed:
        print(f"{len(failed)} runs failed; rerun the same command to retry them", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
