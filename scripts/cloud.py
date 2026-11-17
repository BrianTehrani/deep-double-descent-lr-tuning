#!/usr/bin/env python3
"""Connect to the team's Jetstream2 GPU instance through the course `js2` helper (run inside WSL).

Built-in safety rules:
- Always passes the instance name, and checks it exists first. `js2` otherwise falls back to "the
  only instance", and this allocation holds other teams' machines.
- Will only launch, start, stop or kill the team instance (DD_INSTANCE, default double-descent).
- Anything that spends credits (launch, start) needs --yes.
- `smoke` brings the instance up inside its try block and shelves it in `finally`, but only if it
  was the one that started it (it will not shelve a machine a teammate is using).
- Refuses to push if a secret-looking file (clouds.yaml, SSH keys, .env, *.pem) would be uploaded.
- Every billed interval is appended to compute_ledger.csv (estimated credits = rate x hours).

Commands:
  check                    read-only: credentials, key, instance status
  up --flavor F --yes      launch (no volume) if missing, or unshelve if shelved
  setup                    create ~/venv on the instance (torch, torchvision, numpy, matplotlib, pytest); fails without a GPU
  push                     js2 push-code (source files only), after a secret scan
  run CMD...               run CMD in the project dir on the instance (venv active, PYTHONPATH=src)
  detach NAME CMD...       run CMD in tmux session NAME, logging to logs/NAME.log on the instance
  wait NAME                wait for tmux session NAME to end, then shelve
  pull [SUBPATH]           js2 pull-results (default: results)
  down                     shelve (stops billing) and record the interval in the ledger
  smoke --flavor F --yes   up, setup, push, GPU check, unit tests, tiny sweep, pull, down
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSTANCE = os.environ.get("DD_INSTANCE", "double-descent")   # the team's instance (launched by a teammate)
REMOTE_DIR = "/home/ubuntu/CSCI-567-Proj"   # must match EXP_REMOTE in .js2.conf
REMOTE_VENV = "/home/ubuntu/venv"           # outside REMOTE_DIR so pull-results never copies it
REMOTE_DATA = "/home/ubuntu/data"           # same reason
RATES = {"g3.medium": 16, "g3.large": 32, "g3.xl": 64, "g5.xl": 128}  # credits per hour
ALIASES = {"a100-10": "g3.medium", "a100-20": "g3.large", "a100": "g3.xl", "h100": "g5.xl"}
STATE = REPO / ".cloud_state.json"
LEDGER = REPO / "compute_ledger.csv"
PUSHED = ("*.py", "*.sh", "*.md", "*.txt", "*.toml", "*.cfg", "*.yaml", "*.yml")   # js2 push-code patterns
SECRETS = ("*clouds.yaml*", "*clouds.yml*", "id_rsa*", "id_ed25519*", "id_ecdsa*", "*.pem", "*.key", ".env*", "*secret*", "*token*")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "data"}


def js2(*args, capture=False, check=True, timeout=None) -> subprocess.CompletedProcess:
    cmd = ["js2", *args]
    print("+", shlex.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO, text=True, capture_output=capture, check=check, timeout=timeout)


def instances() -> dict:
    rows = {}
    for line in js2("list", capture=True).stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            rows[parts[0]] = {"status": parts[1], "flavor": parts[2], "ip": parts[3]}
    return rows


def mine() -> dict | None:
    return instances().get(INSTANCE)


def require_mine(active=True) -> dict:
    cur = mine()
    if cur is None:
        sys.exit(f"{INSTANCE} does not exist; refusing (js2 would fall back to another instance)")
    if active and cur["status"] != "ACTIVE":
        sys.exit(f"{INSTANCE} is {cur['status']}, not ACTIVE; run `cloud.py up --yes` first")
    return cur


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _record_start(flavor: str, purpose: str):
    if not STATE.exists():
        STATE.write_text(json.dumps({"start": _now(), "flavor": flavor, "purpose": purpose}))


def _record_stop():
    if not STATE.exists():
        return
    st = json.loads(STATE.read_text())
    hours = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(st["start"])).total_seconds() / 3600
    rate = RATES.get(st["flavor"], 0)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["start_utc", "stop_utc", "instance", "flavor", "hours", "est_credits", "purpose"])
        w.writerow([st["start"], _now(), INSTANCE, st["flavor"], f"{hours:.3f}", f"{hours * rate:.1f}", st["purpose"]])
    STATE.unlink()
    print(f"ledger: {hours:.2f} h on {st['flavor']} = about {hours * rate:.1f} credits")


def up(flavor: str, yes: bool, purpose: str = "manual") -> bool:
    """Bring the instance up. Returns True if this call started it (so the caller may shelve it)."""
    fid = ALIASES.get(flavor, flavor)
    cur = mine()
    if cur and cur["status"] == "ACTIVE":
        print(f"{INSTANCE} already ACTIVE ({cur['flavor']})")
        _record_start(cur["flavor"], purpose)
        return False
    if cur and cur["status"] == "ERROR":
        sys.exit(f"{INSTANCE} is in ERROR. Inspect with `js2 status {INSTANCE}`, then `cloud.py kill --yes`.")
    if cur and not (cur["status"].startswith("SHELVED") or cur["status"] == "SHUTOFF"):
        sys.exit(f"{INSTANCE} is {cur['status']}; not touching it")
    action = "launch" if cur is None else "start"
    if not yes:
        sys.exit(f"would {action} {INSTANCE} on {fid} at {RATES.get(fid, '?')} credits/hour; rerun with --yes")
    _record_start(fid if cur is None else cur["flavor"], purpose)   # before the call, so a hang is still billed
    if cur is None:
        js2("launch", INSTANCE, flavor, "none", timeout=2400)   # js2 waits up to 900 s ACTIVE + 900 s SSH
    else:
        js2("start", INSTANCE, timeout=2400)
    cur = mine()
    if not cur or cur["status"] != "ACTIVE":
        raise RuntimeError(f"{INSTANCE} did not become ACTIVE: {cur}")
    return True


def down():
    cur = mine()
    if cur is None:
        print(f"{INSTANCE} does not exist")
    elif cur["status"] in ("ACTIVE", "SHUTOFF"):
        js2("stop", INSTANCE, timeout=900)
    else:
        print(f"{INSTANCE} is {cur['status']}; nothing to shelve")
    _record_stop()


def local_git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def remote_script(cmd: str, git: str = "unknown") -> str:
    """The shell line run on the instance. mkdir first: on a fresh machine the folder does not exist yet."""
    return (f"mkdir -p {REMOTE_DIR} && cd {REMOTE_DIR} && export DD_DATA={REMOTE_DATA} PYTHONPATH=src DD_GIT={git} && "
            f"if [ -f {REMOTE_VENV}/bin/activate ]; then . {REMOTE_VENV}/bin/activate; fi && {cmd}")


def join_command(parts: list[str]) -> str:
    """`run 'a; b'` passes one shell string through as is; `run python -c 'print(1)'` keeps each argument's quoting."""
    return parts[0] if len(parts) == 1 else shlex.join(parts)


def remote(cmd: str, check=True, timeout=None):
    require_mine()
    return js2("ssh", INSTANCE, f"bash -lc {shlex.quote(remote_script(cmd, local_git()))}", check=check, timeout=timeout)


SETUP = f"""set -e
mkdir -p {REMOTE_DIR} {REMOTE_DATA}
free_gb=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
echo "root disk free: ${{free_gb}} GB"
[ "$free_gb" -ge 6 ] || {{ echo "less than 6 GB free; aborting setup" >&2; exit 1; }}
command -v uv >/dev/null || [ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x {REMOTE_VENV}/bin/python ] || uv venv -q {REMOTE_VENV}
uv pip install -q --python {REMOTE_VENV}/bin/python torch torchvision numpy matplotlib pytest
{REMOTE_VENV}/bin/python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok, torch.cuda.get_device_name(0) if ok else '-'); sys.exit(0 if ok else 'CUDA not available: torch/driver mismatch')"
df -h / | tail -1
"""


def setup():
    require_mine()
    js2("ssh", INSTANCE, f"bash -c {shlex.quote(SETUP)}", timeout=1800)


def secret_scan() -> list[str]:
    """Files that js2 push-code would upload and that look like secrets."""
    hits = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".venv")]
        for f in files:
            if any(fnmatch.fnmatch(f, p) for p in PUSHED) and any(fnmatch.fnmatch(f, s) for s in SECRETS):
                hits.append(str(Path(root, f).relative_to(REPO)))
            elif any(fnmatch.fnmatch(f, s) for s in SECRETS[:6]):   # keys and clouds files of any extension
                hits.append(str(Path(root, f).relative_to(REPO)))
    return hits


def push():
    require_mine()
    hits = secret_scan()
    if hits:
        sys.exit(f"refusing to push: secret-looking files in the repo would be uploaded: {hits}")
    js2("push-code", INSTANCE, timeout=600)


def pull(subpath: str):
    require_mine()
    js2("pull-results", INSTANCE, subpath.rstrip("/") + "/", timeout=1800)   # trailing slash: no nested copy


def wait(name: str, poll_s: int = 60):
    require_mine()
    print(f"waiting for tmux session {name!r} to end (polling every {poll_s} s)...", flush=True)
    while remote(f"tmux has-session -t {shlex.quote(name)} 2>/dev/null", check=False).returncode == 0:
        time.sleep(poll_s)
    print(f"session {name!r} ended; shelving", flush=True)
    down()


def smoke(flavor: str, yes: bool, keep: bool):
    started = False
    try:
        started = up(flavor, yes, purpose="smoke test")
        if not started and not keep:
            print("instance was already ACTIVE (maybe a teammate's run): it will not be shelved at the end")
        setup()
        push()
        remote("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv")
        remote("python -m pytest -q", timeout=900)
        remote("python -m ddtest.sweep --dataset mnist --model mlp --widths 8,64 --lrs 1e-3 --seeds 0 "
               "--epochs 20 --device cuda --out results/remote_smoke/runs.jsonl", timeout=1800)
        pull("results/remote_smoke")
        print("smoke test passed; results in results/remote_smoke/")
    finally:
        if keep:
            print(f"--keep given: {INSTANCE} may still be billing. Run `cloud.py down` when done.")
        elif started or (mine() or {}).get("status") == "ERROR":
            down()


def check():
    conf = Path.home() / ".jetstream2" / "js2.conf"
    key = Path.home() / ".ssh" / "id_ed25519"
    print(f"js2.conf: {'ok' if conf.exists() else 'MISSING'}; ssh key: {'ok' if key.exists() else 'MISSING'}")
    local_conf = REPO / ".js2.conf"
    print(f"repo .js2.conf: {'ok' if local_conf.exists() and REMOTE_DIR in local_conf.read_text() else 'MISSING or wrong EXP_REMOTE'}")
    print(f"secret scan: {secret_scan() or 'clean'}")
    rows = instances()
    print(f"{len(rows)} instances visible in the allocation; team instance {INSTANCE!r}: {rows.get(INSTANCE, 'not created')}")
    if STATE.exists():
        print(f"open billing interval: {STATE.read_text()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name in ("up", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--flavor", default="a100-10")
        p.add_argument("--yes", action="store_true")
        if name == "smoke":
            p.add_argument("--keep", action="store_true")
    sub.add_parser("setup")
    sub.add_parser("push")
    p = sub.add_parser("run"); p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("detach"); p.add_argument("name"); p.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("wait"); p.add_argument("name")
    p = sub.add_parser("pull"); p.add_argument("subpath", nargs="?", default="results")
    sub.add_parser("down")
    p = sub.add_parser("kill"); p.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        check()
    elif a.cmd == "up":
        up(a.flavor, a.yes)
    elif a.cmd == "smoke":
        smoke(a.flavor, a.yes, a.keep)
    elif a.cmd == "setup":
        setup()
    elif a.cmd == "push":
        push()
    elif a.cmd == "run":
        remote(join_command(a.command))
    elif a.cmd == "detach":
        cmd = join_command(a.command)
        remote(f"mkdir -p logs && tmux new-session -d -s {shlex.quote(a.name)} "
               f"{shlex.quote(f'{cmd} 2>&1 | tee logs/{a.name}.log')} && tmux ls")
    elif a.cmd == "wait":
        wait(a.name)
    elif a.cmd == "pull":
        pull(a.subpath)
    elif a.cmd == "down":
        down()
    elif a.cmd == "kill":
        require_mine(active=False)
        if not a.yes:
            sys.exit(f"would delete {INSTANCE} and everything on its disk; rerun with --yes")
        js2("kill", INSTANCE)
        _record_stop()


if __name__ == "__main__":
    main()
