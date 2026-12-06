#!/usr/bin/env bash
# Grid batch 2 (seeds 3,4) + long-training check on double-descent (a100-10), with three safeguards
# added after batch 1's watcher died and the instance idled ~103 h (~1,650 credits):
#   1. hard cap: the instance powers itself off after HARD_CAP_MIN minutes no matter what
#      (a stopped instance bills 50%, a shelved one 0%);
#   2. the remote job powers the instance off GRACE_MIN minutes after it ends, giving this watcher
#      time to pull results and shelve;
#   3. this watcher is launched as its own Windows process (scripts/launch_batch2.ps1), not as a
#      child of the Claude session, and logs to logs/batch2_watcher.log.
# Any error before the job starts shelves the instance immediately (trap).
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PATH="$HOME/bin:$PATH"
command -v js2 >/dev/null || { echo "js2 not found" >&2; exit 1; }
HARD_CAP_MIN=${HARD_CAP_MIN:-960}   # 16 h; expected job length about 14 h
GRACE_MIN=${GRACE_MIN:-20}
NAME=batch2
C="python scripts/cloud.py"
trap 'echo "$(date) watcher exiting: pull and shelve"; $C pull results/cifar10_resnet18 || true; $C pull results/cifar10_resnet18_long || true; $C down || true' EXIT

echo "$(date) bringing up double-descent (a100-10, 16 credits/h)"
$C up --flavor a100-10 --yes
$C push
$C run "sudo -n true" || { echo "no passwordless sudo on the instance: cannot arm the shutdown timers; aborting" >&2; exit 1; }
$C run "sudo -n shutdown -h +$HARD_CAP_MIN 'hard cap from batch2.sh'"
echo "$(date) hard cap armed: instance powers off in $HARD_CAP_MIN min"
$C run "python -m pytest -q 2>&1 | tail -2"

GRID="--dataset cifar10 --model resnet18 --noise 0.15 --augment --amp --n-train 10000 --n-val 5000"
MAIN="python -m ddtest.sweep $GRID --lrs 1e-5,3e-5,1e-4,3e-4,1e-3 --seeds 3,4 --epochs 500 --n-evals 25 --out results/cifar10_resnet18/runs.jsonl"
SMALL="$MAIN --widths 2,4,6,8,10,12,16,24 --workers 4"
WIDE="$MAIN --widths 32,64 --workers 1"
LONG="python -m ddtest.sweep $GRID --lrs 1e-4,1e-3 --seeds 0,1,2 --epochs 1500 --n-evals 30 --widths 8,10,12 --workers 4 --out results/cifar10_resnet18_long/runs.jsonl"
# each sweep runs twice: the second call retries failed runs (finished ones are skipped)
JOB="($SMALL || $SMALL; $WIDE || $WIDE; $LONG || $LONG) 2>&1 | grep --line-buffered -v '%'; sudo -n shutdown -h +$GRACE_MIN 'batch2 finished'"
$C detach "$NAME" "$JOB"
echo "$(date) job started"

while $C run "tmux has-session -t $NAME 2>/dev/null" >/dev/null 2>&1; do
  sleep 300
  n=$($C run "cat results/cifar10_resnet18/runs.jsonl results/cifar10_resnet18_long/runs.jsonl 2>/dev/null | wc -l" 2>/dev/null | tail -1 || echo "?")
  echo "$(date +%m-%d\ %H:%M) total run records on instance: $n (batch 1 = 150; target 150 + 100 + 18)"
done
echo "$(date) job ended"
$C run "tail -4 logs/$NAME.log" || true
