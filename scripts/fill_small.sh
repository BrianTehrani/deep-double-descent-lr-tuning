#!/usr/bin/env bash
# Follow-up added after the 5-seed results (not part of the pre-registered test): widths 3, 5, 7 at the
# paper's rate (1e-4) and the rate validation picks (1e-3), 5 seeds, same settings as the main grid.
# Question: does 1e-3 have its own peak at its 10% threshold (between widths 4 and 6), as the paper's
# account predicts, or is the peak gone? Runs on the laptop GPU (no credits).
# Then a hardware check: widths 4 and 6, seed 0, both rates, to compare laptop and A100 numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PYTHONPATH=src
GRID="--dataset cifar10 --model resnet18 --noise 0.15 --augment --amp --n-train 10000 --n-val 5000 --epochs 500 --n-evals 25 --lrs 1e-4,1e-3"
OUT=results/cifar10_resnet18_fill
mkdir -p "$OUT"
echo "$(date) start (laptop GPU)"
python -m pytest -q 2>&1 | tail -1
MAIN="python -W ignore -m ddtest.sweep $GRID --widths 3,5,7 --seeds 0,1,2,3,4 --workers 2 --out $OUT/runs.jsonl"
HW="python -W ignore -m ddtest.sweep $GRID --widths 4,6 --seeds 0 --workers 2 --out $OUT/hwcheck.jsonl"
# each sweep runs twice: the second call retries failed runs (finished ones are skipped)
($MAIN || $MAIN; $HW || $HW) 2>&1 | grep --line-buffered -v '%'
echo "$(date) done: $(wc -l < $OUT/runs.jsonl) main runs, $(wc -l < $OUT/hwcheck.jsonl) check runs"
