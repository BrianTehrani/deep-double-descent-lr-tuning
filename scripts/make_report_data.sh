#!/usr/bin/env bash
# Analyze the CIFAR-10 grid and refresh the report figures. Run from the repo root after `cloud.py pull`.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PYTHONPATH=src
RUNS=results/cifar10_resnet18/runs.jsonl
OUT=results/cifar10_resnet18/analysis
echo "runs: $(wc -l < "$RUNS")"
python -W ignore -m ddtest.analyze "$RUNS" --baseline-lr 1e-4 --out "$OUT"
python -W ignore -m ddtest.figures "$RUNS" --baseline-lr 1e-4 --summary "$OUT/summary.json" \
  --out report/final/figures --prefix cifar --long results/cifar10_resnet18_long/runs.jsonl
cp "$OUT/fig3_epochwise_heatmap.png" report/final/figures/cifar_epochwise.png
cp "$OUT/fig5_memorization.png" report/final/figures/cifar_memorization.png
echo "figures refreshed in report/final/figures"
