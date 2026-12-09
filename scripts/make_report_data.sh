#!/usr/bin/env bash
# Analyze the CIFAR-10 grid and refresh the report figures. Run from the repo root after `cloud.py pull`.
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
export PYTHONPATH=src
RUNS=results/cifar10_resnet18/runs.jsonl
FILL=results/cifar10_resnet18_fill/runs.jsonl     # follow-up widths 3, 5, 7 (rates 1e-4 and 1e-3 only)
OUT=results/cifar10_resnet18/analysis             # planned grid only (pre-registered)
OUTF=results/cifar10_resnet18/analysis_with_fill  # planned grid plus follow-up: the report's figures and table
echo "runs: $(wc -l < "$RUNS") main, $(wc -l < "$FILL") follow-up"
python -W ignore -m ddtest.analyze "$RUNS" --baseline-lr 1e-4 --out "$OUT"
python -W ignore -m ddtest.analyze "$RUNS" "$FILL" --baseline-lr 1e-4 --out "$OUTF"
python -W ignore -m ddtest.figures "$RUNS" "$FILL" --baseline-lr 1e-4 --summary "$OUTF/summary.json" \
  --out report/final/figures --prefix cifar --long results/cifar10_resnet18_long/runs.jsonl
python -W ignore scripts/analyze_fill.py
cp "$OUT/fig3_epochwise_heatmap.png" report/final/figures/cifar_epochwise.png
cp "$OUT/fig5_memorization.png" report/final/figures/cifar_memorization.png
# toy experiment figure (appendix), in the same style as the main figure
python -W ignore - <<'PY'
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddtest import analyze, figures
s = analyze.summarize(analyze.load_runs(["results/toy_mnist_mlp/runs.jsonl"]), 1e-3)
figures._style(plt)
figures.fig_main(s, Path("report/final/figures"), "toy", show_fit=True, size=(5.5, 3.0),
                 ticks=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], arm_labels={"baseline": "fixed rate (1e-3)"})
PY
echo "figures refreshed in report/final/figures"
