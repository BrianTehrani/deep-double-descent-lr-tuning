# Does the double descent peak survive per-width learning-rate tuning?

Code and data for our USC CSCI 567 project. We test a claim from *Deep Double Descent: Where Bigger
Models and More Data Hurt* (Nakkiran et al., ICLR 2020, [arXiv:1912.02292](https://arxiv.org/abs/1912.02292)).

The paper finds that test error peaks when a network is just able to fit its training labels, and
attributes the peak to that interpolation threshold. Every model size in its experiments uses one
learning rate. We repeat the paper's ResNet18 width sweep on CIFAR-10 with 15% label noise, and
compare that fixed rate with a rate chosen separately for each width on a validation split. The
decision rule was fixed before any data was collected.

**Result in short:** at the paper's rate we find a peak of 0.03 in test error, and tuning the rate
per width roughly halves it (to 0.014, at the tuned rate's own threshold), but our pre-registered
rule cannot decide between the two explanations. The descriptive results point both ways.

**Report:** [`report/final_report.pdf`](report/final_report.pdf) (LaTeX source in `report/final/`).

Team: Brian Tehrani, Leonard Jia, Jayden Soto, Daniel Kirov-Tomilov.

## Layout

| Path | Contents |
|---|---|
| `src/ddtest/` | Data loading with label noise (`data.py`), models (`models.py`), training (`train.py`), sweeps (`sweep.py`), the pre-registered analysis (`analyze.py`), report figures (`figures.py`) |
| `tests/` | Unit tests, including the decision rule on synthetic curves |
| `scripts/` | Cloud helper for Jetstream2 (`cloud.py`), the batch scripts we ran, and `make_report_data.sh` |
| `results/` | Raw results, one JSON line per training run with its full error history |
| `report/final_report.pdf` | The final report |
| `report/final/` | The report's LaTeX source (NeurIPS 2025 style) and figures |
| `PLAN.md` | The test plan and decision rule, written before the main grid ran |

## Reproduce

Requires Python 3.10 or newer and a CUDA GPU for the CIFAR-10 runs.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
python -m pytest -q
```

CIFAR-10 and MNIST download to `data/` on first use.

**Main grid** (10 widths, 5 learning rates, 5 seeds; 250 runs of 500 epochs):

```bash
export PYTHONPATH=src
GRID="--dataset cifar10 --model resnet18 --noise 0.15 --augment --amp --n-train 10000 --n-val 5000"
python -m ddtest.sweep $GRID --widths 2,4,6,8,10,12,16,24,32,64 \
  --lrs 1e-5,3e-5,1e-4,3e-4,1e-3 --seeds 0,1,2,3,4 --epochs 500 --n-evals 25 \
  --workers 4 --out results/cifar10_resnet18/runs.jsonl
```

Finished runs are skipped, so an interrupted sweep can be restarted with the same command. The
1,500-epoch check and the follow-up at widths 3, 5, and 7 use the same settings; see
`scripts/batch2.sh` and `scripts/fill_small.sh`.

**Analysis and figures** (from the results in this repo, no GPU needed):

```bash
bash scripts/make_report_data.sh
```

This writes `results/cifar10_resnet18/analysis/summary.json` (planned grid),
`results/cifar10_resnet18/analysis_with_fill/summary.json` (with the follow-up widths; used in the
report), `results/cifar10_resnet18_fill/summary.json`, and the report figures. Then build the
report from `report/final/` with `pdflatex main`, `bibtex main`, and `pdflatex main` twice.

## Compute

The CIFAR-10 runs used one NVIDIA A100 slice on Jetstream2 through NSF ACCESS allocation CIS262089
(about 129 instance hours). The toy MNIST experiment and the width 3, 5, 7 follow-up ran on a laptop
GPU.
