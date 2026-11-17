# Does the Double Descent Peak Survive Learning-Rate Tuning?

*CSCI 567 project, preliminary report (draft for the Nov. 20 review)*

**Paper.** Nakkiran et al. (2019), *Deep Double Descent*. **Claim:** making a network bigger, or
training it longer, can make test error worse before it gets better, and the worst point is where
the model just becomes able to fit its (label-noisy) training data. **Weakness we target:** every
model size is trained with one fixed recipe (e.g. Adam, learning rate 1e-4 for all widths).
**Alternative hypothesis:** much of the peak comes from that untuned learning rate, not from the
interpolation threshold itself, so choosing the learning rate per width should shrink it.

**Experiment.** Sweep width x learning rate x seed. Arm (a) uses the paper-style fixed rate; arm (b)
picks, per width, the rate with the lowest validation error (noisy validation labels; test labels
are never used). Data subset, noisy labels, initial weights and batch order are identical across
arms for a seed, so only the learning rate differs. **Decision rule, fixed before any data:** peak
height H = highest test error in the critical region minus the higher of its two sides; shrinkage
S = 1 - H_tuned / H_fixed. S < 20% supports the paper, S >= 50% supports the alternative, in between
is inconclusive. The alternative counts only if the tuned arm still fits the noisy training labels
at the peak width (otherwise the lower peak is just under-fitting, which the paper also predicts).
Each arm gets its own critical region, so a peak that merely moves is not counted as removed. An
independent code review before any results found correctness and safety issues, all fixed and
covered by 31 unit tests (PLAN.md).

**Preliminary result (toy).** One-hidden-layer MLP on MNIST, 4,000 training and 1,000 validation
images, 20% label noise, Adam, batch 128, 1,000 epochs, 15 widths (2 to 1,024), learning rates
{3e-4, 1e-3 (fixed), 3e-3}, 3 seeds: 135 runs on a laptop GPU, 0 cloud credits, none diverged.

![Test error vs. width](../results/toy_mnist_mlp/fig1_test_vs_width.png)

| | Fixed rate (1e-3) | Tuned per width |
|---|---|---|
| Width where train error first reaches <= 1% | 16 | 24 |
| Peak width / test error | 12 / 0.393 | 16 / 0.324 |
| Peak height H (95% CI) | 0.026 (0.004 to 0.048) | 0.026 (0.019 to 0.043) |
| Shrinkage S (95% CI) | | -1% (-438% to 22%) |

- **The peak survives tuning** (S of about 0), so the toy result supports the paper. It isn't firm
  yet: with 3 seeds the CI is wide.
- **Tuning still helps a lot near the threshold.** The tuned arm lowers test error by 6 to 7 points
  at widths 4 to 16, and by about 0 above width 48. It does this by moving the bump, not flattening
  it. The selected rate (3e-4) fits the noisy labels more slowly. At width 12 it fits 66% of them
  versus 85% for the fixed rate. That shifts the threshold from width 16 to 24 and the peak with
  it, which is what the paper's "effective model complexity" view predicts.
- **Training time matters more than width here.** At width 12, test error is lowest (0.12) around
  epoch 15 and climbs to 0.39 by epoch 1,000 as the noisy labels are memorized. A smaller learning
  rate partly acts like stopping early.

**Limits.** This is an MLP on MNIST, not the paper's ResNet18 on CIFAR-10, and its peak is small
(2.6 points). The tuned arm chose the lowest rate in our grid (3e-4) at every width from 2 to 24,
so the search is too narrow exactly where it matters. 3 seeds give only 10 distinct bootstrap
resamples.

**Next steps.** (1) Add lower rates (1e-4, 3e-5) to the toy grid and use 5 seeds (laptop, free).
(2) Reproduce the paper's Figure 1 (ResNet18, CIFAR-10, 15% noise) on Jetstream2. The pipeline is
tested end to end on the team instance (launch, GPU, tests, sweep, results back, shelve). Credits
used so far: about 2.8 of 10,000. (3) Run the main comparison at that scale with a timed epoch
budget of about 35 A100-hours.

*Compute: laptop GPU (NVIDIA RTX 2000 Ada) and Jetstream2 (Indiana University) through NSF ACCESS
allocation CIS262089.*
