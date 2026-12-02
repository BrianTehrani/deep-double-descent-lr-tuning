# Test Plan: Does the Double Descent Peak Survive Learning-Rate Tuning?

## 1. What is being tested

**Paper's claim (Nakkiran et al., 2019):** test error peaks when a model is just able to fit its
training data (the interpolation threshold), and this peak is a property of that threshold.

**Our alternative:** much of the peak comes from training every width with one untuned learning
rate. Tuning the learning rate per width (on validation data only) should shrink the peak a lot.

**The one change:** learning rate chosen per width on a noisy-label validation split. Data,
noisy labels, initialization, batch order, epochs, optimizer (Adam) and weight decay (0) are
identical across arms for a given seed.

## 2. Predictions and decision rule (fixed before running)

| Measurement | Paper right | Alternative right |
|---|---|---|
| Peak shrinkage S with per-width tuned learning rate | S < 20% | S >= 50% |
| Gap (fixed minus tuned test error) by width | small everywhere | largest in the critical region |
| Selected learning rate | baseline is best at most widths | a different rate wins in the critical region |
| Train error at the peak | about 0 | about 0 (sanity check only) |

Definitions (implemented in `src/ddtest/analyze.py`, unit-tested). Each quantity is computed
**separately for each arm**, so a peak that only moves is not mistaken for one that disappears:
- **w\*** = smallest width with seed-mean train error (noisy labels) <= 1%.
- **Critical region** = from the valley (lowest test error below w\*) up to 2 w\*.
- **Peak height H** = max seed-mean test error in the region minus the higher of its two shoulders
  (the valley and the largest width). A curve without a bump gets H <= 0. A region-free "bump"
  measure is reported alongside.
- **S = 1 - H_tuned / H_baseline**. 95% CI by paired bootstrap over seeds, re-selecting the
  learning rate in every resample. A verdict is "firm" only if the CI lies inside one band.
- **Cannot discriminate** if the baseline never interpolates, shows no peak (H or its CI <= 0),
  or the tuned arm never interpolates.
- **Under-fitting guard:** the alternative is supported only if the tuned arm still fits the noisy
  labels (train error <= 1%) at the baseline's peak width. If tuning lowers the peak by choosing a
  rate that does not fit the data there, that is the paper's mechanism (the threshold moved).
- Diverged runs are excluded from means and count as validation error 1.0 in selection. Only seeds
  with a complete grid are used, so both arms average the same seeds.

## 3. Stages

| Stage | Where | Setting | Purpose |
|---|---|---|---|
| 0. Code tests | laptop CPU | synthetic data | unit tests pass (`pytest`) |
| 1. Connection test | Jetstream2 `a100-10` | tiny MNIST sweep | launch, set up, push, run, pull, shelve end to end |
| 2. Toy experiment | laptop GPU (RTX 2000 Ada, 8 GB) | MNIST, 1-hidden-layer MLP, 4,000 train / 1,000 val, 20% label noise, Adam, batch 128, 15 widths x lr {3e-4, 1e-3 (baseline), 3e-3} x 3 seeds | preliminary result, test the pipeline and the decision rule |
| 3. Reproduce Figure 1 | Jetstream2 A100 | ResNet18, CIFAR-10, 15% noise, Adam 1e-4, augmentation, paper's recipe | check our setup reproduces the peak |
| 4. Main experiment | Jetstream2 A100 | Stage 3 setting, lr {3e-5, 1e-4, 3e-4}, 8 widths, 3 seeds (5 near the peak) | the discriminating test |

Stage 3 and 4 epoch counts are set from a timed run in Stage 1 to fit the credit budget (draft
Section 5.6 to 5.7). We cut epochs or data before model size or seeds and report every cut.

## 4. Measurements (logged at ~40 log-spaced epochs per run, `src/ddtest/train.py`)

- Train loss and error on the **noisy** labels (does the model interpolate?).
- Share of noisy-labeled training samples whose wrong label the model reproduces (memorization).
- Train error on the clean-labeled part of the training set.
- Validation loss and error (noisy labels, used only for learning-rate selection).
- Test loss and error (clean labels, never used for selection).
- Parameter count, wall time, device, torch version, git commit, host.

Derived: w\*, critical region, peak width, H for both arms with CIs, S with CI, gap by width,
selected learning rate by width, test error over width x epoch (epoch-wise double descent).

## 5. How the code is checked

- `tests/test_ddtest.py`: label noise rate and always-wrong flips; same seed gives same data and
  init across arms; train/val disjoint; standardization from train only; parameter counts grow
  with width and ResNet18 at k = 64 has ~11.2M parameters; training learns; memorization metric;
  augmentation only moves pixels; analysis picks the learning rate on validation not test; the
  decision rule returns the right verdict on synthetic curves (peak removed, peak kept, no peak).
- Smoke runs on the laptop and on Jetstream2 before any long run.
- Stage 3 reproduction before Stage 4.

## 6. Review log

An independent review of the code (before any results) found and we fixed:
- The tuned arm was scored on the baseline's critical region, which would have read a moved peak
  as a removed one and biased the verdict toward our own hypothesis. Now per arm.
- No check that the tuned arm still fits the data at the peak. Added the under-fitting guard.
- Diverged runs (argmax of NaN logits gives ~90% error) could create a fake peak; mixed settings,
  duplicates and incomplete seeds were silently averaged. Now excluded, rejected or dropped.
- The bootstrap held the selected learning rate fixed (CI too narrow). Now re-selects per resample.
- Sweep resume key ignored several settings; one failed worker discarded finished runs; parallel
  workers could race on the dataset download; remote runs lost the git commit. All fixed.
- Cloud wrapper: it could fall back to another team's instance if ours did not exist, leave our
  instance billing if a launch timed out, shelve a teammate's running job, silently train on CPU,
  push secret files, or nest pulled results. All fixed and the secret scan is unit-tested.

Two of our own findings while writing tests: the original critical region `[w*/2, 2w*]` counted
underfit small widths as a peak, and measuring H against the largest width alone gave a positive
"peak" to a curve that only decreases. Both definitions were tightened before any data was seen.

## 7. Known limits of the toy stage

- An MLP on MNIST is not the paper's setting. It tests the pipeline and gives a first look; it
  cannot confirm or refute the paper's ResNet18 result.
- Three learning rates is a coarse search.
- 3 seeds gives wide confidence intervals; the CI is reported with every number.

## 8. CIFAR-10 grid settings and secondary analysis (declared 2026-12-01, before any grid data)

**Pilot (results/pilot_laptop, results/pilot_a100):**
- At lr 1e-4 on the full 45k training images, width 12 had fit only 61% of the noisy labels after 400 epochs. Interpolating there would take far more than 1,000 epochs (the paper used 4K).
- On a 10k subset, width 12 reaches 0.9% train error at 500 epochs and width 24 reaches it by about 177. So the threshold sits near width 12, as in the paper's Fig. 1.
- On the A100 10 GB slice, one 500-epoch run takes about 6 to 8 minutes at any width.

**Grid (reduced replication of Fig. 1, reported as such):**
- Model and data: PreActResNet18, CIFAR-10, 10,000 training and 5,000 validation images from the training set, 15% label noise, augmentation on.
- Training: Adam, batch 128, no weight decay, 500 epochs, bf16 autocast.
- Widths 2, 4, 6, 8, 10, 12, 16, 24, 32, 64.
- Learning rates 1e-5, 3e-5, 1e-4 (baseline), 3e-4, 1e-3.
- Seeds 0 to 4, run as two batches (0 to 2, then 3 and 4).

**Main analysis:** unchanged (Section 2).

**Secondary analysis ("tuned among fitting rates", `select_lr_fitting` in analyze.py):**
- **Rule:** per width, choose the rate with the lowest seed-mean validation error among the rates whose seed-mean train error is 1% or less there. Widths where no rate fits use the main selection.
- **Why it was added:** with a fixed epoch budget, validation can favor a slow rate that never fits the noise (early stopping in disguise). The main rule's guard then rules that out, so the main analysis alone can never support the alternative in that case. The secondary arm tests the hypothesis exactly as stated: does a better rate *at interpolation* shrink the peak?
- **How it is reported:** with its own H, S, bootstrap CI and decision, always next to the main arm. The main arm is reported first.

**Correction, same day, before any CIFAR-10 grid result existed:**
- **What changed:** the first version of the secondary arm fell back to the main selection at widths where no rate fits. Now widths where no rate fits keep the baseline rate.
- **Why:** on the extended toy grid (375 runs), the main selection picked 3e-5 at those widths. That rate never fits the noise and stops early in effect, so the secondary curve stepped from about 0.14 to about 0.38 at the threshold, a fake peak of 0.23. With the fix, the secondary arm differs from the baseline only where a fitting rate exists.
- **Test:** `test_fitting_arm_has_no_fake_step_when_low_rate_never_fits`.

**Toy result with 5 learning rates and 5 seeds (results/toy_mnist_mlp_ext):**
- Main arm: does not support the alternative. Tuning picks 3e-5, which never fits the noise (train error 0.24 at width 12).
- Secondary arm: S = 0%. The baseline peak (width 12, train error 2.9%) sits where no rate reaches 1% train error, so this arm cannot change it.
