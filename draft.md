# **Friday Nov. 20th Report Review**

A full draft of your report with the experiment designed and at least preliminary results. TAs will give feedback on the argument and the experimental design.

---

## **1. Central Claim**

**Original claim:** Double descent is a robust phenomenon in modern deep learning, occurring not only as model size grows but also as training time grows, and it unifies under a single measure, effective model complexity (EMC), so that test performance first worsens and then improves as EMC passes the number of training samples (which can even make more data hurt).

**Revised claim:** Making a neural network bigger or training it longer can make it do worse on new data before it does better, because performance is at its worst right when the model becomes just able to fit its training data exactly.

---

## **2. Evidence Check**

*Based on pages 1 to 10 of the paper, appendix not read.*

**Baselines:** The comparison is against the classical U-shaped bias-variance curve, not against a competing method, so there is no tuned-baseline problem. The weaker point is that hyperparameters appear fixed across model sizes (for example Adam with learning rate 0.0001 for every width), so part of the peak could come from training choices that suit some widths and not others.

**Randomness:** The main text reports no seeds or error bars, and the curves look like single runs. Several are visibly noisy (Figures 9 and 10c), and some effects are small (the noiseless bump in Figure 7, the shaded regions in Figure 11a).

**Datasets and settings:** The effect appears across CIFAR-10, CIFAR-100, IWSLT'14, and WMT'14 with ResNets, CNNs, and Transformers, which is broad for vision and translation. However, the clearest peaks need 10 to 20 percent random label noise. Without noise the peak shrinks to a plateau or small bump (Figures 4b and 7).

**Metrics:** Test error and per-token perplexity on held-out data are reasonable for the claim. Accuracy-based error is a coarse metric, and the noisy-label curves are measured on the clean distribution. No contamination concern is raised.

**Ablations:** The authors vary label noise, data augmentation, and number of samples, and the peak shifts as predicted. These shifts support the "when" but do not isolate the "why". There is no experiment that changes EMC while holding everything else fixed.

**Scale and compute:** Models are trained to near completion (4K epochs, or 80K steps for Transformers), so comparisons are not compute-matched. This is deliberate, since the claim depends on reaching zero training error, and the datasets are small.

**Gap between evidence and claim:** The evidence shows the what (a peak near the interpolation threshold) much better than the why. The hypothesis is informal (epsilon = 0.1 is chosen heuristically and "sufficiently smaller or larger" is undefined). The only direct test of the proposed mechanism (noise sensitivity of the barely-fitting model) is one ensembling experiment in the appendix, plus theory for linear models.

### **Weakest points**

1. **The "why" is correlational.** The peak lines up with the point where the model just fits the training data, but nothing intervenes to test that this is the cause, and the hypothesis is too loosely defined to be easily falsified.

2. **The effect is strongest in a narrow, artificial setting.** Clear peaks mostly need heavy random label noise, and with optimal early stopping the peak mostly disappears. The "more data hurts" result rests on one Transformer on subsampled IWSLT'14.

3. **Little evidence of statistical reliability or tuning.** There are no reported seeds or error bars, and fixed hyperparameters across model sizes could create part of the peak.

---

## **3. Alternative Hypothesis**

**Hypothesis (tuning asymmetry plus a different mechanism):** The test-error peak is largely a product of using one untuned training recipe for every model size, not an unavoidable effect of a model just fitting its training data. The recipe (for example Adam with a fixed learning rate of 0.0001 at every width) happens to be a poor fit for models near the critical width, where the network is forced to fit the noisy labels. If the learning rate were tuned separately for each width on a held-out validation split, the peak would shrink to a much smaller bump or disappear, while the fixed rate would still produce a large peak. This is consistent with everything reported (the peak sits at the threshold, label noise makes it larger, and the peak is smaller or absent in the noiseless and early-stopped cases), but it disagrees with the paper's claim that the peak is caused by the interpolation threshold itself.

**Discriminating experiment:** Train ResNet18 across widths on CIFAR-10 with 15 percent label noise under two protocols, each with 3 seeds (5 seeds near the peak): (a) the paper's fixed learning rate, and (b) a per-width learning rate chosen from three values on a held-out split of the training data (never the test set), with weight decay and all other settings held fixed, still training to near zero training error so that early stopping is not a confound. Compare peak height with error bars. If the paper is right, the peak stays about the same under (b). If the alternative is right, the peak drops substantially under (b) and the gap between (a) and (b) is largest near the critical width.

---

## **4. Feasibility on One A100 (40 GB)**

**Fit with the compute limit:** The paper's key figure (Figure 1, ResNet18 width sweep on CIFAR-10 with 15 percent label noise) is a CIFAR-scale image model trained from scratch, which is the kind of experiment the limit allows. The paper says its raw data is released (a GitLab link in the footnote on page 4). I have not checked whether training code is included.

**Main risk:** The problem is the total cost, not any single run. The paper trains each width for 4K epochs, and the experiment needs two protocols, 5 seeds, and a per-width tuning search. The numbers here are my rough estimates, not measurements. The widest ResNet18 on CIFAR-10 may take a few seconds per epoch with mixed precision, so about 3 to 5 hours for 4K epochs, and a sweep over many widths multiplies that. Running the full protocol is likely well beyond a single GPU budget.

**Planned reductions** (keeping the figure's shape, not shrinking the question):

- Use a subset of widths, dense around the expected peak (for example 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64) instead of every width.
- Tune only the learning rate per width (3 values) as the first test, which avoids the weight decay confound and keeps the search small.
- Use 3 seeds for most widths and 5 seeds only near the peak, where the comparison matters.
- If time still runs short, train on a 10k to 20k sample subset of CIFAR-10. This moves the peak to smaller widths and cuts cost, but it changes the setting, so it must be reported as a reduced replication.
- Keep data on the GPU, do augmentation on the GPU, use mixed precision, and run several small models at once, since small widths do not fill the A100.

**First step:** Time one epoch at a few widths, then fix the epoch budget and width list from the measured cost. Confirm that the paper's Figure 1 peak reproduces under protocol (a) before running anything else.

---

## **5. Experimental Design**

### **5.1 Question and Single Change**

**Question:** Is the test-error peak in ResNet18 width sweeps caused by the model just fitting its training data (the paper), or by training every width with one untuned learning rate (our alternative)?

**The one thing we change:** The learning rate is chosen per width on a validation split. Everything else stays identical to the paper's setup (architecture, optimizer, label noise, data augmentation, number of epochs, data split, and the noisy labels for a given seed).

### **5.2 What Each Hypothesis Predicts**

| Measurement | If the paper is right | If our alternative is right |
|---|---|---|
| Peak height with a per-width tuned learning rate, compared with the paper's fixed rate | Peak stays about the same size (shrinks by less than 20 percent) | Peak shrinks substantially (by 50 percent or more) |
| Gap between fixed-rate and tuned-rate test error, by width | Small at every width | Large at the critical widths (about 8 to 16), small elsewhere |
| Best learning rate at the critical width | No clear difference from the best rate at other widths, and no large gain from changing it | A different rate wins at the critical width, with a large gain there |
| Training error at the peak | About zero | About zero (this does not discriminate, so it is only a sanity check) |
| Peak location | Stays where training error first reaches about zero | Moves or disappears as the learning rate changes |

**Decision rule:** Each arm gets its own critical region, running from the lowest-error width before the interpolation threshold (the valley) up to twice the threshold width. Peak height is the largest test error in that region minus the higher of its two sides (the valley and the largest width), so a curve without a bump scores zero. The thresholds above (20 percent and 50 percent) are fixed before running. A shrinkage between 20 and 50 percent is reported as inconclusive. The alternative counts only if the tuned arm still fits the noisy training labels at the peak width; otherwise a lower peak is under-fitting, which the paper also predicts. Full definitions are in PLAN.md and `src/ddtest/analyze.py`.

### **5.3 Setup**

- **Data and model:** CIFAR-10 with 15 percent label noise, ResNet18 with width parameter k (k = 64 is standard ResNet18), data augmentation on, Adam, as in the paper's Figure 1. Label noise is sampled once per seed and shared by all arms, so comparisons are paired.
- **Code:** Reuse the paper's released code if the repository has it. If not, use a well-maintained third-party double descent or ResNet18-CIFAR implementation. We do not reimplement the method.
- **Widths:** 4, 8, 10, 12, 16, 24, 32, 64 for the main comparison, with a denser list for the reproduction step.
- **Learning rates:** 3e-5, 1e-4 (the paper's value), and 3e-4. The 1e-4 arm is protocol (a), the fixed-rate baseline. The best-of-three arm per width, chosen by validation error, is protocol (b).
- **Data split:** 45,000 train and 5,000 validation images for all arms, so the learning rate is chosen without touching the test set. This differs slightly from the paper's 50,000 training images, and we state that.
- **Training length:** Train to near-zero training error in every arm. If a learning rate fails to reach it within the epoch budget, train longer or flag the run, so early stopping does not become a confound.
- **Seeds:** 3 seeds for every width and learning rate, 5 seeds at widths 10, 12, and 16 near the peak. Report mean and standard deviation (or a confidence interval) for every point.

### **5.4 Procedure**

1. **Reproduce first.** Run the paper's recipe on the full 50,000 training images (3 seeds, a dense width list) and check that Figure 1 appears: a peak near widths 8 to 16, with test error roughly 0.4 at the peak and roughly 0.3 at width 64 (read off the figure). If we cannot get close, we debug and report the gap before going further.
2. **Run the grid.** 8 widths, 3 learning rates, 3 seeds (72 runs, plus the extra seeds near the peak).
3. **Select and report.** Pick the best learning rate per width by mean validation error, then report test error for protocol (a) and (b) with error bars.
4. **Analyze.** Compute peak height under (a) and (b), apply the decision rule, and plot the gap by width.

### **5.5 Controls and Threats to Validity**

- Weight decay and other regularization stay fixed, because changing them also changes effective model complexity, which is the paper's own explanation. Only the learning rate varies.
- If tuning moves the peak rather than shrinking it, we report that as support for the paper's view that the peak tracks where the model just fits the data.
- Three learning rates is a coarse search. If the peak shrinks only partly, a finer search at the critical widths is the follow-up.
- Seed variation near the peak is expected to be large, so conclusions rest on means with error bars, not single runs.

### **5.6 Compute Budget (about 100 A100-hours)**

| Stage | Hours | Content |
|---|---|---|
| Setup and reproduction | 15 | Get the code running, debug on a small subset and small model, time one epoch per width, reproduce Figure 1 at a reduced width list |
| Replicate the key figure | 35 | Paper's recipe, dense widths, 3 seeds |
| Our experiment | 35 | Learning rate grid (72 runs plus extra seeds near the peak) |
| Reserve | 15 | Reruns, failures, a finer learning rate search |

This budget averages roughly 50 minutes per run in the replication stage and 30 minutes per run in the grid, which is much shorter than the paper's 4K epochs at the widest widths. The epoch count, and if needed the training set size, will be fixed after the timing run in stage 1. We will reduce epochs or data before reducing model size or seeds, state every reduction in the report, and check that training error still reaches about zero.

### **5.7 Machine and Credit Plan**

The team has one Linux machine with an A100 on Jetstream2 (NSF ACCESS allocation CIS262089) and 10,000 credits for the semester, with no refills. The machine costs credits every hour it exists, whether or not it is computing.

| Machine size | Credits per hour | Hours in 10,000 credits |
|---|---|---|
| Default 10 GB slice | 16 | 625 |
| Full A100 | 64 | about 156 |

- **Budget fit:** The 100 A100-hour plan costs 6,400 credits on the full A100. That leaves about 3,600 credits (roughly 56 A100-hours) as slack for mistakes, not for extra experiments.
- **Where each stage runs:** Do the setup, debugging, and the timing run (stage 1) on the 10 GB slice with a small model and a small data subset, which costs about a quarter as much per hour. Move to the full A100 only for the replication and grid runs, once the code works. The setup stage should then cost well under its 15 A100-hour allowance.
- **Timing the slice:** The slice is cheaper per hour but may also be slower. Time one epoch on both sizes before deciding where the small widths should run, since the cheaper machine is only a saving if the credits per epoch are lower.
- **Shelve when idle:** Run `js2 stop` whenever work pauses. A full A100 left running over a weekend costs about a third of the budget. Auto-shelving happens only after two hours of 0 percent GPU use with nobody logged in, so it is not a safeguard to rely on.
- **Team rules:** One person launches the instance, and anyone on the team can start, stop, and log in. Never touch another team's instance. Use the GPU for course work only.
- **Keeping results:** Push code to git and copy results back with `js2 pull-results`, since all instances are deleted after grades. Log each run's seed, width, learning rate, and final train and test error to a file as runs finish, so a stopped machine loses nothing.
- **Acknowledgment:** The final report must acknowledge NSF ACCESS and Jetstream2 (Indiana University).

---

## **6. Preliminary Results (Toy Experiment)**

### **6.1 Setup**

This is a small stand-in for the main experiment. It tests the pipeline and the decision rule on a setting cheap enough to run on a laptop.

- **Data:** MNIST, 4,000 training and 1,000 validation images drawn from the training set, 20 percent label noise on both (a wrong label chosen uniformly), clean 10,000-image test set.
- **Model:** one hidden layer of ReLU units, 15 widths from 2 to 1,024.
- **Training:** Adam, batch 128, 1,000 epochs, no weight decay, no early stopping.
- **Arms:** learning rates 3e-4, 1e-3 (the fixed baseline) and 3e-3, with 3 seeds each. The tuned arm picks the rate with the lowest validation error at each width.
- **Scale:** 135 runs on the laptop GPU (NVIDIA RTX 2000 Ada), under a minute each, 0 cloud credits. No run diverged or failed.

### **6.2 Main Result**

![Test error vs. width](figures/fig1_test_vs_width.png)

*Figure 1: Test error vs. width for each learning rate and for the tuned arm (red). Bands show one standard deviation over seeds. The bottom panel shows train error on the noisy labels.*

| | Fixed rate (1e-3) | Tuned per width |
|---|---|---|
| Width where train error first reaches 1 percent or less | 16 | 24 |
| Peak width and test error | 12, 0.393 | 16, 0.324 |
| Peak height (95% CI) | 0.026 (0.004 to 0.048) | 0.026 (0.019 to 0.043) |
| Shrinkage (95% CI) | | -1% (-438% to 22%) |

**Verdict under the pre-registered rule:** supports the paper (the peak survives tuning), but not firm. With 3 seeds the confidence interval crosses the 20 percent threshold.

### **6.3 Where Tuning Helps**

![Gap between fixed and tuned test error by width](figures/fig2_gap_vs_width.png)

*Figure 2: Test error of the fixed rate minus the tuned arm, by width.*

Tuning lowers test error by 6 to 7 points at widths 4 to 16 and by about 0 above width 48. So the learning rate matters most around the threshold, as our alternative predicted. But it lowers the whole bump region instead of flattening the bump, so the peak height does not change.

### **6.4 Why the Peak Moves**

![Share of noisy labels fit by width](figures/fig5_memorization.png)

*Figure 3: Share of noisy-labeled training images whose wrong label the model reproduces after 1,000 epochs.*

The rate chosen near the threshold (3e-4) fits the noisy labels more slowly. At width 12 it fits 66 percent of them, against 85 percent for the fixed rate. This pushes the interpolation threshold from width 16 to 24, and the peak moves with it. That is what the paper's effective model complexity view predicts: the peak follows the point where the training procedure can just fit the data, and the learning rate is part of the training procedure.

### **6.5 Training Time**

![Test error over width and epochs](figures/fig3_epochwise_heatmap.png)

*Figure 4: Test error over width and training epochs for the fixed rate (seed mean).*

![Test error over epochs for three widths](figures/fig4_epoch_curves.png)

*Figure 5: Test error over epochs at widths 2, 12 (the peak) and 1,024.*

At every width, test error is lowest around epochs 10 to 30 and rises as the noisy labels are memorized. At width 12 it falls to 0.12 near epoch 15 and climbs to 0.39 by epoch 1,000. A smaller learning rate partly acts like stopping early. We see no clear second descent over epochs in this setting; the paper reports epoch-wise double descent mainly for larger convolutional models.

### **6.6 Limits of the Toy Result**

- **Not the paper's setting:** an MLP on MNIST with a small peak (2.6 points) cannot confirm or refute the paper's ResNet18 result.
- **Grid too narrow:** the tuned arm chose the lowest rate in the grid (3e-4) at every width from 2 to 24, so a lower rate might do better exactly where it matters.
- **Few seeds:** 3 seeds give only 10 distinct bootstrap resamples, so the confidence intervals are rough.

### **6.7 Next Steps**

1. Add learning rates 1e-4 and 3e-5 to the toy grid and use 5 seeds (laptop, no credits).
2. Reproduce the paper's Figure 1 (ResNet18, CIFAR-10, 15 percent noise) on the team instance `double-descent`, starting with one timed run on the 10 GB slice.
3. Run the main comparison at that scale with the epoch budget fixed from the timing run.

**Compute status:** the Jetstream2 pipeline is tested end to end (launch or start, set up, push code, run tests and a sweep on the GPU, pull results, shelve). Credits used so far: about 2.8 of 10,000 (1.7 for the connection smoke test, 1.1 for the SSH key check on `double-descent`).
