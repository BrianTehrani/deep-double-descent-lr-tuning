# Sweep summary

- Runs: 150; widths [2, 4, 6, 8, 10, 12, 16, 24, 32, 64]; learning rates [1e-05, 3e-05, 0.0001, 0.0003, 0.001]; seeds [0, 1, 2]
- Baseline learning rate: 0.0001
- Seeds used (complete grid): [0, 1, 2]; dropped: []; diverged runs: 0 []
- Interpolation width w* (train error <= 1%): baseline 16, tuned 16
- Critical widths: baseline [4, 6, 8, 10, 12, 16, 24, 32] (peak at 8); tuned [12, 16, 24, 32] (peak at 12)
- Region-free bump: baseline 0.0411, tuned 0.0152
- Peak height, baseline: 0.0411 (95% CI 0.0408 to 0.0482)
- Peak height, tuned: 0.0000 (95% CI 0.0000 to 0.0010)
- Shrinkage: 100.0% (95% CI 97.9% to 100.0%)
- **Decision: does not support the alternative: the tuned rate lowers the peak only by not fitting the noisy labels at width 8 (train error 0.032), which the paper's account predicts**
- Secondary arm (tuned among rates that fit the noisy labels): w* 16, peak at 8, peak height 0.0411 (95% CI 0.0408 to 0.0482), shrinkage 0.0% (95% CI 0.0% to 0.0%), selected lr [0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.001, 0.001, 0.001, 0.0003]
- **Secondary decision: supports the paper (peak survives learning-rate tuning); firm (CI inside the band)**

Each learning rate as its own fixed arm (descriptive):

| lr | w* | peak width | peak height H (95% CI) | region-free bump | diverged runs |
|---|---|---|---|---|---|
| 1e-05 | 32 | 32 | 0.0337 (0.0322 to 0.0399) | 0.0337 | 0 |
| 3e-05 | 24 | 12 | 0.0326 (0.0271 to 0.0492) | 0.0326 | 0 |
| 0.0001 | 16 | 8 | 0.0411 (0.0408 to 0.0482) | 0.0411 | 0 |
| 0.0003 | 24 | 16 | 0.0000 (0.0000 to 0.0085) | 0.0303 | 0 |
| 0.001 | 16 | 12 | 0.0000 (0.0000 to 0.0010) | 0.0152 | 0 |
- Note: 3 seeds give only 10 distinct resamples; CIs are rough

| width | baseline test err | tuned test err | selected lr | baseline train err | tuned train err | tuned noisy labels fit |
|---|---|---|---|---|---|---|
| 2 | 0.472 ± 0.010 | 0.389 ± 0.008 | 0.001 | 0.504 | 0.400 | 0.08 |
| 4 | 0.398 ± 0.005 | 0.365 ± 0.015 | 0.001 | 0.335 | 0.230 | 0.30 |
| 6 | 0.431 ± 0.011 | 0.380 ± 0.005 | 0.001 | 0.197 | 0.089 | 0.75 |
| 8 | 0.439 ± 0.005 | 0.352 ± 0.004 | 0.001 | 0.083 | 0.032 | 0.93 |
| 10 | 0.434 ± 0.011 | 0.339 ± 0.005 | 0.001 | 0.025 | 0.022 | 0.96 |
| 12 | 0.419 ± 0.011 | 0.317 ± 0.014 | 0.001 | 0.011 | 0.012 | 0.97 |
| 16 | 0.388 ± 0.001 | 0.295 ± 0.003 | 0.001 | 0.005 | 0.005 | 0.99 |
| 24 | 0.355 ± 0.012 | 0.278 ± 0.010 | 0.001 | 0.004 | 0.002 | 1.00 |
| 32 | 0.351 ± 0.007 | 0.278 ± 0.012 | 0.001 | 0.005 | 0.005 | 0.99 |
| 64 | 0.297 ± 0.010 | 0.258 ± 0.007 | 0.0003 | 0.001 | 0.002 | 1.00 |
