# Sweep summary

- Runs: 280; widths [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32, 64]; learning rates [1e-05, 3e-05, 0.0001, 0.0003, 0.001]; seeds [0, 1, 2, 3, 4]
- Baseline learning rate: 0.0001
- Seeds used (complete grid): [0, 1, 2, 3, 4]; dropped: []; diverged runs: 0 []
- Interpolation width w* (train error <= 1%): baseline 16, tuned 16
- Critical widths: baseline [4, 5, 6, 7, 8, 10, 12, 16, 24, 32] (peak at 8); tuned [12, 16, 24, 32] (peak at 12)
- Region-free bump: baseline 0.0299, tuned 0.0136
- Peak height, baseline: 0.0299 (95% CI 0.0000 to 0.0411)
- Peak height, tuned: 0.0000 (95% CI 0.0000 to 0.0000)
- Shrinkage: 100.0% (95% CI 100.0% to 100.0%)
- **Decision: no clear peak under the baseline learning rate: the test cannot discriminate**
- Secondary arm (tuned among rates that fit the noisy labels): w* 16, peak at 8, peak height 0.0299 (95% CI 0.0000 to 0.0411), shrinkage 0.0% (95% CI 0.0% to 0.0%), selected lr [0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.001, 0.001, 0.001, 0.0003]
- **Secondary decision: no clear peak under the baseline learning rate: the test cannot discriminate**

Each learning rate as its own fixed arm (descriptive):

| lr | w* | peak width | peak height H (95% CI) | region-free bump | diverged runs |
|---|---|---|---|---|---|
| 1e-05 | 32 | 32 | 0.0274 (0.0195 to 0.0368) | 0.0274 | 0 |
| 3e-05 | 24 | 12 | 0.0320 (0.0267 to 0.0397) | 0.0320 | 0 |
| 0.0001 | 16 | 8 | 0.0299 (0.0000 to 0.0412) | 0.0299 | 0 |
| 0.0003 | 16 | 12 | 0.0000 (0.0000 to 0.0042) | 0.0280 | 0 |
| 0.001 | 16 | 12 | 0.0000 (0.0000 to 0.0000) | 0.0136 | 0 |


| width | baseline test err | tuned test err | selected lr | baseline train err | tuned train err | tuned noisy labels fit |
|---|---|---|---|---|---|---|
| 2 | 0.470 ± 0.013 | 0.390 ± 0.007 | 0.001 | 0.501 | 0.397 | 0.08 |
| 3 | 0.432 ± 0.009 | 0.366 ± 0.010 | 0.001 | 0.416 | 0.308 | 0.14 |
| 4 | 0.407 ± 0.015 | 0.370 ± 0.014 | 0.001 | 0.339 | 0.235 | 0.30 |
| 5 | 0.420 ± 0.013 | 0.380 ± 0.007 | 0.001 | 0.272 | 0.145 | 0.57 |
| 6 | 0.426 ± 0.011 | 0.375 ± 0.007 | 0.001 | 0.198 | 0.088 | 0.76 |
| 7 | 0.437 ± 0.013 | 0.357 ± 0.004 | 0.001 | 0.133 | 0.052 | 0.86 |
| 8 | 0.437 ± 0.009 | 0.354 ± 0.010 | 0.001 | 0.087 | 0.031 | 0.93 |
| 10 | 0.436 ± 0.011 | 0.335 ± 0.007 | 0.001 | 0.028 | 0.020 | 0.96 |
| 12 | 0.419 ± 0.012 | 0.316 ± 0.011 | 0.001 | 0.013 | 0.012 | 0.97 |
| 16 | 0.394 ± 0.007 | 0.296 ± 0.006 | 0.001 | 0.006 | 0.005 | 0.99 |
| 24 | 0.358 ± 0.014 | 0.276 ± 0.008 | 0.001 | 0.003 | 0.002 | 1.00 |
| 32 | 0.346 ± 0.010 | 0.271 ± 0.012 | 0.001 | 0.004 | 0.003 | 0.99 |
| 64 | 0.298 ± 0.007 | 0.256 ± 0.007 | 0.0003 | 0.001 | 0.001 | 1.00 |
