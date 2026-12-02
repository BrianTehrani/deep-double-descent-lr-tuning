# Sweep summary

- Runs: 375; widths [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024]; learning rates [3e-05, 0.0001, 0.0003, 0.001, 0.003]; seeds [0, 1, 2, 3, 4]
- Baseline learning rate: 0.001
- Seeds used (complete grid): [0, 1, 2, 3, 4]; dropped: []; diverged runs: 0 []
- Interpolation width w* (train error <= 1%): baseline 16, tuned 256
- Critical widths: baseline [8, 12, 16, 24, 32] (peak at 12); tuned [24, 32, 48, 64, 96, 128, 192, 256, 512] (peak at 192)
- Region-free bump: baseline 0.0241, tuned 0.0066
- Peak height, baseline: 0.0241 (95% CI 0.0123 to 0.0450)
- Peak height, tuned: 0.0066 (95% CI 0.0018 to 0.0093)
- Shrinkage: 72.5% (95% CI 37.4% to 93.9%)
- **Decision: does not support the alternative: the tuned rate lowers the peak only by not fitting the noisy labels at width 12 (train error 0.243), which the paper's account predicts**
- Secondary arm (tuned among rates that fit the noisy labels): w* 16, peak at 12, peak height 0.0241 (95% CI 0.0123 to 0.0450), shrinkage 0.0% (95% CI 0.0% to 0.0%), selected lr [0.001, 0.001, 0.001, 0.001, 0.001, 0.0003, 0.001, 0.0001, 0.0001, 0.0001, 0.001, 0.001, 3e-05, 3e-05, 3e-05]
- **Secondary decision: supports the paper (peak survives learning-rate tuning); firm (CI inside the band)**

Each learning rate as its own fixed arm (descriptive):

| lr | w* | peak width | peak height H (95% CI) | region-free bump | diverged runs |
|---|---|---|---|---|---|
| 3e-05 | 256 | 192 | 0.0066 (0.0051 to 0.0095) | 0.0066 | 0 |
| 0.0001 | 48 | 32 | 0.0312 (0.0287 to 0.0374) | 0.0312 | 0 |
| 0.0003 | 24 | 16 | 0.0306 (0.0214 to 0.0397) | 0.0306 | 0 |
| 0.001 | 16 | 12 | 0.0241 (0.0123 to 0.0450) | 0.0241 | 0 |
| 0.003 | 24 | 16 | 0.0000 (0.0000 to 0.0180) | 0.0082 | 0 |


| width | baseline test err | tuned test err | selected lr | baseline train err | tuned train err | tuned noisy labels fit |
|---|---|---|---|---|---|---|
| 2 | 0.592 ± 0.098 | 0.523 ± 0.032 | 0.0001 | 0.579 | 0.557 | 0.09 |
| 4 | 0.406 ± 0.071 | 0.251 ± 0.009 | 3e-05 | 0.360 | 0.359 | 0.05 |
| 8 | 0.376 ± 0.020 | 0.152 ± 0.006 | 3e-05 | 0.146 | 0.265 | 0.05 |
| 12 | 0.400 ± 0.010 | 0.137 ± 0.006 | 3e-05 | 0.029 | 0.243 | 0.07 |
| 16 | 0.385 ± 0.005 | 0.140 ± 0.005 | 3e-05 | 0.002 | 0.233 | 0.09 |
| 24 | 0.336 ± 0.015 | 0.137 ± 0.011 | 3e-05 | 0.000 | 0.208 | 0.13 |
| 32 | 0.296 ± 0.005 | 0.137 ± 0.005 | 3e-05 | 0.000 | 0.192 | 0.18 |
| 48 | 0.267 ± 0.010 | 0.148 ± 0.006 | 3e-05 | 0.000 | 0.156 | 0.30 |
| 64 | 0.241 ± 0.005 | 0.150 ± 0.004 | 3e-05 | 0.000 | 0.124 | 0.43 |
| 96 | 0.216 ± 0.006 | 0.157 ± 0.004 | 3e-05 | 0.000 | 0.073 | 0.65 |
| 128 | 0.203 ± 0.007 | 0.159 ± 0.008 | 3e-05 | 0.000 | 0.041 | 0.80 |
| 192 | 0.187 ± 0.005 | 0.161 ± 0.005 | 3e-05 | 0.000 | 0.016 | 0.92 |
| 256 | 0.184 ± 0.002 | 0.160 ± 0.007 | 3e-05 | 0.000 | 0.009 | 0.96 |
| 512 | 0.166 ± 0.006 | 0.158 ± 0.006 | 3e-05 | 0.000 | 0.000 | 1.00 |
| 1024 | 0.161 ± 0.011 | 0.154 ± 0.006 | 3e-05 | 0.000 | 0.000 | 1.00 |
