# Sweep summary

- Runs: 135; widths [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024]; learning rates [0.0003, 0.001, 0.003]; seeds [0, 1, 2]
- Baseline learning rate: 0.001
- Seeds used (complete grid): [0, 1, 2]; dropped: []; diverged runs: 0 []
- Interpolation width w* (train error <= 1%): baseline 16, tuned 24
- Critical widths: baseline [8, 12, 16, 24, 32] (peak at 12); tuned [8, 12, 16, 24, 32, 48] (peak at 16)
- Region-free bump: baseline 0.0260, tuned 0.0262
- Peak height, baseline: 0.0260 (95% CI 0.0039 to 0.0483)
- Peak height, tuned: 0.0262 (95% CI 0.0185 to 0.0425)
- Shrinkage: -0.5% (95% CI -438.5% to 22.0%)
- **Decision: supports the paper (peak survives learning-rate tuning); not firm (95% CI -438% to 22% crosses a threshold)**
- Note: 3 seeds give only 10 distinct resamples; CIs are rough

| width | baseline test err | tuned test err | selected lr | baseline train err | tuned train err | tuned noisy labels fit |
|---|---|---|---|---|---|---|
| 2 | 0.565 ± 0.018 | 0.549 ± 0.022 | 0.0003 | 0.542 | 0.540 | 0.12 |
| 4 | 0.387 ± 0.036 | 0.324 ± 0.004 | 0.0003 | 0.329 | 0.316 | 0.12 |
| 8 | 0.367 ± 0.020 | 0.298 ± 0.010 | 0.0003 | 0.163 | 0.178 | 0.35 |
| 12 | 0.393 ± 0.004 | 0.323 ± 0.002 | 0.0003 | 0.036 | 0.082 | 0.66 |
| 16 | 0.381 ± 0.002 | 0.324 ± 0.003 | 0.0003 | 0.002 | 0.032 | 0.85 |
| 24 | 0.326 ± 0.013 | 0.310 ± 0.003 | 0.0003 | 0.000 | 0.000 | 1.00 |
| 32 | 0.297 ± 0.004 | 0.285 ± 0.006 | 0.003 | 0.000 | 0.000 | 1.00 |
| 48 | 0.259 ± 0.006 | 0.259 ± 0.006 | 0.001 | 0.000 | 0.000 | 1.00 |
| 64 | 0.239 ± 0.004 | 0.239 ± 0.005 | 0.003 | 0.000 | 0.000 | 1.00 |
| 96 | 0.214 ± 0.002 | 0.223 ± 0.008 | 0.003 | 0.000 | 0.000 | 1.00 |
| 128 | 0.201 ± 0.008 | 0.201 ± 0.008 | 0.001 | 0.000 | 0.000 | 1.00 |
| 192 | 0.184 ± 0.003 | 0.184 ± 0.003 | 0.001 | 0.000 | 0.000 | 1.00 |
| 256 | 0.183 ± 0.001 | 0.183 ± 0.001 | 0.001 | 0.000 | 0.000 | 1.00 |
| 512 | 0.163 ± 0.005 | 0.163 ± 0.005 | 0.001 | 0.000 | 0.000 | 1.00 |
| 1024 | 0.159 ± 0.012 | 0.152 ± 0.005 | 0.0003 | 0.000 | 0.000 | 1.00 |
