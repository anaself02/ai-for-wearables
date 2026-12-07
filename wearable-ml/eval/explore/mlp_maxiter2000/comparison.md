# EXPLORATORY: MLP max_iter=300 (pre-declared) vs max_iter=2000 (Amendment 7a)

Binary task. Per-subject metrics, seeds averaged first, 95% percentile bootstrap over subjects (10,000 resamples, seed 6322). SVM, RF and baselines are the pre-declared fold rows, unchanged. Descriptive only: no claim that either budget is better, and no pre-declared result is replaced.

## nested (5 units)

### MLP per-subject means

| condition | metric | max_iter=300 | max_iter=2000 |
|---|---|---|---|
| nested | macro_f1 | 0.760 [0.679, 0.833] | 0.748 [0.674, 0.815] |
| nested | balanced_accuracy | 0.786 [0.719, 0.849] | 0.771 [0.708, 0.829] |
| nested | auroc | 0.898 [0.830, 0.951] | 0.884 [0.811, 0.939] |

### Convergence

- max_iter=300 (pre-declared): inner fits at max_iter 2100/2100; outer refits at max_iter 75/75
- max_iter=2000: inner fits at max_iter 0/2100; outer refits at max_iter 0/75
- iterations (max_iter=2000): inner fits min 427 / median 924 / max 1683; outer refits min 520 / median 820 / max 1295

### Pre-declared MLP contrasts: does the CI exclude 0?

| kind | condition | contrast | metric | max_iter=300 | excl. 0 | max_iter=2000 | excl. 0 | same |
|---|---|---|---|---|---|---|---|---|
| pair | nested | mlp - svm | macro_f1 | +0.030 [+0.005, +0.057] | yes | +0.018 [-0.019, +0.058] | no | NO |
| pair | nested | mlp - rf | macro_f1 | +0.013 [-0.033, +0.061] | no | +0.001 [-0.042, +0.050] | no | yes |
| pair | nested | mlp - majority | macro_f1 | +0.347 [+0.267, +0.420] | yes | +0.336 [+0.262, +0.402] | yes | yes |
| pair | nested | mlp - threshold | macro_f1 | +0.071 [+0.008, +0.134] | yes | +0.059 [-0.003, +0.122] | no | NO |
| pair | nested | mlp - svm | balanced_accuracy | +0.027 [+0.007, +0.048] | yes | +0.011 [-0.019, +0.045] | no | NO |
| pair | nested | mlp - rf | balanced_accuracy | +0.033 [-0.004, +0.073] | no | +0.018 [-0.017, +0.057] | no | yes |
| pair | nested | mlp - majority | balanced_accuracy | +0.286 [+0.219, +0.349] | yes | +0.271 [+0.208, +0.329] | yes | yes |
| pair | nested | mlp - threshold | balanced_accuracy | +0.076 [+0.023, +0.130] | yes | +0.061 [+0.012, +0.110] | yes | yes |
| pair | nested | mlp - svm | auroc | +0.029 [+0.011, +0.051] | yes | +0.016 [-0.004, +0.038] | no | NO |
| pair | nested | mlp - rf | auroc | +0.021 [-0.002, +0.052] | no | +0.007 [-0.018, +0.038] | no | yes |
| pair | nested | mlp - majority | auroc | +0.398 [+0.330, +0.451] | yes | +0.384 [+0.311, +0.439] | yes | yes |
| pair | nested | mlp - threshold | auroc | +0.097 [+0.025, +0.171] | yes | +0.084 [+0.010, +0.160] | yes | yes |

## interaction (10 units)

### MLP per-subject means

| condition | metric | max_iter=300 | max_iter=2000 |
|---|---|---|---|
| R1s | macro_f1 | 0.752 [0.672, 0.825] | 0.762 [0.690, 0.827] |
| R2 | macro_f1 | 0.761 [0.669, 0.842] | 0.775 [0.698, 0.843] |
| R1stoR2 | macro_f1 | 0.737 [0.659, 0.814] | 0.730 [0.662, 0.797] |
| R1s | balanced_accuracy | 0.776 [0.709, 0.841] | 0.783 [0.720, 0.841] |
| R2 | balanced_accuracy | 0.784 [0.713, 0.850] | 0.795 [0.731, 0.852] |
| R1stoR2 | balanced_accuracy | 0.744 [0.678, 0.811] | 0.732 [0.669, 0.792] |
| R1s | auroc | 0.894 [0.825, 0.949] | 0.886 [0.815, 0.938] |
| R2 | auroc | 0.892 [0.824, 0.945] | 0.884 [0.814, 0.938] |
| R1stoR2 | auroc | 0.886 [0.816, 0.942] | 0.873 [0.801, 0.929] |

### Convergence

- max_iter=300 (pre-declared): inner fits at max_iter 4196/4200; outer refits at max_iter 150/150
- max_iter=2000: inner fits at max_iter 0/4200; outer refits at max_iter 0/150
- iterations (max_iter=2000): inner fits min 265 / median 911 / max 1902; outer refits min 428 / median 837 / max 1422

### Pre-declared MLP contrasts: does the CI exclude 0?

| kind | condition | contrast | metric | max_iter=300 | excl. 0 | max_iter=2000 | excl. 0 | same |
|---|---|---|---|---|---|---|---|---|
| pair | R1s | mlp - svm | macro_f1 | +0.023 [+0.001, +0.047] | yes | +0.033 [+0.001, +0.067] | yes | yes |
| pair | R1s | mlp - rf | macro_f1 | -0.003 [-0.041, +0.035] | no | +0.007 [-0.030, +0.048] | no | yes |
| pair | R1s | mlp - majority | macro_f1 | +0.339 [+0.261, +0.413] | yes | +0.349 [+0.278, +0.415] | yes | yes |
| pair | R1s | mlp - threshold | macro_f1 | +0.058 [-0.008, +0.122] | no | +0.068 [+0.008, +0.128] | yes | NO |
| pair | R1s | mlp - svm | balanced_accuracy | +0.019 [+0.002, +0.038] | yes | +0.026 [+0.000, +0.054] | yes | yes |
| pair | R1s | mlp - rf | balanced_accuracy | +0.015 [-0.015, +0.046] | no | +0.022 [-0.009, +0.055] | no | yes |
| pair | R1s | mlp - majority | balanced_accuracy | +0.276 [+0.209, +0.341] | yes | +0.283 [+0.220, +0.341] | yes | yes |
| pair | R1s | mlp - threshold | balanced_accuracy | +0.060 [+0.004, +0.115] | yes | +0.067 [+0.019, +0.114] | yes | yes |
| pair | R1s | mlp - svm | auroc | +0.019 [-0.000, +0.040] | no | +0.011 [-0.010, +0.037] | no | yes |
| pair | R1s | mlp - rf | auroc | +0.016 [-0.007, +0.045] | no | +0.008 [-0.017, +0.041] | no | yes |
| pair | R1s | mlp - majority | auroc | +0.394 [+0.325, +0.449] | yes | +0.386 [+0.315, +0.438] | yes | yes |
| pair | R1s | mlp - threshold | auroc | +0.093 [+0.019, +0.168] | yes | +0.085 [+0.014, +0.157] | yes | yes |
| pair | R2 | mlp - svm | macro_f1 | +0.011 [-0.006, +0.034] | no | +0.025 [+0.000, +0.054] | yes | NO |
| pair | R2 | mlp - rf | macro_f1 | +0.037 [-0.014, +0.089] | no | +0.051 [+0.009, +0.098] | yes | NO |
| pair | R2 | mlp - majority | macro_f1 | +0.348 [+0.257, +0.429] | yes | +0.362 [+0.286, +0.431] | yes | yes |
| pair | R2 | mlp - threshold | macro_f1 | +0.080 [+0.021, +0.140] | yes | +0.094 [+0.037, +0.151] | yes | yes |
| pair | R2 | mlp - svm | balanced_accuracy | +0.010 [-0.007, +0.028] | no | +0.020 [-0.002, +0.043] | no | yes |
| pair | R2 | mlp - rf | balanced_accuracy | +0.044 [+0.004, +0.084] | yes | +0.054 [+0.018, +0.091] | yes | yes |
| pair | R2 | mlp - majority | balanced_accuracy | +0.284 [+0.213, +0.350] | yes | +0.295 [+0.231, +0.352] | yes | yes |
| pair | R2 | mlp - threshold | balanced_accuracy | +0.081 [+0.031, +0.132] | yes | +0.091 [+0.047, +0.137] | yes | yes |
| pair | R2 | mlp - svm | auroc | +0.013 [-0.006, +0.034] | no | +0.005 [-0.011, +0.022] | no | yes |
| pair | R2 | mlp - rf | auroc | +0.029 [+0.001, +0.064] | yes | +0.021 [-0.006, +0.056] | no | NO |
| pair | R2 | mlp - majority | auroc | +0.392 [+0.324, +0.445] | yes | +0.384 [+0.314, +0.438] | yes | yes |
| pair | R2 | mlp - threshold | auroc | +0.127 [+0.046, +0.212] | yes | +0.118 [+0.039, +0.204] | yes | yes |
| pair | R1stoR2 | mlp - svm | macro_f1 | +0.026 [+0.002, +0.053] | yes | +0.018 [-0.011, +0.049] | no | NO |
| pair | R1stoR2 | mlp - rf | macro_f1 | +0.077 [+0.026, +0.123] | yes | +0.069 [+0.027, +0.113] | yes | yes |
| pair | R1stoR2 | mlp - majority | macro_f1 | +0.325 [+0.247, +0.401] | yes | +0.318 [+0.250, +0.385] | yes | yes |
| pair | R1stoR2 | mlp - threshold | macro_f1 | +0.078 [+0.002, +0.152] | yes | +0.071 [-0.003, +0.143] | no | NO |
| pair | R1stoR2 | mlp - svm | balanced_accuracy | +0.020 [+0.000, +0.042] | yes | +0.007 [-0.016, +0.032] | no | NO |
| pair | R1stoR2 | mlp - rf | balanced_accuracy | +0.075 [+0.038, +0.111] | yes | +0.063 [+0.026, +0.099] | yes | yes |
| pair | R1stoR2 | mlp - majority | balanced_accuracy | +0.244 [+0.178, +0.311] | yes | +0.232 [+0.169, +0.292] | yes | yes |
| pair | R1stoR2 | mlp - threshold | balanced_accuracy | +0.065 [+0.003, +0.126] | yes | +0.052 [-0.008, +0.112] | no | NO |
| pair | R1stoR2 | mlp - svm | auroc | +0.026 [+0.000, +0.057] | yes | +0.013 [-0.013, +0.046] | no | NO |
| pair | R1stoR2 | mlp - rf | auroc | +0.043 [+0.010, +0.084] | yes | +0.029 [-0.006, +0.076] | no | NO |
| pair | R1stoR2 | mlp - majority | auroc | +0.386 [+0.316, +0.442] | yes | +0.373 [+0.301, +0.429] | yes | yes |
| pair | R1stoR2 | mlp - threshold | auroc | +0.120 [+0.038, +0.210] | yes | +0.107 [+0.026, +0.195] | yes | yes |
| interaction | - | (mlp-svm at R1s) - (mlp-svm at R2) | macro_f1 | +0.012 [-0.010, +0.034] | no | +0.008 [-0.009, +0.029] | no | yes |
| interaction | - | (mlp-rf at R1s) - (mlp-rf at R2) | macro_f1 | -0.041 [-0.073, -0.009] | yes | -0.044 [-0.067, -0.022] | yes | yes |
| resolution | - | mlp at R2 - mlp at R1s | macro_f1 | +0.009 [-0.023, +0.043] | no | +0.013 [-0.007, +0.036] | no | yes |
| transfer | - | mlp at R1stoR2 - mlp at R1s | macro_f1 | -0.014 [-0.049, +0.017] | no | -0.032 [-0.067, -0.001] | yes | NO |
| transfer | - | mlp at R1stoR2 - mlp at R2 | macro_f1 | -0.024 [-0.069, +0.023] | no | -0.045 [-0.086, -0.006] | yes | NO |
| interaction | - | (mlp-svm at R1s) - (mlp-svm at R2) | balanced_accuracy | +0.010 [-0.009, +0.028] | no | +0.006 [-0.010, +0.025] | no | yes |
| interaction | - | (mlp-rf at R1s) - (mlp-rf at R2) | balanced_accuracy | -0.029 [-0.058, +0.002] | no | -0.032 [-0.053, -0.009] | yes | NO |
| resolution | - | mlp at R2 - mlp at R1s | balanced_accuracy | +0.009 [-0.022, +0.043] | no | +0.012 [-0.010, +0.037] | no | yes |
| transfer | - | mlp at R1stoR2 - mlp at R1s | balanced_accuracy | -0.032 [-0.059, -0.005] | yes | -0.051 [-0.079, -0.025] | yes | yes |
| transfer | - | mlp at R1stoR2 - mlp at R2 | balanced_accuracy | -0.040 [-0.078, -0.002] | yes | -0.063 [-0.097, -0.030] | yes | yes |
| interaction | - | (mlp-svm at R1s) - (mlp-svm at R2) | auroc | +0.006 [-0.010, +0.025] | no | +0.006 [-0.011, +0.027] | no | yes |
| interaction | - | (mlp-rf at R1s) - (mlp-rf at R2) | auroc | -0.013 [-0.030, +0.003] | no | -0.013 [-0.027, +0.003] | no | yes |
| resolution | - | mlp at R2 - mlp at R1s | auroc | -0.002 [-0.020, +0.020] | no | -0.002 [-0.020, +0.017] | no | yes |
| transfer | - | mlp at R1stoR2 - mlp at R1s | auroc | -0.008 [-0.022, +0.006] | no | -0.013 [-0.030, +0.004] | no | yes |
| transfer | - | mlp at R1stoR2 - mlp at R2 | auroc | -0.006 [-0.017, +0.004] | no | -0.011 [-0.022, -0.000] | yes | NO |

