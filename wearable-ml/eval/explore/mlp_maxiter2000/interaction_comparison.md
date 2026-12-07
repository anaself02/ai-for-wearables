# EXPLORATORY: MLP interaction quantities (interim report Table V), max_iter=300 vs 2000

Amendment 7a. Binary task, interaction stage (train R1s or R2; evaluate R1s, R2, R1stoR2). Per-subject metrics, seeds averaged first, paired 95% percentile bootstrap over 15 subjects (10,000 resamples, seed 6322). Only the MLP changes; SVM and RF are the unchanged pre-declared fold rows. max_iter=300 is the pre-declared result and is not replaced. Descriptive only.

Source: `interaction.csv` in this folder, written by `python -m eval.explore_mlp report`. The max_iter=300 column matches `eval/results/resolution/interaction.csv` (max abs diff 0.0e+00).

| quantity | metric | max_iter=300 mean [95% CI] | excl. 0 | max_iter=2000 mean [95% CI] | excl. 0 | same verdict |
|---|---|---|---|---|---|---|
| MLP−SVM interaction: (MLP−SVM at R1s) − (MLP−SVM at R2) | macro-F1 | +0.012 [-0.010, +0.034] | no | +0.008 [-0.009, +0.029] | no | yes |
| MLP−RF interaction: (MLP−RF at R1s) − (MLP−RF at R2) | macro-F1 | -0.041 [-0.073, -0.009] | yes | -0.044 [-0.067, -0.022] | yes | yes |
| MLP resolution effect: R2 − R1s | macro-F1 | +0.009 [-0.023, +0.043] | no | +0.013 [-0.007, +0.036] | no | yes |
| MLP transfer effect: R1stoR2 − R1s | macro-F1 | -0.014 [-0.049, +0.017] | no | -0.032 [-0.067, -0.001] | yes | **NO** |
| MLP−SVM interaction: (MLP−SVM at R1s) − (MLP−SVM at R2) | balanced accuracy | +0.010 [-0.009, +0.028] | no | +0.006 [-0.010, +0.025] | no | yes |
| MLP−RF interaction: (MLP−RF at R1s) − (MLP−RF at R2) | balanced accuracy | -0.029 [-0.058, +0.002] | no | -0.032 [-0.053, -0.009] | yes | **NO** |
| MLP resolution effect: R2 − R1s | balanced accuracy | +0.009 [-0.022, +0.043] | no | +0.012 [-0.010, +0.037] | no | yes |
| MLP transfer effect: R1stoR2 − R1s | balanced accuracy | -0.032 [-0.059, -0.005] | yes | -0.051 [-0.079, -0.025] | yes | yes |
| MLP−SVM interaction: (MLP−SVM at R1s) − (MLP−SVM at R2) | AUROC | +0.006 [-0.010, +0.025] | no | +0.006 [-0.011, +0.027] | no | yes |
| MLP−RF interaction: (MLP−RF at R1s) − (MLP−RF at R2) | AUROC | -0.013 [-0.030, +0.003] | no | -0.013 [-0.027, +0.003] | no | yes |
| MLP resolution effect: R2 − R1s | AUROC | -0.002 [-0.020, +0.020] | no | -0.002 [-0.020, +0.017] | no | yes |
| MLP transfer effect: R1stoR2 − R1s | AUROC | -0.008 [-0.022, +0.006] | no | -0.013 [-0.030, +0.004] | no | yes |

## Convergence (fits that hit the iteration limit / total fits), interaction stage, 10 units

| run | inner grid-search fits at max_iter | outer refits at max_iter |
|---|---|---|
| max_iter=300 (pre-declared) | 4196/4200 | 150/150 |
| max_iter=2000 (exploratory) | 0/4200 | 0/150 |

Iterations used at max_iter=2000: inner fits min 265 / median 911 / max 1902; outer refits min 428 / median 837 / max 1422.

The other MLP contrasts (R1stoR2 − R2, and the per-condition MLP − SVM/RF/baseline pairs) are in `interaction.csv`, `differences_interaction.csv` and `comparison.md`.
