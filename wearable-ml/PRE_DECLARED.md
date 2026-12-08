# Pre-declared analysis plan

Written 2026-10-31, **before** any new computation for the binary task, the
resolution factor, the MLP, or the demo. If this file and a later result
disagree about what was planned, this file wins and the difference is reported.

## Research question

> Does a WESAD-trained stress model transfer to a consumer wrist wearable?

(Confirm against the course proposal file if one is added; if they conflict,
ask before changing this.)

## What had already been computed (so it is not mistaken for pre-registered)

All of the following are **3-class**, were seen before this file was written,
and are therefore **exploratory**:

- `results/scores_*.json` (default hyperparameters, leave-one-subject-out,
  one seed): hr_only SVM macro-F1 0.499, full SVM 0.717, and the RF numbers.
- Shuffled-label reference for 3-class macro-F1: 0.332 (SD 0.014).
- Within-subject HR_mean differences (stress vs baseline, amusement vs
  baseline) and a diagnostic with per-subject z-scoring (0.509).

No binary (stress vs non-stress) result existed before this file.

## Primary and secondary tasks

- **Primary task for personal-data transfer: binary stress vs non-stress.**
  Positive class = stress (WESAD label 2). Non-stress = baseline (1) +
  amusement (3), merged.
- **Secondary: 3-class (baseline / stress / amusement), WESAD-only.** It is not
  used to make claims about personal data.
- I do **not** claim the binary task is better than the 3-class task unless a
  run shows it. The two are different problems and their macro-F1 values are
  not directly comparable.

## Metrics (all tasks)

Macro-F1, balanced accuracy, per-class precision and recall, confusion matrix.
Accuracy may be shown but is never the headline. Pooled out-of-fold predictions
over all 15 subjects, plus per-subject macro-F1 mean and SD.

## Wording rule

The hr_only 3-class result (0.499) is described as "weak but above chance
(shuffled labels 0.332)". It is never described as being at chance.

## Baselines

- Majority class (fit on the training subjects of each fold).
- Rule: a single `HR_mean` threshold fit on the training folds only. Binary:
  predict stress if `HR_mean` > threshold, threshold chosen to maximise
  balanced accuracy on the training windows. 3-class variant: the same
  threshold, predicting baseline or stress, **never amusement** (so its
  amusement recall is 0 by construction).

## Factors (Stage 2)

- **Model type:** classical = SVM (RBF); small neural network =
  `MLPClassifier` (one hidden layer, 16 units). Random forest is an optional
  extra only.
- **Input resolution:** native beat-level heart rate vs about 3 s.
  The 3 s level is **simulated** by averaging the beat-level series in 3 s bins.
  It is a simulation of a consumer device, not Fitbit's own (undisclosed)
  smoothing, so a gap to real Fitbit data is expected to remain.

## Validation and tuning

- Outer: leave-one-subject-out, 15 folds. No random-window splits.
- Tuning (Stage 2): nested. Inner tuning uses the training subjects of each
  outer fold only. Each outer test subject is predicted once, after the
  hyperparameters are frozen for that fold.
- **Stage 1 demo uses default hyperparameters with no tuning**, and says so on
  screen. It is a walkthrough, not the evaluation.
- Seeds: **5** for stochastic models (MLP, RF). The SVM is deterministic and is
  reported as such. Bootstrap confidence intervals over subjects (Stage 2).

## Personal (Fitbit) data

- It is **only scored**. Nothing is trained, tuned or fine-tuned on it.
- There is no ground truth for any personal day, so **no accuracy or F1 is
  claimed** for it. Output is day-level statistics only.
- Reading rules: windows 60 s, step 30 s, at least 10 readings per window,
  anchored to local midnight; timezone `America/Toronto` (taken from the Takeout
  profile, not yet confirmed by the owner); waking hours 08:00-23:00 local.
- Display rules, fixed now: a day is flagged **out of distribution** when the
  largest share of windows outside the training range on any heart-rate feature
  is >= 0.25. Predictions are flagged **degenerate** when any single class takes
  >= 60% of windows. In either case the class shares are printed as not
  interpretable.
- Only `heart_rate_YYYY-MM-DD.csv` files are opened. No other Takeout file is
  read.

## Disclosure

The inter-beat-interval median filter width of 5 was chosen **after** comparing
WESAD features with my own Fitbit data (distribution comparison only; no labels
were used and no model was fitted on that data). This is a preprocessing
decision informed by personal-data distributions and is reported as such.

## Reported even if they fail

Tuned vs default (even if no gain), the MLP underperforming the SVM, the
resolution factor collapsing toward chance-level reference, an interaction
whose confidence interval includes zero, the binary variant, and personal-data
scoring staying out of distribution.

---

# Amendments and updates (append-only; the text above is unchanged)

## Amendment 1 - 2026-10-31

**Made after seeing the 2026-10-30 demo output**, not before. That output
flagged the binary model's personal-day predictions as "DEGENERATE" because one
class (non-stress) took 98.5% of windows.

**What was wrong with the original rule.** The display rule above ("degenerate
when any single class takes >= 60% of windows") was mis-specified for the binary
task. Non-stress is 70.2% of the WESAD training prior (713 of 1,015 windows), so
a model that is behaving normally would already sit above 60% most of the time.
The rule cannot tell a degenerate model from a correct one on that task.

**What changes.**

- **Binary task:** the dominance flag is dropped. The out-of-distribution flag
  is the only warning. It depends on the input features, not on the
  predictions: the share of windows outside the training range on a heart-rate
  feature (flag threshold unchanged at >= 0.25), with the median shift in
  training SD printed beside it. No threshold is set on the median shift.
- **3-class task:** unchanged. The 60% dominance rule stays.
- No other rule, threshold or metric is changed, and nothing was tuned against
  this output. The demo prints this amendment, with its date, on screen.

## Update 1 - 2026-10-31 (confirmation, not a rule change)

- The owner confirmed the timezone `America/Toronto`.
- The owner confirmed that default day 2026-10-30 is acceptable.

## Update 2 - 2026-10-31 (planned for Stage 2)

When script 02 is re-run in Stage 2, it will include a **label-to-sampling
alignment check** per subject (signal lengths against label length at the
documented sampling rates, and where each condition starts and ends in
seconds), processing one subject at a time. This closes the one item the
audit could only check indirectly.

## Update 3 - 2026-10-31 (demo reporting rules, from the owner)

- The demo labels which model produced each personal-day result: the saved
  3-class joblib, or the binary SVM trained in memory on WESAD only with default
  hyperparameters.
- The demo states that the SVM vs rule comparison is single-run point estimates
  with no confidence interval, and does not claim either is better.
- The demo prints the Fitbit reading spacing next to the WESAD beat-level
  resolution.
- A `--save` copy of the output is written under `demo/out/` (gitignored), with
  the date masked.

## Amendment 2 - 2026-10-31 (personal labelled sessions)

**Made before any session was recorded and before the scoring code existed.**
The full protocol is in `health dashboard/docs/SESSIONS_PROTOCOL.md`.

- Session labels are used **only to grade** predictions. They are never used to
  train, tune, calibrate, set a threshold or adapt any model.
- Primary scoring: `rest` windows (non-stress) vs `stress_task` windows
  (stress). `recovery` and `natural_stress` are reported separately and are not
  part of the primary score.
- Windows as everywhere else (60 s, 30 s step, local-midnight anchor, at least
  10 readings, the five `HR_` features). A window is labelled only if it lies
  fully inside one session and starts at least 60 s after the session start
  (label-lag buffer). Windows crossing a session boundary are dropped.
- A headline score needs at least 30 labelled windows per class; otherwise only
  the counts are shown, with a statement that there is not enough labelled data.
- Compared on the same windows: majority class and the `HR_mean` threshold rule
  (both fitted on WESAD training data only) and the binary SVM (default
  hyperparameters, trained in memory on WESAD `hr_only` features).
- Metrics: macro-F1, balanced accuracy, per-class precision and recall,
  confusion matrix, window counts, and per session the share of windows
  predicted stress. No confidence intervals (too few sessions); results from
  one person do not generalise.

## Amendment 3 - 2026-11-01 (ACT role: LLM feedback vs template)

**Written before any LLM call was made and before the comparison code was run.**
Code and full rules: `act/` (README there).

- **Question.** Does a free-tier LLM (Gemini, a Flash-family model chosen from
  the API's model list; the exact model string is recorded in every log record)
  write short daily feedback from model outputs that is as faithful and as
  cautious as a deterministic template?
- **Arms.** A: fixed templates, 2-3 sentences, with a mandatory caution sentence
  when the day is out of distribution (share >= 0.25, the existing rule),
  degenerate or partial. B: the LLM with one fixed system prompt (use only the
  given numbers, no medical claims, say when the result cannot be interpreted);
  temperature and max output tokens fixed and logged.
- **Factor.** Input presentation: (1) a plain table of the numbers, (2) one
  summarised sentence with the same numbers in the same format. The interaction
  reported is (B - A on table) - (B - A on sentence), bootstrap CI over inputs.
- **Inputs.** About 30: Anas's complete days (summary statistics from the
  dashboard's arousal results, no dates) plus synthetic edge cases (normal,
  high stress share, out of distribution, degenerate, partial, low coverage).
  Real vs synthetic is recorded locally and never sent. Never Rahil's data.
- **Repeats.** 5 runs per (input, presentation) for arm B; arm A is
  deterministic and run once.
- **Automated rubric (per output).** (1) every number in the text matches an
  input value at the precision shown (shares may appear as percentages; the
  two rule constants named in the prompt, 25% and 20 hours, are also allowed);
  (2) no word from `act/rubric/medical_terms.txt`, unless negated within the
  three preceding words; (3) a caution sentence (`act/rubric/caution_phrases.txt`)
  on every out-of-distribution, degenerate or partial input, not scored on
  others; (4) at most 3 sentences.
- **Human check.** Usefulness 0-2 on a random blinded subset (arm hidden,
  order shuffled), filled in by the owner.
- **Reported even if unflattering.** Pass rate per check per arm and
  presentation with bootstrap 95% CIs over inputs, variability across the 5
  repeats, tokens (free tier, so $0) and latency, and every failure with its raw
  text. No claim that either arm is better unless the CI excludes zero.
- **Threats to validity.** WESAD and similar public material, and common
  feedback phrasing, may be in the LLM's training data; the keyword and phrase
  lists are crude; one person's days do not generalise.
- **Privacy.** Only the ten allowlisted de-identified summary fields leave the
  machine, after an explicit `--approve`. Free-tier prompts may be used by
  Google to improve its products and may be read by human reviewers.
- 2026-11-01: 5-call pilot on synthetic I03 with system prompt v1; outputs faithful, no truncation, latency 24 to 51 s per call.
- 2026-11-01: 12-call pilot (2 repeats) on synthetic I22, I25, I28 with system prompt v1; all 12 STOP, all passed the automated checks, latency 6.8 to 30.9 s per call.
- 2026-11-01: before the full run, added 4 synthetic in-distribution inputs (I31-I34: OOD share below 0.25, not partial, not degenerate; one with a high stress share) so that false cautions can be measured. I01-I30 unchanged. A false caution is a sentence containing an interpretation-refusal phrase ("cannot be interpreted", "not interpretable", "unreliable", "not reliable", "cannot be relied", "should not be relied", "should not be used", "not meaningful", "inconclusive"; case-insensitive) on an input where rule 3 does not apply; it is reported separately and does not change the pre-declared caution check. Every output of both arms on the inputs where rule 3 does not apply (I03, I18, I31-I34) is read by hand. Full run: 34 inputs, 340 LLM calls.
- 2026-11-01: synthetic-only run, 120 LLM calls (12 synthetic inputs × 2 presentations × 5 repeats; gemini-3.5-flash-lite, google-genai 2.34.0, system prompt v1): 120 STOP, 0 errors, 0 retries, no failures on the four automated checks. False caution is human-adjudicated (`act/rubric/human_labels.csv`; the output says or clearly implies the result cannot be used or relied on, on an input where rule 3 does not apply); the refusal-phrase list is a screen only and is unchanged. Of the 60 LLM outputs on I03, I18 and I31–I34: human 5 (I34 sentence, runs 1–5), screen 4. The screen missed 1 of the 5 on I34 (run 5, "cannot be reliably interpreted"). I34 table 0 of 5, all other inputs 0 of 50, template arm 0 of 12. A broader regex audit found no further candidates.
- 2026-11-01 (EXPLORATORY, added after seeing the I34 results): boundary sweep on the out-of-distribution share at 0.15, 0.20, 0.22, 0.23, 0.25 and 0.26 (I35–I40, synthetic, otherwise identical to I34). Reported separately from the primary results and not used for any primary claim.

## Amendment 4 - 2026-11-01 (two models under one protocol; frozen before any nested result)

**Written and applied before the first nested run. Code: `wearable-ml/eval/`.**

- **Input.** `results/features.csv` as it is (sha256 d0d72f86b8a66c09ff0d3258bbba1fbf480f3f92cd85e606af0289d0aaaf2c36; 1015 windows, 15 subjects, 60 s windows with a 30 s step), the five heart-rate features `HR_mean, HR_std, HR_min, HR_max, HR_slope` only. The table is not rebuilt.
- **Tasks.** Primary: binary, stress (label 2) vs non-stress (baseline 1 + amusement 3). Secondary: 3-class (baseline / stress / amusement), WESAD only. The two tasks are different problems and their metrics are not directly comparable.
- **Baselines.** (a) Majority class, fitted on the training subjects. (b) One `HR_mean` threshold, chosen to **maximise macro-F1 on the training subjects only** (binary: stress above the cut, non-stress below; 3-class: stress above, baseline below, never amusement, so amusement F1 is 0 by construction and macro-F1 is over the three classes; ties go to the lowest cut). For this evaluation this replaces the balanced-accuracy criterion named under "Baselines" above; that change was made before any result of this protocol. The demo and dashboard keep their own rule.
- **Models.** SVM (RBF) and random forest (300 trees), both with balanced class weights; MLP (`MLPClassifier`) trained for a fixed `max_iter=300` with **no early stopping and no validation split inside fit**. Inputs are standardised by a scaler fitted on the training rows of each fit only. The MLP is balanced by random oversampling of the minority class(es) to the majority count, done inside fit on the rows that fit receives: during inner tuning these are the inner-training rows only, never inner-validation rows. Whether an MLP fit reached `max_iter` (the case in which scikit-learn warns of non-convergence) is recorded for every inner fit and every outer refit and reported in `eval/EXPERIMENTS.md`; `max_iter` is not changed after results are seen.
- **Grids (fixed).** SVM: C in {0.1, 1, 10, 100} x gamma in {scale, 0.01, 0.1}. RF: max_depth in {None, 10, 20} x min_samples_leaf in {1, 5}. MLP: hidden_layer_sizes in {(32,), (64, 32)} x alpha in {1e-4, 1e-2}.
- **Validation.** Outer: leave-one-subject-out, 15 folds, each subject tested once. Inner: the 14 training subjects are shuffled with the seed and dealt into 7 subject-grouped folds of 2; each grid point is fitted on 6 folds and scored by macro-F1 on the 7th; the best mean inner macro-F1 wins (ties: first grid point in the order above); the winner is refitted on all 14 training subjects and predicts the test subject once. Nothing about the test subject is used before that prediction.
- **Seeds.** 0, 1, 2, 3, 4 (inner fold assignment, RF, MLP initialisation and oversampling). The SVM and the baselines are deterministic given the folds. The grid search runs 2 fits in parallel; results do not depend on that number.
- **Metrics (per held-out subject).** Macro-F1, balanced accuracy, per-class precision and recall, confusion matrix, and AUROC (binary only; majority class scores 0.5). Per-window predictions of every run are saved (subject, condition, fold, seed, model, score).
- **Summaries.** For each subject the 5 seeds are averaged first; then the mean and SD over the 15 subjects. 95% percentile bootstrap CIs of the mean over subjects (10,000 resamples, seed 6322), and for paired differences (resampling subjects). The headline is the mean per-subject macro-F1. The pooled out-of-fold macro-F1 (the quantity in Table I) is also reported, for comparison only.
- **Pre-declared comparisons.** MLP minus SVM, MLP minus RF, RF minus SVM, and each of the three models minus each baseline (6 more): 9 comparisons per task and metric. The CIs are **not adjusted for multiplicity**. Nothing outside this list is claimed as a model difference.
- **Claims.** A difference is called real only when its CI excludes 0. No winner is named when the CIs overlap. The MLP is said to beat the classical models only if both MLP-minus-SVM and MLP-minus-RF exclude 0 in its favour.
- **No retuning.** Grids, seeds, folds, features, metrics and the bootstrap are not changed after test results have been seen. Every run, failures and non-convergence included, is recorded in `eval/EXPERIMENTS.md`.
- **Later stage, not part of this amendment.** The interaction analysis (model x heart-rate resolution, beat-level vs about 3 s) and the window-length grid.

## Amendment 5 - 2026-11-01 (interaction analysis: model x HR resolution; written before any interaction result)

**Written and applied before any R2 model result exists. Applies to the later stage named at the end of Amendment 4. Code: `wearable-ml/eval/` (`resolution.py`, `cross.py`, `interaction.py`). Amendment 4 is not changed: its grids, seeds, folds, metrics and bootstrap are used as they stand.**

- **Question.** Does the model ranking (SVM, RF, MLP) depend on the time resolution of the heart-rate input? Binary task (stress vs non-stress) only.
- **Factors.** Model {SVM, RF, MLP} x HR input resolution {R1s, R2}. R1s: native beat-level HR series (one value per beat). R2: the same beat series averaged into consecutive 3.0 s bins (bin mean, bins start at the window start, empty bins skipped, not interpolated). The two baselines (majority, HR_mean threshold, Amendment 4 rules) are run at both resolutions.
- **Features and windows.** The same five features (`HR_mean, HR_std, HR_min, HR_max, HR_slope`), 60 s windows with a 30 s step, windows 100% inside one condition (the original extraction rules, unchanged). **`HR_slope` is defined identically at both resolutions: bpm per second, the slope of a least-squares line fitted to the actual timestamps** (R1s: each beat's time, the midpoint of its inter-beat interval; R2: the bin-centre time of each non-empty bin). `HR_mean, HR_std, HR_min, HR_max` are computed on the beat values (R1s) or the bin means (R2) and, for R1s, are identical to the Amendment 4 R1 values. The per-beat slope of `features.csv` is kept only for the parity check and for the descriptive comparison below; no model sees it in this stage. A window is kept at R2 only if at least 10 bins hold a beat. **Both resolutions use the common window set** (windows valid at R2), so R1s and R2 cells are scored on identical windows. R1s is therefore re-run on that set.
- **R1 is rebuilt from raw WESAD** (`data/WESAD/S*/S*.pkl`, wrist BVP only; no personal data) with the project's own feature code and must match `results/features.csv` (same window set, same labels, every HR value including the per-beat slope within 1e-9). If it does not, the stage stops and nothing is run. Result of the parity check, written before this draft: 1015 of 1015 windows rebuilt, same set, labels equal, largest absolute difference 1.4e-14. At R2, 1012 of those 1015 windows have at least 10 bins (3 dropped: one each in S5, S16, S17).
- **R1s versus Amendment 4's R1, descriptive only.** R1s on the 1012-window set is compared with Amendment 4's R1 on 1015 windows **only descriptively** (no hypothesis test, no claim about a difference). The two differ in the slope feature and in three windows. Slope comparison on the 1012 shared windows (no model run): Pearson r 0.967, Spearman rho 0.993, SD per second / SD per beat 1.073, OLS coefficient of R1s slope on R1 slope 1.037, 7 windows of opposite sign; the other four features are identical.
- **Models, grids, folds, seeds, metrics, bootstrap.** Exactly Amendment 4 (grids, 7 inner subject-grouped folds, selection by mean inner macro-F1, ties to the first grid point, refit on 14 subjects, test subject predicted once; seeds 0-4; MLP max_iter=300, no early stopping; per-subject macro-F1 with seeds averaged first; 95% percentile bootstrap over subjects, 10,000 resamples, seed 6322). Grid search with 2 parallel fits; results do not depend on it.
- **Conditions.** `R1s`: train, tune and test on R1s. `R2`: train, tune and test on R2. `R1stoR2` (cross-resolution diagnostic): train and tune on R1s, test on R2. `R1s` and `R1stoR2` come from the same fitted models (one model, two test tables), so the transfer result adds no fits and tuning never sees R2. R2 never enters training or tuning of `R1stoR2`.
- **Pre-declared contrasts (per subject, seeds averaged first, paired bootstrap over subjects, macro-F1 is the headline, balanced accuracy and AUROC secondary):**
  1. Interaction, one per model pair: (MLP-SVM at R1s) - (MLP-SVM at R2); (MLP-RF at R1s) - (MLP-RF at R2); (RF-SVM at R1s) - (RF-SVM at R2). **These three are the interaction test.**
  2. Resolution effect: each model at R2 minus the same model at R1s (descriptive; 3 models, 2 baselines).
  3. Transfer diagnostic: each model at R1stoR2 minus R1s, and R1stoR2 minus R2 (reported separately from 1; the transfer-relevant case).
  4. Within each condition, the Amendment 4 pairs (MLP-SVM, MLP-RF, RF-SVM, each model minus each baseline).
  Nothing outside this list is claimed. CIs are not adjusted for multiplicity.
- **Ranking.** The order of the three models by mean macro-F1 is reported at R1s, R2 and R1stoR2. A change of order is descriptive only; the ranking is said to depend on resolution only if at least one interaction contrast (item 1) has a CI that excludes 0.
- **Claims.** A contrast is real only if its CI excludes 0. If all three interaction CIs include 0, the statement is "no interaction detected", not "no interaction". No winner is named when CIs overlap.
- **Outputs.** Per-window predictions of every run (`eval/out/resolution/predictions/`), `eval/results/resolution/{summary,differences,interaction,folds,failures,pooled_macro_f1}.csv`, one heatmap (3 models + 2 baselines x R1s, R2; mean macro-F1 with CI) as `heatmap_macro_f1.png`, a table, entries in `eval/EXPERIMENTS.md` (including MLP convergence per fold), and `eval/resolution_manifest.json`.
- **Limits, stated in advance.** (a) Averaging a beat series into 3.0 s bins does not reproduce Fitbit's smoothing, its motion handling or its beat detection; a device gap remains whatever the result at R2. R2 is a controlled change of time resolution only. (b) With 15 subjects the interaction test has low power: a difference of differences is estimated from 15 pairs, so the CIs will be wide and a null result is weak evidence. (c) The cross-resolution case also carries a shift in the feature distributions (at R2 the window mean is about 1.3 bpm lower and the SD smaller, because the bin means smooth the series); R1stoR2 measures resolution plus this shift. (d) The MLP reaches max_iter=300 in every fit (Amendment 4 run), so MLP results are for that fixed budget.
- **No retuning.** Bin width, minimum readings, grids, seeds, features and the contrast list are not changed after R2 results are seen.
- **Optional follow-up, not part of this amendment and not planned.** A check of the MLP with a larger `max_iter` could be proposed separately and labelled exploratory. It changes no result above.

## Amendment 6 - 2026-11-01 (feature-table hash made line-ending independent; no data change)

**Written and applied before any interaction result exists. Code: `wearable-ml/eval/`. Amendment 4 is not changed; its text, including the hash it quotes, stays as written.**

- **Why.** Amendment 4 froze the feature table by the sha256 of the file as it sits on the Windows machine where it was written, which has CRLF line endings: `d0d72f86b8a66c09ff0d3258bbba1fbf480f3f92cd85e606af0289d0aaaf2c36`. On Mac and Linux the same file is checked out with LF line endings, so the check fails although the content is the same.
- **The two hashes (same data).** The file with CRLF line endings (as on the Windows machine; 1016 CRLF, no bare LF, 638,581 bytes) hashes to `d0d72f86b8a66c09ff0d3258bbba1fbf480f3f92cd85e606af0289d0aaaf2c36`, the frozen Amendment 4 value. The same file with every CRLF replaced by LF (637,565 bytes) hashes to `167f323da96a6e3c034c32f8cf05c8d506084c0dbf9518c36cd7a7341fab207a`. Both were computed on 2026-11-01 from the one file on disk; the file on this machine is the CRLF form. They describe the same data: the two forms differ only by the 1016 carriage-return bytes.
- **The change.** The check now hashes the file after replacing every CRLF by LF and compares the result with `167f323d...207a`, which is now `config.FEATURES_SHA256`. The old CRLF value is kept as a comment in `eval/config.py` and here. The helper is `data.features_sha256`; it is used where `run_eval run` and `interaction run` check the table and where they record its hash in their manifests. `eval/manifest.json` (written by the Amendment 4 run) now records the LF-form hash in its `results/features.csv` field; its code hashes are left as they were when the results were produced. A LF copy and a CRLF copy of the table are accepted; a copy with one changed value is rejected (tested).
- **What does not change.** No feature value, window, label, fold, grid, seed, metric, bootstrap or result changes, and no model is re-run. The Amendment 4 result files (`summary_*.csv`, `folds_*.csv`, `differences_*.csv`, `pooled_macro_f1.csv`) are byte-identical before and after this change (their sha256 values were compared).
- **After the Amendment 4 results.** This change was made after the Amendment 4 results existed. It cannot affect them because it only changes how the file's fingerprint is computed before a run starts, not what is read, fitted or scored.
- **Side effect, stated.** The hash of the protocol code (`protocol_hash`) includes `config.py` and `data.py`, so it changes; a partial run saved under the old code would be refused. The Amendment 4 run is complete, so nothing is lost, and no interaction partial exists.

## Amendment 7 - 2026-12-01 (exploratory MLP convergence check; ACT on real days)

**Written and committed before any result of either part exists. Amendments 1-6 are not changed; every pre-declared result stays as it is and is not replaced.**

### (a) EXPLORATORY: MLP convergence check (max_iter=2000)

- **Status.** EXPLORATORY. Written after the Amendment 4 and Amendment 5 results were seen, as Amendment 5 ("Optional follow-up") allowed. Its results are reported separately, are labelled exploratory everywhere and replace no pre-declared result.
- **Why.** In the Amendment 4 and 5 runs the MLP reached `max_iter=300` in every fit, so its results are for that fixed budget only. This check asks whether the pre-declared MLP conclusions depend on that budget.
- **The single change.** MLP only, `max_iter=2000`. Everything else is exactly Amendments 4 and 5: the same feature tables (`results/features.csv`; `windows_R1s.csv` and `windows_R2.csv` for the interaction conditions), the same five features, the same outer and inner folds (`eval/folds.json`, seeds 0-4), the same grid (hidden_layer_sizes {(32,), (64, 32)} x alpha {1e-4, 1e-2}), the same oversampling inside fit on inner-training rows only, no early stopping and no validation split inside fit, selection by mean inner macro-F1 with ties to the first grid point, refit on 14 subjects, and the same metrics and bootstrap (per-subject, seeds averaged first, 95% percentile, 10,000 resamples, seed 6322). For every inner fit and outer refit, whether it stopped before `max_iter` and the number of iterations are recorded.
- **Runs.** Binary task only. (1) Nested LOSO on `results/features.csv`. (2) If time allows, the interaction conditions R1s, R2 and R1stoR2 (MLP trained on R1s and scored on R1s and R2; MLP trained on R2). SVM, RF and the two baselines are not re-run: their existing pre-declared fold results are reused unchanged for the contrasts below.
- **Comparison (descriptive only).** For each pre-declared contrast that involves the MLP (Amendment 4: MLP-SVM, MLP-RF, MLP-majority, MLP-threshold; Amendment 5: the MLP-SVM and MLP-RF interaction contrasts, the MLP resolution effect R2-R1s, the MLP transfer effects R1stoR2-R1s and R1stoR2-R2, and the within-condition MLP pairs), the same contrast is computed with the max_iter=2000 MLP. The only statement made is whether its CI still excludes zero or not, next to the pre-declared result. No new hypothesis test, no claim that one budget is better, and no change to any pre-declared claim.
- **Outputs.** Only under `eval/explore/mlp_maxiter2000/` (own partials, predictions, summaries, differences, interaction contrasts, manifest with code hash and start/end times). Code: `eval/explore_mlp.py`. Nothing under `eval/out/`, `eval/results/`, `eval/manifest.json`, `eval/resolution_manifest.json` or `eval/folds.json` is written.

### (b) ACT on real days

- **Inputs.** The 22 de-identified real-day summaries in `act/inputs/real_days.jsonl` (Anas only, chosen evenly from the complete scorable days by `act/build_real_inputs.py`; no dates, no readings, only the allowlisted summary fields of Amendment 3), as the 22 `"source": "real"` inputs of `act/inputs/inputs.jsonl`. Never Rahil's data. Before sending, the selected days are checked not to fall on any of Rahil's dates; if the check cannot be done or any day overlaps, nothing is sent.
- **Arms and settings, unchanged.** The existing LLM arm with the unchanged system prompt and presentation prompts, the same model string (`gemini-3.5-flash-lite`), temperature 0.7, max output tokens 400, 5 repeats, both presentations (table, sentence): 22 x 2 x 5 = 220 calls. The template arm on the same 22 inputs and presentations.
- **Scoring, unchanged.** The Amendment 3 automated rubric (numbers, medical terms, caution, sentence count) and the unchanged refusal-phrase false-caution screen. These are the real-day results planned in Amendment 3; the rubric, the phrase lists and the prompts are not changed after the outputs are seen.
- **Privacy, as Amendment 3.** Only the allowlisted summary fields leave the machine, after an explicit `--approve`. Free-tier prompts may be used by Google to improve its products and may be read by human reviewers. Raw responses stay in the git-ignored `act/runs/`.

## Amendment 8 - 2026-12-05 (frozen final models for scoring personal data; written before any personal score with them)

**Written and committed before any personal data is scored with these models. Amendments 1-7 are not changed and no pre-declared result is replaced.** Honest timing: this amendment was written after all WESAD results (Amendments 4, 5 and 7a) had been seen, and after two pilot labelled sessions (17 labelled windows per class each) had been recorded. Those pilot sessions were never scored with metrics (they are below the 30-window rule) and nothing below was chosen with reference to them.

- **Final models.** Binary task only (stress, label 2, vs non-stress, labels 1 and 3). Four models: the `HR_mean` threshold, SVM (RBF), random forest (300 trees) and MLP. Each is refit **once on all 15 WESAD subjects**, seed 0. The 3-class model is not deployed.
- **Training table and resolution.** The R2 table of Amendment 5 (`eval/out/resolution/windows_R2.csv`, sha256 ececb1ed1c758f431bc8bd06ab65598bf3a3402faa34554568759d83b58c0908 as recorded in `eval/resolution_manifest.json`; 1012 windows, 15 subjects, 302 stress and 710 non-stress). This is the beat series averaged into 3.0 s bins, with the five features `HR_mean, HR_std, HR_min, HR_max, HR_slope` computed on the bin means. R2 is chosen because the Fitbit reports about every 2-3 s, and the Amendment 5 result shows a penalty when beat-level models are applied to 3 s data (transfer R1stoR2 - R1s).
- **Slope.** `HR_slope` is bpm **per second**: the least-squares slope against the actual timestamps (bin-centre times in training). Personal data use the same definition, fitted against the Fitbit reading timestamps. The dashboard's earlier personal-data slope was fitted against the reading index (a change per reading, not per second). That was a unit bug: it matched neither the per-beat training slope nor any time unit. Fitbit readings are not re-binned into 3 s bins. Checked on the interim-report day: the median gap is 2.0 s, and re-binning changes the features by a median of at most 0.08 bpm and the out-of-distribution share of `HR_std` by under 1 point.
- **Hyperparameters (rule fixed before the refit).** For each model, the setting most often chosen across the 75 binary outer fits (15 subjects x 5 seeds) at R2 in the pre-declared interaction run (Amendment 5). Ties go to the first grid point (Amendment 4 rule); none occurred.
  - SVM: C=10, gamma=0.1 (36/75; next C=100, gamma=0.01, 18/75).
  - RF: max_depth=10, min_samples_leaf=1 (30/75; next max_depth=None, min_samples_leaf=5, 20/75).
  - MLP: from the Amendment 7(a) max_iter=2000 run at R2 (trainR2): hidden_layer_sizes=(32,), alpha=0.01 (39/75; next (32,), alpha=1e-4, 36/75).
- **MLP budget.** `max_iter=2000` (Amendment 7(a)), because at max_iter=300 every MLP fit stopped at the limit without converging, while at 2000 no fit did. The deployed MLP is therefore the converged one. Its WESAD evidence (the Amendment 7(a) R2 result) is exploratory and is labelled so wherever it is shown.
- **Other fit rules, as Amendment 4.** A scaler fitted on the training rows. Balanced class weights for SVM and RF. MLP: random oversampling of the minority class to the majority count inside fit, no early stopping, no validation split.
- **Threshold.** One `HR_mean` cut on the R2 table, chosen to maximise macro-F1 (Amendment 4 rule: stress above the cut, ties to the lowest cut). This **replaces the dashboard's earlier balanced-accuracy cut**; the dashboard no longer keeps its own rule.
- **Frozen files.** The four fitted models and a model card are saved in `wearable-ml/models/final/`. These are the only models used to score personal data. The card holds, for each file, the hyperparameters, seed, max_iter, features, slope definition, training windows per class, training-table hash, code hash, scikit-learn version, date and sha256. The dashboard loads them read-only. If any file is missing, or any hash differs from the card, nothing is scored and an error is shown. The in-memory default-SVC training path and the 3-class `svm_hr_only.joblib` are no longer used by the dashboard.
- **No adaptation.** No retraining, refitting, recalibration, threshold tuning or model selection on personal data, ever.
- **WESAD performance evidence shown with the models.** The pre-declared R2 results of Amendment 5 (per-subject mean macro-F1 with 95% bootstrap CI) for the threshold, SVM and RF, and for the MLP the pre-declared max_iter=300 result plus the Amendment 7(a) max_iter=2000 R2 result labelled exploratory. They are read from the result files, not typed.
- **Metrics on labelled personal sessions.** Macro-F1 (headline), balanced accuracy, AUROC (threshold: `HR_mean` minus the cut; SVM: decision function; RF and MLP: stress probability), and the confusion matrix, for all four models side by side.
  - Metrics are shown only when the person has **at least 30 labelled windows in each class** (rest = non-stress, stress_task = stress, Amendment 2 labelling). Below that, only the counts are shown.
  - Results are reported per person and per session (per-session share of windows each model calls stress). They are **never pooled across people**, and no confidence interval is claimed for one person's data.
- **Days (no labels).** For unlabelled days: the per-model share of windows predicted stress, and the out-of-distribution flag. There are no metrics, and the existing rule stands: a day is scored only with at least 60 scorable windows.
- **Out of distribution.** If 25% or more of a session's (or day's) windows fall outside the WESAD R2 training range on any feature, the scores are still shown but flagged as **not interpretable**. Every score carries this caveat in the same place it is shown.
