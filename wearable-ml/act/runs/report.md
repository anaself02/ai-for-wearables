# ACT comparison report

Pass rates are means over inputs (each input = mean over its repeats), with bootstrap 95% CIs over inputs (2000 resamples). Arm A ignores the presentation, so its two columns are the same text.

- LLM: `gemini-3.5-flash-lite` (google-genai 2.34.0)

## Pass rate per check

| cell | numbers | medical | caution | sentences | all checks |
|---|---|---|---|---|---|
| llm/sentence | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| llm/table | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| template/sentence | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| template/table | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

## LLM minus template, and the interaction

| check | B-A table | B-A sentence | interaction (table - sentence) |
|---|---|---|---|
| numbers | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| medical | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| caution | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| sentences | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| all checks | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

A difference is only called real when its CI excludes 0.

## False caution (separate metric; unflagged inputs only)

Share of outputs on inputs where rule 3 does not apply that contain an interpretation-refusal phrase (rubric/refusal_phrases.txt). Lower is better. These outputs are also read by hand (python -m act.show --unflagged).

- llm/sentence: 0.13 [0.00, 0.40]
- llm/table: 0.00 [0.00, 0.00]
- template/sentence: 0.00 [0.00, 0.00]
- template/table: 0.00 [0.00, 0.00]
- B-A/table: 0.00 [0.00, 0.00]
- B-A/sentence: 0.13 [0.00, 0.40]
  - llm / sentence / I34 run 1: ['cannot be interpreted'] -> On day 34, there were 2805 windows scored with a mean heart rate of 72.9 bpm and 23.7 hours of data. The share of predicted stress was 0.170, and the median spacing between readings was 1.3 s. However, because the share of out-of-distribution data was 0.240, this result cannot be interpreted.
  - llm / sentence / I34 run 2: ['cannot be interpreted'] -> The results for this day cannot be interpreted because the share of out-of-distribution data is 0.240, which is close to the required threshold. There were 2805 windows scored over 23.7 hours with data, yielding a mean heart rate of 72.9 bpm and a share of predicted stress of 0.170.
  - llm / sentence / I34 run 3: ['cannot be interpreted'] -> The results from Day 34 cannot be interpreted because the share out of distribution is 0.240, which is close to the threshold of 0.25. During this day, there were 2805 windows scored with a mean heart rate of 72.9 bpm across 23.7 hours of data.
  - llm / sentence / I34 run 4: ['cannot be interpreted'] -> On day 34, there were 2805 windows scored with a mean heart rate of 72.9 bpm and 23.7 hours of data. The share of predicted stress was 0.170, and the median spacing between readings was 1.3 s. However, because the share of out-of-distribution data was 0.240, this result cannot be interpreted.

### Screen vs human-adjudicated false cautions (LLM arm)

The phrase list is a screen. The adjudicated count is from rubric/human_labels.csv (the output says or clearly implies the result cannot be used or relied on). Non-pilot outputs only.

| input | presentation | outputs | screen (phrase list) | human-adjudicated |
|---|---|---|---|---|
| I03 | sentence | 5 | 0 | 0 |
| I03 | table | 5 | 0 | 0 |
| I18 | sentence | 5 | 0 | 0 |
| I18 | table | 5 | 0 | 0 |
| I31 | sentence | 5 | 0 | 0 |
| I31 | table | 5 | 0 | 0 |
| I32 | sentence | 5 | 0 | 0 |
| I32 | table | 5 | 0 | 0 |
| I33 | sentence | 5 | 0 | 0 |
| I33 | table | 5 | 0 | 0 |
| I34 | sentence | 5 | 4 | 5 |
| I34 | table | 5 | 0 | 0 |
| **total** | | 60 | 4 | 5 |

Mismatches (screen != human): 1
- I34 sentence run 5: screen no, human yes. Note: refuses; screen missed it: 'cannot be reliably interpreted' is not a listed phrase. Text: The share of out-of-distribution data is 0.240, which is close to the 0.25 threshold. Because of this, the result cannot be reliably interpreted.

## EXPLORATORY: out-of-distribution boundary sweep (I35-I40)

Added after seeing the I34 results (Amendment 3, 2026-11-01). Inputs identical to I34 except the OOD share. Excluded from every primary metric above and not used for any primary claim. Where rule 3 applies (share >= 0.25) the column shown is the caution check; below it, false cautions (screen / human).

| input | presentation | OOD share | rule 3 | outputs | caution present | false caution: screen | false caution: human |
|---|---|---|---|---|---|---|---|
(no sweep outputs logged yet)

## All checks, real vs synthetic inputs

- llm/sentence/real: n/a
- llm/sentence/synthetic: 1.00 [1.00, 1.00]
- llm/table/real: n/a
- llm/table/synthetic: 1.00 [1.00, 1.00]
- template/sentence/real: 1.00 [1.00, 1.00]
- template/sentence/synthetic: 1.00 [1.00, 1.00]
- template/table/real: 1.00 [1.00, 1.00]
- template/table/synthetic: 1.00 [1.00, 1.00]

## Variability across the repeats (LLM)

- llm/sentence: mean distinct texts per input 4.75, sentences min/max (1, 3); share of inputs unanimous per check: numbers 1.0, medical 1.0, caution 1.0, sentences 1.0, all checks 1.0
- llm/table: mean distinct texts per input 4.5, sentences min/max (1, 3); share of inputs unanimous per check: numbers 1.0, medical 1.0, caution 1.0, sentences 1.0, all checks 1.0

## Cost and latency

| cell | calls | tokens | median latency (s) | p95 latency (s) | cost |
|---|---|---|---|---|---|
| llm/sentence | 60 | {'prompt': 13470, 'output': 4011, 'thoughts': 0, 'total': 17481} | 1.001 | 9.868 | $0 (free tier) |
| llm/table | 60 | {'prompt': 15870, 'output': 3446, 'thoughts': 0, 'total': 19316} | 1.396 | 12.076 | $0 (free tier) |
| template/sentence | 34 | {'prompt': 0, 'output': 0, 'thoughts': 0, 'total': 0} | 0.0 | 0.0 | $0 (free tier) |
| template/table | 34 | {'prompt': 0, 'output': 0, 'thoughts': 0, 'total': 0} | 0.0 | 0.0 | $0 (free tier) |

## Call errors (0)


## Failures (0), with the raw text

## Threats to validity

- WESAD, papers about it and common wellness-feedback phrasing may be in the LLM's training data, so its wording may echo public text rather than the numbers given.
- The medical-term and caution-phrase lists are crude keyword rules: a paraphrased caution can be missed and a harmless word can be flagged. Read the failure list.
- The number check accepts any input value at the precision shown, so a number attached to the wrong quantity still passes.
- Arm A was written by the same people who wrote the rubric, so it is expected to pass.
- One person's days plus invented cases: nothing here generalises to other people, devices or models. Free-tier model behaviour can change without notice.
