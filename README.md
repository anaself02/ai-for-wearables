# AI for Wearables

Course project (COEN 6322 / 498) by Anas El Fali and Rahil Shah.

**Goal:** detect stress from **wrist heart rate alone**, the one signal a consumer wearable
reliably gives. A classifier trained on the public WESAD laboratory dataset is applied to
heart rate from a Fitbit Air, and the project measures how far that transfer can be trusted.

The system follows a sense, think, act pipeline:

| Role | What it is | Where |
|---|---|---|
| **Sense** | Wrist heart rate (heart rate from the WESAD wrist BVP signal for training; a Fitbit Air for our own data) | `wearable-ml/`, `health dashboard/` |
| **Think** | Classifier on 60 s heart-rate windows (30 s step), five features: mean, SD, min, max, slope. Threshold, SVM, random forest and MLP, trained on WESAD only and frozen | `wearable-ml/eval/`, `wearable-ml/models/final/` |
| **Act** | The dashboard scores a day and shows a message with its caveats. The message is either a deterministic **template** or an **LLM** (Gemini), compared with the same rubric and human ratings | `health dashboard/`, `wearable-ml/act/` |

The evaluation protocol was pre-declared in [`wearable-ml/PRE_DECLARED.md`](wearable-ml/PRE_DECLARED.md)
before its results existed. Uploaded personal data is only ever scored, never used for training or tuning.

## Repository layout

```
wearable-ml/       ML pipeline, evaluation, frozen models, demo, ACT experiment
  eval/              nested leave-one-subject-out evaluation and its results
  models/final/      the four frozen models and their model card
  act/               template vs LLM feedback: code, rubric, tests, evidence
  demo/              command-line demo
  docs/              architecture notes; ai_prompts/ holds the prompts given to Claude Code
health dashboard/  Django dashboard: import heart rate, score a day, labelled sessions
```

## Reproduce the WESAD results

The raw WESAD dataset (about 17 GB) is **not** in this repository. Download it and place it as
described in [`wearable-ml/README.md`](wearable-ml/README.md#data), which also has the
setup, the headline results and the test commands.

- Windows: [`wearable-ml/reproduce.ps1`](wearable-ml/reproduce.ps1)
- Linux/macOS: [`wearable-ml/reproduce.sh`](wearable-ml/reproduce.sh)

Both print every step by default and run them with `--run`. The result tables are tracked in
`wearable-ml/eval/results/`, so they can be read without the raw data.

## Run the dashboard

See [`health dashboard/README.md`](health%20dashboard/README.md). In short: create a virtual
environment, install `requirements.txt`, then `manage.py migrate` and `manage.py runserver`.
It scores with the frozen models in `wearable-ml/models/final/` and refuses to run them if a
file does not match its model card.

## ACT evidence

The comparison of template and LLM feedback is in [`wearable-ml/act/`](wearable-ml/act/README.md):

- [`act/runs/`](wearable-ml/act/runs/): every call (`calls.jsonl`, including the raw LLM responses) and the
  scored report (`report.md`, `report.json`).
- [`act/review/`](wearable-ml/act/review/): the filled human rating sheet and caution-labelling sheet
  (`ACT_rating_sheet.xlsx`, `ACT_sweep_labels.xlsx`) with their keys (`ACT_rating_key.csv`, `ACT_sweep_key.csv`).
- [`act/rubric/`](wearable-ml/act/rubric/): the automatic rubric and the human label file.

## Data and privacy

Personal data (our Fitbit exports and the database built from them) is **not included in the repository**
for privacy. See [`health dashboard/docs/ETHICS_AND_PRIVACY.md`](health%20dashboard/docs/ETHICS_AND_PRIVACY.md).

## History

Rahil's earlier interaction and error analysis is kept for the record at the tag
`rahil-analysis-2026-11-01`.
