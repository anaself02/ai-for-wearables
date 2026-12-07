"""Refit and freeze the four final binary models of PRE_DECLARED.md Amendment 8.

    python -m eval.freeze_final            refit, save to models/final/, write the card
    python -m eval.freeze_final --check    refit in memory and compare with the saved card

Input: the R2 table of Amendment 5 (eval/out/resolution/windows_R2.csv, 3 s bins,
HR_slope in bpm per second), refused unless its sha256 equals the one recorded in
eval/resolution_manifest.json and the R1 parity check passed. WESAD only: no
personal data is read.

Hyperparameters are not typed here: for each model they are the setting most often
chosen across the 75 binary outer fits at R2 (pre-declared interaction partials for
SVM and RF; the Amendment 7a max_iter=2000 trainR2 partials for the MLP), ties to the
first grid point. The result must equal the values written in Amendment 8, or
nothing is saved.

Each model is fitted once on all 1012 windows, seed 0, with the Amendment 4 fit rules
(models.make). What is saved is plain scikit-learn or JSON, so a reader needs no code
from this repository to unpickle it:

    models/final/threshold.json   the HR_mean cut (stress above it)
    models/final/svm.joblib       Pipeline(StandardScaler, SVC)
    models/final/rf.joblib        Pipeline(StandardScaler, RandomForestClassifier)
    models/final/mlp.joblib       Pipeline(StandardScaler, MLPClassifier); the
                                  oversampling wrapper is only needed to fit
    models/final/model_card.json  everything Amendment 8 lists, with each file's sha256

The WESAD evidence in the card is read from eval/results/resolution/summary.csv
(pre-declared, Amendment 5) and eval/explore/mlp_maxiter2000/summary_interaction.csv
(exploratory, Amendment 7a). Randomness: seed 0 only.
"""

import argparse
import glob
import hashlib
import io
import json
import os
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, models, resolution
from .data import sha256

FINAL_DIR = os.path.join(config.ML_DIR, "models", "final")
CARD = "model_card.json"
SEED = 0
MLP_MAX_ITER = 2000                      # Amendment 8, citing Amendment 7a
NAMES = ["threshold", "svm", "rf", "mlp"]
FILES = {"threshold": "threshold.json", "svm": "svm.joblib", "rf": "rf.joblib", "mlp": "mlp.joblib"}
RESOLUTION_PARTIALS = os.path.join(config.OUT_DIR, "resolution", "partial")
EXPLORE_PARTIALS = os.path.join(config.EVAL_DIR, "explore", "mlp_maxiter2000", "partial")
R2_SUMMARY = os.path.join(config.EVAL_DIR, "results", "resolution", "summary.csv")
EXPLORE_SUMMARY = os.path.join(config.EVAL_DIR, "explore", "mlp_maxiter2000", "summary_interaction.csv")
CRLF, LF = bytes([13, 10]), bytes([10])
CODE_FILES = ("freeze_final.py", "models.py", "config.py", "resolution.py", "data.py")
SLOPE = ("bpm per second: least-squares slope of the values against their timestamps in "
         "seconds (training: 3 s bin centres; personal data: reading timestamps)")

# Written in Amendment 8 before the refit. The partials must agree, or nothing is saved.
AMENDMENT_8 = {"svm": {"clf__C": 10, "clf__gamma": 0.1},
               "rf": {"clf__max_depth": 10, "clf__min_samples_leaf": 1},
               "mlp": {"clf__alpha": 0.01, "clf__hidden_layer_sizes": [32]}}


class FreezeError(SystemExit):
    """An input does not match what Amendment 8 fixed; nothing is written."""


def load_r2():
    """The R2 table, refused unless its hash matches the resolution manifest."""
    with open(os.path.join(config.EVAL_DIR, "resolution_manifest.json"), encoding="utf-8") as handle:
        expected = json.load(handle)["files"]["windows_R2.csv"]
    if not os.path.exists(resolution.R2_CSV):
        raise FreezeError("R2 table missing: {} (python -m eval.resolution build)".format(resolution.R2_CSV))
    if sha256(resolution.R2_CSV) != expected:
        raise FreezeError("windows_R2.csv does not match eval/resolution_manifest.json")
    _, r2 = resolution.load_tables()                          # refuses if R1 parity failed
    return r2, expected


def chosen_counts(pattern):
    """Counter of chosen settings over the outer fits (one per seed and subject)."""
    counts, seen = Counter(), set()
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as handle:
            for row in json.load(handle)["folds"]:
                if row.get("condition", "R2") != "R2" or (row["seed"], row["subject"]) in seen:
                    continue
                seen.add((row["seed"], row["subject"]))
                counts[json.dumps(row["chosen"], sort_keys=True)] += 1
    return counts, len(seen)


def grid_order(name):
    """Grid points in the Amendment 4 order (the tie-break)."""
    from sklearn.model_selection import ParameterGrid
    return [json.dumps(p, sort_keys=True) for p in ParameterGrid(config.GRIDS[name])]


def most_chosen(name):
    """(setting, count, fits, runner-up) for one model; ties go to the first grid point."""
    if name == "mlp":
        pattern = os.path.join(EXPLORE_PARTIALS, "trainR2_binary_mlp_seed*.json")
    else:
        pattern = os.path.join(RESOLUTION_PARTIALS, "binary_trainR2_{}_seed*.json".format(name))
    counts, fits = chosen_counts(pattern)
    if fits != 15 * len(config.SEEDS):
        raise FreezeError("{}: {} outer fits at R2, expected 75".format(name, fits))
    clean = Counter()
    for key, n in counts.items():                             # drop the one-value max_iter entry
        clean[json.dumps({k: v for k, v in json.loads(key).items() if k != "clf__max_iter"},
                         sort_keys=True)] += n
    order = grid_order(name)
    ranked = sorted(clean.items(), key=lambda kv: (-kv[1], order.index(kv[0])))
    best, n = ranked[0]
    return json.loads(best), n, fits, ({"setting": json.loads(ranked[1][0]), "count": ranked[1][1]}
                                       if len(ranked) > 1 else None)


def fit_all(table):
    """{name: fitted estimator} on all rows, plus the selection record."""
    X, y = table[config.HR_FEATURES], (table["label"] == config.STRESS).astype(int).to_numpy()
    fitted, selection = {}, {}
    threshold = models.make("threshold", "binary", SEED).fit(X, y)
    fitted["threshold"] = threshold
    for name in ("svm", "rf", "mlp"):
        setting, n, fits, runner = most_chosen(name)
        if setting != AMENDMENT_8[name]:
            raise FreezeError("{}: most chosen {} differs from Amendment 8 {}".format(
                name, setting, AMENDMENT_8[name]))
        params = {k: tuple(v) if isinstance(v, list) else v for k, v in setting.items()}
        if name == "mlp":
            params["clf__max_iter"] = MLP_MAX_ITER
        estimator = models.make(name, "binary", SEED).set_params(**params).fit(X, y)
        fitted[name] = estimator
        selection[name] = {"hyperparameters": setting, "chosen_in": n, "outer_fits": fits,
                           "runner_up": runner}
    return fitted, selection


def export(name, estimator):
    """The deployable object: plain scikit-learn (or a dict for the threshold)."""
    from sklearn.pipeline import Pipeline

    if name == "threshold":
        return {"feature": "HR_mean", "cut": float(estimator.threshold_),
                "rule": "stress (1) if HR_mean > cut, else non-stress (0); "
                        "score = HR_mean - cut"}
    if name == "mlp":
        steps = estimator.named_steps
        return Pipeline([("scaler", steps["scaler"]), ("clf", steps["clf"].mlp_)])
    return estimator


def predict(name, obj, X):
    """(labels, scores) of a deployable object on the five-feature frame X."""
    if name == "threshold":
        score = X["HR_mean"].to_numpy(dtype=float) - obj["cut"]
        return (score > 0).astype(int), score
    labels = obj.predict(X).astype(int)
    if name == "svm":
        return labels, obj.decision_function(X)
    return labels, obj.predict_proba(X)[:, 1]


def prediction_hash(labels, scores):
    """sha256 of the labels and the scores rounded to 1e-9 (stable across reloads)."""
    text = ",".join("{}:{:.9f}".format(int(a), float(b)) for a, b in zip(labels, scores))
    return hashlib.sha256(text.encode()).hexdigest()


def serialise(name, obj):
    if name == "threshold":
        return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")
    import joblib
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


def code_hash():
    """sha256 over the code files with CRLF read as LF, so a checkout's line endings
    do not change it (as Amendment 6 does for the feature table)."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        with open(os.path.join(config.EVAL_DIR, name), "rb") as handle:
            text = handle.read().replace(CRLF, LF)
        digest.update(hashlib.sha256(text).hexdigest().encode())
    return digest.hexdigest()


def evidence():
    """WESAD R2 results per model, read from the result files (never typed)."""
    pre = pd.read_csv(R2_SUMMARY)
    pre = pre[pre.condition == "R2"]
    out = {}
    for name in NAMES:
        rows = pre[pre.model == name]
        out[name] = {"pre_declared_R2_amendment5": {
            r.metric: {"mean": r["mean"], "ci_low": r.ci_low, "ci_high": r.ci_high,
                       "n_subjects": int(r.n_subjects)} for _, r in rows.iterrows()}}
    exp = pd.read_csv(EXPLORE_SUMMARY)
    exp = exp[(exp.condition == "R2") & (exp.mlp == "max_iter={}".format(MLP_MAX_ITER))]
    out["mlp"]["exploratory_R2_amendment7a_max_iter_2000"] = {
        r.metric: {"mean": r["mean"], "ci_low": r.ci_low, "ci_high": r.ci_high,
                   "n_subjects": int(r.n_subjects)} for _, r in exp.iterrows()}
    out["mlp"]["note"] = ("The pre-declared R2 MLP used max_iter=300 and never converged; the "
                          "deployed MLP uses max_iter=2000 (converged), whose R2 result is exploratory.")
    return out


def build(table, table_hash):
    """(card dict, {filename: bytes}) for a fresh refit."""
    import sklearn

    fitted, selection = fit_all(table)
    X = table[config.HR_FEATURES]
    y = (table["label"] == config.STRESS).astype(int)
    blobs, entries = {}, {}
    for name in NAMES:
        obj = export(name, fitted[name])
        labels, scores = predict(name, obj, X)
        wrapped = fitted[name].predict(X).astype(int)
        if not np.array_equal(labels, wrapped):
            raise FreezeError("{}: exported model predicts differently from the fitted one".format(name))
        blob = serialise(name, obj)
        blobs[FILES[name]] = blob
        entry = {"file": FILES[name], "sha256": hashlib.sha256(blob).hexdigest(),
                 "seed": SEED, "training_predictions_sha256": prediction_hash(labels, scores),
                 "score": {"threshold": "HR_mean - cut", "svm": "decision_function",
                           "rf": "predict_proba[:, 1]", "mlp": "predict_proba[:, 1]"}[name]}
        if name == "threshold":
            entry.update(cut=obj["cut"], rule="Amendment 4 macro-F1 cut on HR_mean, ties to the lowest cut")
        else:
            entry.update(selection[name])
            entry["fit_rules"] = {"scaler": "StandardScaler fitted on the training rows",
                                  "class_balance": ("random oversampling of the minority class inside fit"
                                                    if name == "mlp" else "class_weight=balanced")}
        if name == "rf":
            entry["n_estimators"] = config.RF_TREES
        if name == "mlp":
            clf = fitted[name].named_steps["clf"]
            entry.update(max_iter=MLP_MAX_ITER, n_iter=int(clf.mlp_.n_iter_), converged=bool(clf.converged_),
                         early_stopping=False)
        entries[name] = entry
    stats = {f: {"min": float(X[f].min()), "max": float(X[f].max()), "mean": float(X[f].mean()),
                 "std": float(X[f].std())} for f in config.HR_FEATURES}
    card = {
        "amendment": "PRE_DECLARED.md Amendment 8",
        "task": "binary: stress (1, WESAD label 2) vs non-stress (0, labels 1 and 3)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_table": {"file": "eval/out/resolution/windows_R2.csv", "sha256": table_hash,
                           "resolution": "R2: beat series averaged into 3.0 s bins (Amendment 5)",
                           "n_windows": int(len(table)), "n_subjects": int(table.subject_id.nunique()),
                           "windows_per_class": {"non_stress": int((y == 0).sum()), "stress": int((y == 1).sum())},
                           "window_seconds": 60, "step_seconds": 30},
        "features": list(config.HR_FEATURES),
        "slope": SLOPE,
        "training_distribution": stats,
        "code_sha256": code_hash(), "code_files": ["eval/" + n for n in CODE_FILES],
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "models": entries,
        "wesad_evidence": evidence(),
        "personal_data_rules": {"min_labelled_windows_per_class": 30, "ood_flag_share": 0.25,
                                "min_scorable_windows_per_day": 60,
                                "never": "retrained, refitted, recalibrated or threshold-tuned on personal data"},
    }
    return card, blobs


def comparable(card):
    """The card without its creation time, for comparing two refits."""
    return {k: v for k, v in card.items() if k != "created_utc"}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m eval.freeze_final")
    ap.add_argument("--check", action="store_true", help="refit in memory and compare with the saved card")
    args = ap.parse_args(argv)
    table, table_hash = load_r2()
    card, blobs = build(table, table_hash)
    path = os.path.join(FINAL_DIR, CARD)
    if args.check:
        with open(path, encoding="utf-8") as handle:
            saved = json.load(handle)
        same = json.loads(json.dumps(comparable(card))) == comparable(saved)
        print("refit matches the saved card:", same)
        return 0 if same else 1
    os.makedirs(FINAL_DIR, exist_ok=True)
    for filename, blob in blobs.items():
        with open(os.path.join(FINAL_DIR, filename), "wb") as handle:
            handle.write(blob)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(card, handle, indent=1)
        handle.write("\n")
    for name in NAMES:
        e = card["models"][name]
        print(name, e["sha256"][:12], {k: e[k] for k in ("hyperparameters", "chosen_in", "cut", "n_iter")
                                       if k in e})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
