"""The WESAD evaluation results shown on the Model page, read from wearable-ml.

Every number on that page comes from a result file the evaluation wrote; none is
typed here. The files are opened read-only under settings.WEARABLE_ML_DIR:

  Table III  eval/results/summary_binary.csv      per-subject mean and 95% CI, models and baselines
  Table IV   eval/results/differences_binary.csv  the 9 pre-declared paired differences
  confusion  eval/results/confusion_binary.csv    pooled over 15 test subjects x 5 seeds
  Table V    eval/results/resolution/interaction.csv  MLP-SVM and MLP-RF interaction
             contrasts, MLP R2 - R1s and MLP R1stoR2 - R1s (pre-declared, max_iter=300)
  heatmap    eval/results/resolution/heatmap_macro_f1.png

All are the pre-declared binary-task results (Amendments 4 and 5). A missing or
unreadable file becomes a readable message on the page, never an error page.
"""

import csv
import os

from django.conf import settings

METRICS = [("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy"), ("auroc", "AUROC")]
MODEL_ORDER = ["majority", "threshold", "svm", "rf", "mlp"]
MODEL_TITLES = {"majority": "Majority class (baseline)", "threshold": "HR_mean threshold (baseline)",
                "svm": "SVM", "rf": "Random forest", "mlp": "MLP (max_iter=300, pre-declared)"}
TABLE_V = [("interaction", "(mlp-svm at R1s) - (mlp-svm at R2)", "MLP-SVM interaction: (MLP-SVM at R1s) - (MLP-SVM at R2)"),
           ("interaction", "(mlp-rf at R1s) - (mlp-rf at R2)", "MLP-RF interaction: (MLP-RF at R1s) - (MLP-RF at R2)"),
           ("resolution", "mlp at R2 - mlp at R1s", "MLP resolution effect: R2 - R1s"),
           ("transfer", "mlp at R1stoR2 - mlp at R1s", "MLP transfer effect: R1stoR2 - R1s")]

FILES = {"table_iii": ("eval", "results", "summary_binary.csv"),
         "table_iv": ("eval", "results", "differences_binary.csv"),
         "confusion": ("eval", "results", "confusion_binary.csv"),
         "table_v": ("eval", "results", "resolution", "interaction.csv")}
#: The only figures the page may serve, by name.
FIGURES = {"heatmap": ("eval", "results", "resolution", "heatmap_macro_f1.png"),
           "confusion": ("eval", "results", "confusion_binary.png")}


class ResultMissing(Exception):
    pass


def path_of(parts):
    return os.path.join(settings.WEARABLE_ML_DIR, *parts)


def _rows(key):
    path = path_of(FILES[key])
    if not os.path.exists(path):
        raise ResultMissing("Result file not found: {}".format(os.path.join(*FILES[key])))
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _ci(row):
    return {"mean": float(row["mean"]), "low": float(row["ci_low"]), "high": float(row["ci_high"])}


def _excludes(row):
    return row["excludes_zero"].strip() == "True"


def table_iii():
    """[(metric title, [(model title, {mean, low, high})])] for the binary task."""
    rows = [r for r in _rows("table_iii") if r["task"] == "binary"]
    out = []
    for metric, title in METRICS:
        by_model = {r["model"]: _ci(r) for r in rows if r["metric"] == metric}
        out.append((title, [(MODEL_TITLES[m], by_model[m]) for m in MODEL_ORDER if m in by_model]))
    return out


def table_iv():
    """[(metric title, [(pair, {mean, low, high}, excludes zero)])] for the binary task."""
    rows = [r for r in _rows("table_iv") if r["task"] == "binary"]
    return [(title, [(r["pair"], _ci(r), _excludes(r)) for r in rows if r["metric"] == metric])
            for metric, title in METRICS]


def confusion():
    """[(model title, [[count, row fraction] x 2] x 2, test windows, seeds)], binary task."""
    rows = [r for r in _rows("confusion") if r["task"] == "binary"]
    out = []
    for model in ("threshold", "svm", "rf", "mlp"):
        cells = {(r["true_class"], r["pred_class"]): (int(r["count"]), float(r["row_fraction"]))
                 for r in rows if r["model"] == model}
        if not cells:
            continue
        first = next(r for r in rows if r["model"] == model)
        classes = ["non-stress", "stress"]
        out.append((MODEL_TITLES[model], [[cells[(t, p)] for p in classes] for t in classes],
                    int(first["n_test_windows"]), int(first["n_seeds"])))
    return out


def table_v():
    """[(quantity, metric title, {mean, low, high}, excludes zero)] (pre-declared, max_iter=300)."""
    rows = _rows("table_v")
    out = []
    for metric, title in METRICS:
        for kind, contrast, label in TABLE_V:
            match = [r for r in rows if r["kind"] == kind and r["contrast"] == contrast
                     and r["metric"] == metric]
            if match:
                out.append((label, title, _ci(match[0]), _excludes(match[0])))
    return out


def load_all():
    """{section: data or None, "errors": {section: message}} for the page."""
    out, errors = {}, {}
    for key, reader in (("table_iii", table_iii), ("table_iv", table_iv),
                        ("confusion", confusion), ("table_v", table_v)):
        try:
            out[key] = reader()
        except (ResultMissing, KeyError, ValueError, OSError) as exc:
            out[key], errors[key] = None, str(exc)
    out["figures"] = {name: os.path.exists(path_of(parts)) for name, parts in FIGURES.items()}
    out["errors"] = errors
    return out


def figure_path(name):
    """The file for one whitelisted figure, or None."""
    parts = FIGURES.get(name)
    if parts is None:
        return None
    path = path_of(parts)
    return path if os.path.exists(path) else None
