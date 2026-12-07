"""Confusion matrices from the saved pre-declared predictions (no refit).

    python -m eval.confusion

Reads eval/out/predictions/{task}_{model}_seed{s}.csv written by `run_eval run`
and writes, into eval/results/:
    confusion_binary.png / .csv      threshold, SVM, RF and MLP, binary task
    confusion_three_svm.png / .csv   SVM, three-class task

Each matrix is pooled over all test subjects and all seeds. The threshold rule
is deterministic, but it has one prediction file per seed like every other
model, so it is counted once per seed and every panel has the same total:
(number of test windows) x (number of seeds). Cells are coloured by the row
fraction (recall per true class) and also print the raw count. Nothing is
recomputed from the data. Randomness: none.
"""

import argparse
import os

import numpy as np
import pandas as pd

from . import config

PREDICTIONS = os.path.join(config.OUT_DIR, "predictions")
RESULTS = os.path.join(config.EVAL_DIR, "results")
CLASS_NAMES = {"binary": {0: "non-stress", 1: "stress"},
               "three": {1: "baseline", 2: "stress", 3: "amusement"}}
TITLES = {"threshold": "Threshold", "svm": "SVM", "rf": "RF", "mlp": "MLP"}


def load(task, model, seeds=config.SEEDS, directory=PREDICTIONS):
    """All seeds' predictions for one task and model, one row per (seed, window).

    Raises if a seed file is missing or the seeds do not hold the same windows,
    because the pooled total would then not be windows x seeds.
    """
    frames, windows = [], None
    for seed in seeds:
        path = os.path.join(directory, "{}_{}_seed{}.csv".format(task, model, seed))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        keys = set(zip(frame["subject"], frame["window_start_s"]))
        if len(keys) != len(frame):
            raise ValueError("{}: duplicate windows".format(path))
        if windows is None:
            windows = keys
        elif keys != windows:
            raise ValueError("{}: windows differ from seed {}".format(path, seeds[0]))
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def matrix(frame, task):
    """Counts (rows = true class, columns = predicted class) in CLASS_NAMES order."""
    labels = list(CLASS_NAMES[task])
    counts = np.zeros((len(labels), len(labels)), dtype=int)
    index = {c: i for i, c in enumerate(labels)}
    for t, p in zip(frame["y_true"], frame["y_pred"]):
        counts[index[int(t)], index[int(p)]] += 1
    return counts


def row_normalise(counts):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)


def long_rows(task, model, counts, n_seeds, n_windows):
    """CSV rows: one per cell, with its count and row fraction."""
    names = list(CLASS_NAMES[task].values())
    fractions = row_normalise(counts)
    return [{"task": task, "model": model, "true_class": names[i], "pred_class": names[j],
             "count": int(counts[i, j]), "row_fraction": float(fractions[i, j]),
             "n_seeds": n_seeds, "n_test_windows": n_windows}
            for i in range(len(names)) for j in range(len(names))]


def figure(panels, task, path):
    """One row of panels, sized for a full-width figure in a two-column IEEE paper (7.16 in)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(CLASS_NAMES[task].values())
    n = len(panels)
    width = 7.16 if n > 1 else 3.5
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})
    fig, axes = plt.subplots(1, n, figsize=(width, 2.3 if n > 1 else 3.0), squeeze=False,
                             constrained_layout=True)
    image = None
    for ax, (model, counts) in zip(axes[0], panels):
        fractions = row_normalise(counts)
        image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, "{:.2f}\n({:d})".format(fractions[i, j], counts[i, j]),
                        ha="center", va="center", fontsize=7.5,
                        color="white" if fractions[i, j] > 0.6 else "black")
        ax.set_title(TITLES.get(model, model))
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names if ax is axes[0][0] else [""] * len(names))
        ax.set_xlabel("predicted")
        if ax is axes[0][0]:
            ax.set_ylabel("true")
        if len(names) > 2:
            ax.tick_params(axis="y", labelrotation=90)
            for label in ax.get_yticklabels():
                label.set_va("center")
    fig.colorbar(image, ax=list(axes[0]), shrink=0.85, label="recall (row fraction)")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build(task, models, name, seeds=config.SEEDS, directory=PREDICTIONS, out_dir=RESULTS):
    """Write {name}.csv and {name}.png. Returns {model: counts}."""
    panels, rows = [], []
    for model in models:
        frame = load(task, model, seeds, directory)
        counts = matrix(frame, task)
        n_windows = len(frame) // len(seeds)
        if counts.sum() != n_windows * len(seeds):
            raise AssertionError("{} {}: {} != {} x {}".format(task, model, counts.sum(),
                                                             n_windows, len(seeds)))
        panels.append((model, counts))
        rows += long_rows(task, model, counts, len(seeds), n_windows)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, name + ".csv"), index=False)
    figure(panels, task, os.path.join(out_dir, name + ".png"))
    return dict(panels)


def main(argv=None):
    argparse.ArgumentParser(prog="python -m eval.confusion").parse_args(argv)
    for task, models, name in (("binary", ["threshold", "svm", "rf", "mlp"], "confusion_binary"),
                               ("three", ["svm"], "confusion_three_svm")):
        for model, counts in build(task, models, name).items():
            print(task, model, counts.tolist())


if __name__ == "__main__":
    main()
