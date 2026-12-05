"""Tests for eval/confusion.py on small hand-built prediction files, plus the real ones if present."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from eval import config, confusion


def predictions(task, model, seed, n_subjects=3, per_subject=4):
    rng = np.random.default_rng(seed)
    labels = list(confusion.CLASS_NAMES[task])
    rows = []
    for s in range(n_subjects):
        for w in range(per_subject):
            rows.append({"task": task, "model": model, "seed": seed, "fold": "S{}".format(s),
                         "subject": "S{}".format(s), "condition": "x", "window_start_s": 30.0 * w,
                         "y_true": labels[w % len(labels)], "y_pred": int(rng.choice(labels)),
                         "score": 0.0})
    return pd.DataFrame(rows)


class ConfusionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pred_dir = os.path.join(self.tmp.name, "predictions")
        self.out_dir = os.path.join(self.tmp.name, "results")
        os.makedirs(self.pred_dir)
        self.seeds = [0, 1, 2]
        for task, model in (("binary", "svm"), ("binary", "threshold"), ("three", "svm")):
            for seed in self.seeds:
                predictions(task, model, seed).to_csv(os.path.join(
                    self.pred_dir, "{}_{}_seed{}.csv".format(task, model, seed)), index=False)

    def test_each_matrix_sums_to_windows_times_seeds(self):
        for task, models in (("binary", ["threshold", "svm"]), ("three", ["svm"])):
            built = confusion.build(task, models, "c_" + task, self.seeds, self.pred_dir, self.out_dir)
            for counts in built.values():
                self.assertEqual(counts.sum(), 3 * 4 * len(self.seeds))
            frame = pd.read_csv(os.path.join(self.out_dir, "c_" + task + ".csv"))
            for _, group in frame.groupby("model"):
                self.assertEqual(group["count"].sum(), 12 * len(self.seeds))
            self.assertTrue(os.path.exists(os.path.join(self.out_dir, "c_" + task + ".png")))

    def test_counts_and_row_fractions(self):
        frame = pd.DataFrame({"y_true": [0, 0, 0, 1, 1], "y_pred": [0, 0, 1, 1, 0]})
        counts = confusion.matrix(frame, "binary")
        self.assertEqual(counts.tolist(), [[2, 1], [1, 1]])
        np.testing.assert_allclose(confusion.row_normalise(counts), [[2 / 3, 1 / 3], [0.5, 0.5]])

    def test_seeds_with_different_windows_are_refused(self):
        bad = predictions("binary", "svm", 1).iloc[:-1]
        bad.to_csv(os.path.join(self.pred_dir, "binary_svm_seed1.csv"), index=False)
        with self.assertRaises(ValueError):
            confusion.load("binary", "svm", self.seeds, self.pred_dir)

    def test_missing_seed_file_is_refused(self):
        os.remove(os.path.join(self.pred_dir, "binary_svm_seed2.csv"))
        with self.assertRaises(FileNotFoundError):
            confusion.load("binary", "svm", self.seeds, self.pred_dir)

    @unittest.skipUnless(os.path.exists(os.path.join(confusion.PREDICTIONS, "binary_svm_seed0.csv")),
                         "pre-declared predictions (eval/out) not present")
    def test_real_matrices_sum_to_test_windows_times_seeds(self):
        for task, models in (("binary", ["threshold", "svm", "rf", "mlp"]), ("three", ["svm"])):
            for model in models:
                frame = confusion.load(task, model)
                n_windows = len(pd.read_csv(os.path.join(
                    confusion.PREDICTIONS, "{}_{}_seed0.csv".format(task, model))))
                counts = confusion.matrix(frame, task)
                self.assertEqual(counts.sum(), n_windows * len(config.SEEDS), (task, model))


if __name__ == "__main__":
    unittest.main()
