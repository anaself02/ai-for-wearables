"""Tests for the exploratory MLP check (eval/explore_mlp.py, PRE_DECLARED.md Amendment 7a)."""

import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from sklearn.model_selection import ParameterGrid

from eval import config, explore_mlp, folds, nested
from eval.tests.test_eval import synthetic_table

#: pre-declared outputs that the exploratory module must never write
PROTECTED = [os.path.join(config.EVAL_DIR, p) for p in
             ("results", "out", "manifest.json", "resolution_manifest.json", "folds.json",
              "EXPERIMENTS.md")]


def fingerprint(paths=PROTECTED):
    """sha256 over every file under the given paths (path + content)."""
    digest = hashlib.sha256()
    for root in paths:
        files = [root] if os.path.isfile(root) else sorted(
            os.path.join(d, f) for d, _, names in os.walk(root) for f in names)
        for path in files:
            digest.update(os.path.relpath(path, config.EVAL_DIR).encode())
            with open(path, "rb") as handle:
                digest.update(handle.read())
    return digest.hexdigest()


def one_outer_fold():
    first = folds.outer_folds
    return mock.patch.object(folds, "outer_folds", lambda subjects: list(first(subjects))[:1])


class SettingsTests(unittest.TestCase):
    def test_output_folder_is_separate_from_the_pre_declared_results(self):
        out = os.path.normpath(explore_mlp.OUT)
        self.assertEqual(out, os.path.normpath(os.path.join(
            config.EVAL_DIR, "explore", "mlp_maxiter2000")))
        for protected in PROTECTED:
            self.assertFalse(out.startswith(os.path.normpath(protected)), protected)

    def test_max_iter_is_2000_and_the_grid_is_otherwise_unchanged(self):
        self.assertEqual(explore_mlp.MAX_ITER, 2000)
        self.assertEqual(explore_mlp.GRID["clf__max_iter"], [2000])
        self.assertEqual(config.MLP_MAX_ITER, 300)          # the pre-declared value is untouched
        old = list(ParameterGrid(config.GRIDS["mlp"]))
        new = [{k: v for k, v in p.items() if k != "clf__max_iter"}
               for p in ParameterGrid(explore_mlp.GRID)]
        self.assertEqual(new, old)                          # same points, same order (ties)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = fingerprint()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.table = synthetic_table(n_subjects=8, per_condition=4)
        with one_outer_fold():
            cls.saved = explore_mlp.run_stage("nested", [0], out_dir=cls.tmp.name, n_jobs=1,
                                              tables={"table": cls.table}, say=lambda m: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_fit_records_iterations_and_convergence_with_max_iter_2000(self):
        fits = self.saved[0]["fits"]
        self.assertEqual(len(fits), 1)
        f = fits[0]
        self.assertEqual(f["refit_max_iter"], 2000)
        self.assertEqual(len(f["inner_n_iter"]), 4)                     # grid points
        self.assertTrue(all(len(row) == config.INNER_FOLDS for row in f["inner_n_iter"]))
        self.assertEqual(f["inner_fits"], 4 * config.INNER_FOLDS)
        self.assertTrue(all(1 <= n <= 2000 for row in f["inner_n_iter"] for n in row))
        self.assertEqual(f["refit_converged"], f["refit_n_iter"] < 2000)
        self.assertTrue(all(p["clf__max_iter"] == 2000 for p in f["inner_params"]))

    def test_outputs_go_to_the_given_folder_only(self):
        self.assertTrue(os.path.exists(os.path.join(
            self.tmp.name, "partial", "nested_binary_mlp_seed0.json")))
        self.assertTrue(os.listdir(os.path.join(self.tmp.name, "predictions")))

    def test_resume_reuses_the_partial_without_fitting(self):
        with mock.patch.object(nested, "run", side_effect=AssertionError("refitted")):
            again = explore_mlp.run_stage("nested", [0], out_dir=self.tmp.name, n_jobs=1,
                                          tables={"table": self.table}, say=lambda m: None)
        self.assertEqual(json.dumps(again[0]["folds"]), json.dumps(self.saved[0]["folds"]))

    def test_a_partial_from_other_code_is_refused_not_overwritten(self):
        path = os.path.join(self.tmp.name, "partial", "nested_binary_mlp_seed0.json")
        with open(path, "rb") as handle:
            content = handle.read()
        with mock.patch.object(explore_mlp, "code_hash", return_value="other"):
            with self.assertRaises(SystemExit):
                explore_mlp.run_stage("nested", [0], out_dir=self.tmp.name, n_jobs=1,
                                      tables={"table": self.table}, say=lambda m: None)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), content)

    def test_pre_declared_results_are_untouched(self):
        self.assertEqual(fingerprint(), self.before)


if __name__ == "__main__":
    unittest.main()
