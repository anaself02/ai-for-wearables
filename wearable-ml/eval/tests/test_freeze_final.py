"""Tests for eval/freeze_final.py: the frozen files load, match the card, use the five
features and predict deterministically. The real-file tests skip when the git-ignored
R2 table or models/final/ is absent."""

import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

from eval import config, freeze_final as ff, resolution

HAVE_FILES = os.path.exists(resolution.R2_CSV) and os.path.exists(os.path.join(ff.FINAL_DIR, ff.CARD))


def card():
    with open(os.path.join(ff.FINAL_DIR, ff.CARD), encoding="utf-8") as handle:
        return json.load(handle)


def load(name):
    path = os.path.join(ff.FINAL_DIR, ff.FILES[name])
    if name == "threshold":
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    import joblib
    return joblib.load(path)


class MostChosenTests(unittest.TestCase):
    def write(self, folder, choices):
        rows = [{"seed": i // 15, "subject": "S{}".format(i % 15), "condition": "R2", "chosen": c}
                for i, c in enumerate(choices)]
        with open(os.path.join(folder, "binary_trainR2_svm_seed0.json"), "w") as handle:
            json.dump({"folds": rows}, handle)

    def test_ties_go_to_the_first_grid_point(self):
        first = {"clf__C": 0.1, "clf__gamma": "scale"}
        later = {"clf__C": 100, "clf__gamma": 0.1}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ff, "RESOLUTION_PARTIALS", tmp):
            self.write(tmp, [later] * 30 + [first] * 30 + [{"clf__C": 1, "clf__gamma": 0.01}] * 15)
            setting, n, fits, runner = ff.most_chosen("svm")
        self.assertEqual((setting, n, fits), (first, 30, 75))
        self.assertEqual(runner["setting"], later)

    def test_it_refuses_when_fits_are_missing(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ff, "RESOLUTION_PARTIALS", tmp):
            self.write(tmp, [{"clf__C": 1, "clf__gamma": 0.01}] * 74)
            with self.assertRaises(ff.FreezeError):
                ff.most_chosen("svm")


@unittest.skipUnless(HAVE_FILES, "windows_R2.csv or models/final/ absent")
class FrozenFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = card()
        cls.table = pd.read_csv(resolution.R2_CSV)
        cls.X = cls.table[config.HR_FEATURES]

    def test_every_file_loads_and_matches_its_hash(self):
        for name in ff.NAMES:
            entry = self.card["models"][name]
            with open(os.path.join(ff.FINAL_DIR, entry["file"]), "rb") as handle:
                self.assertEqual(hashlib.sha256(handle.read()).hexdigest(), entry["sha256"], name)
            self.assertIsNotNone(load(name))

    def test_the_models_use_the_five_heart_rate_features_in_order(self):
        self.assertEqual(self.card["features"], config.HR_FEATURES)
        for name in ("svm", "rf", "mlp"):
            self.assertEqual(list(load(name).feature_names_in_), config.HR_FEATURES, name)
        self.assertEqual(load("threshold")["feature"], "HR_mean")
        self.assertIn("per second", self.card["slope"])

    def test_predictions_on_the_training_table_are_deterministic(self):
        for name in ff.NAMES:
            first = ff.predict(name, load(name), self.X)
            second = ff.predict(name, load(name), self.X)
            self.assertEqual(ff.prediction_hash(*first), ff.prediction_hash(*second), name)
            self.assertEqual(ff.prediction_hash(*first),
                             self.card["models"][name]["training_predictions_sha256"], name)

    def test_the_card_records_amendment_8(self):
        self.assertEqual(self.card["training_table"]["sha256"], ff.sha256(resolution.R2_CSV))
        self.assertEqual(self.card["training_table"]["windows_per_class"], {"non_stress": 710, "stress": 302})
        for name, setting in ff.AMENDMENT_8.items():
            self.assertEqual(self.card["models"][name]["hyperparameters"], setting)
            self.assertEqual(self.card["models"][name]["outer_fits"], 75)
        mlp = self.card["models"]["mlp"]
        self.assertEqual((mlp["max_iter"], mlp["converged"]), (2000, True))

    def test_the_evidence_is_read_from_the_result_files(self):
        summary = pd.read_csv(ff.R2_SUMMARY)
        for name in ff.NAMES:
            row = summary[(summary.condition == "R2") & (summary.model == name)
                          & (summary.metric == "macro_f1")].iloc[0]
            got = self.card["wesad_evidence"][name]["pre_declared_R2_amendment5"]["macro_f1"]
            self.assertEqual((got["mean"], got["ci_low"], got["ci_high"]),
                             (row["mean"], row.ci_low, row.ci_high))

    def test_a_refit_reproduces_the_saved_card(self):
        table, table_hash = ff.load_r2()
        fresh, _ = ff.build(table, table_hash)
        self.assertEqual(json.loads(json.dumps(ff.comparable(fresh))), ff.comparable(self.card))


if __name__ == "__main__":
    unittest.main()
