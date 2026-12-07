"""The frozen Amendment 8 models: verified loading, refusal on any mismatch, and the
Model page that shows them with the WESAD results.

Also home to the stand-ins other tests use (fake_final, patched_final): four
"models" that call stress above a fixed HR_mean, predict only, and never fit.

The loader tests build a small model folder in a temporary directory (toy models
fitted there on made-up numbers, never on anyone's data) so the hash checks run
for real. Tests against the real frozen files and result files skip when the
sibling wearable-ml project is not present.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

from django.conf import settings
from django.test import TestCase, override_settings
from django.urls import reverse

from health import final_models, wesad_results
from people.testing import StaffTestCase

FEATURES = final_models.FEATURE_NAMES
STATS = {"min": 40.0, "max": 150.0, "mean": 75.0, "std": 10.0}
REAL_DIR = settings.FINAL_MODELS_DIR
HAVE_REAL = os.path.exists(os.path.join(REAL_DIR, final_models.CARD_FILENAME))
HAVE_RESULTS = os.path.exists(wesad_results.path_of(wesad_results.FILES["table_iii"]))


class FakePipe:
    """Stress when HR_mean is above `cut`; predicts only, never fits."""

    def __init__(self, cut):
        self.cut, self.columns_seen, self.explode = cut, None, False

    def predict(self, frame):
        if self.explode:
            raise RuntimeError("kaboom")
        self.columns_seen = list(frame.columns)
        return [int(v > self.cut) for v in frame["HR_mean"]]

    def decision_function(self, frame):
        return [float(v - self.cut) for v in frame["HR_mean"]]

    def predict_proba(self, frame):
        import numpy as np
        p = np.clip((np.asarray(frame["HR_mean"], dtype=float) - self.cut) / 40.0 + 0.5, 0, 1)
        return np.column_stack([1 - p, p])


def fake_final(stats=None):
    card = {"features": list(FEATURES),
            "training_distribution": {name: dict(stats or STATS) for name in FEATURES},
            "training_table": {"n_windows": 1012, "n_subjects": 15}}
    models = {"threshold": {"cut": 60.0}, "svm": FakePipe(66.0), "rf": FakePipe(68.0),
              "mlp": FakePipe(64.0)}
    return final_models.FinalModels(models=models, card=card)


def patched_final(final=None):
    return mock.patch.object(final_models, "load", return_value=final or fake_final())


def build_folder(directory):
    """A complete frozen-model folder with toy models, and its card."""
    import joblib
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(70, 10, size=(60, 5)), columns=FEATURES)
    y = (X["HR_mean"] > 70).astype(int)
    pipes = {"svm": SVC(), "rf": RandomForestClassifier(n_estimators=5, random_state=0),
             "mlp": MLPClassifier(hidden_layer_sizes=(4,), max_iter=50, random_state=0)}
    entries = {}
    with open(os.path.join(directory, "threshold.json"), "w", encoding="utf-8") as handle:
        json.dump({"feature": "HR_mean", "cut": 70.0}, handle)
    entries["threshold"] = {"file": "threshold.json"}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, clf in pipes.items():
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)]).fit(X, y)
            joblib.dump(pipe, os.path.join(directory, key + ".joblib"))
            entries[key] = {"file": key + ".joblib"}
    for entry in entries.values():
        with open(os.path.join(directory, entry["file"]), "rb") as handle:
            entry["sha256"] = hashlib.sha256(handle.read()).hexdigest()
    card = {"features": list(FEATURES), "models": entries,
            "versions": {"scikit-learn": sklearn.__version__},
            "training_distribution": {name: dict(STATS) for name in FEATURES},
            "training_table": {"n_windows": 60, "n_subjects": 1}}
    write_card(directory, card)
    return card


def write_card(directory, card):
    with open(os.path.join(directory, final_models.CARD_FILENAME), "w", encoding="utf-8") as handle:
        json.dump(card, handle)


class LoaderTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.source = tempfile.mkdtemp()
        cls.card = build_folder(cls.source)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.source, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in os.listdir(self.source):
            shutil.copy(os.path.join(self.source, name), self.dir)
        final_models._unpickle.cache_clear()

    def test_a_matching_folder_loads_and_scores_with_all_four_models(self):
        final = final_models.load(self.dir)
        self.assertEqual(sorted(final.models), sorted(final_models.MODEL_KEYS))
        rows = [dict(zip(FEATURES, [80.0, 5.0, 70.0, 95.0, 0.01])),
                dict(zip(FEATURES, [55.0, 3.0, 50.0, 60.0, -0.01]))]
        out = final_models.predict_all(final, rows)
        self.assertEqual(list(out), final_models.MODEL_KEYS)
        self.assertEqual(out["threshold"][0], [1, 0])
        for key in final_models.MODEL_KEYS:
            labels, scores = out[key]
            self.assertEqual(len(labels), 2)
            self.assertEqual(len(scores), 2)
            self.assertTrue(set(labels) <= {0, 1})

    def test_a_changed_byte_in_any_model_file_refuses_to_load(self):
        for key in final_models.MODEL_KEYS:
            path = os.path.join(self.dir, self.card["models"][key]["file"])
            with open(path, "rb") as handle:
                original = handle.read()
            with open(path, "wb") as handle:
                handle.write(original + b" ")
            with self.assertRaisesRegex(final_models.FinalModelsUnavailable,
                                        "does not match its model card"):
                final_models.load(self.dir)
            with open(path, "wb") as handle:
                handle.write(original)
        final_models.load(self.dir)                 # restored: loads again

    def test_a_missing_file_or_card_refuses_to_load(self):
        os.remove(os.path.join(self.dir, "rf.joblib"))
        with self.assertRaisesRegex(final_models.FinalModelsUnavailable, "missing"):
            final_models.load(self.dir)
        os.remove(os.path.join(self.dir, final_models.CARD_FILENAME))
        with self.assertRaisesRegex(final_models.FinalModelsUnavailable, "card was not found"):
            final_models.load(self.dir)

    def test_other_features_in_the_card_refuse_to_load(self):
        card = json.loads(json.dumps(self.card))
        card["features"] = ["HR_mean", "HR_std", "HR_min", "HR_max", "HR_slope_perbeat"]
        write_card(self.dir, card)
        with self.assertRaisesRegex(final_models.FinalModelsUnavailable, "lists features"):
            final_models.load(self.dir)

    def test_another_scikit_learn_version_refuses_to_load(self):
        card = json.loads(json.dumps(self.card))
        card["versions"]["scikit-learn"] = "0.0.1"
        write_card(self.dir, card)
        with self.assertRaisesRegex(final_models.FinalModelsUnavailable, "Refusing to load"):
            final_models.load(self.dir)

    def test_the_path_comes_from_settings(self):
        with override_settings(FINAL_MODELS_DIR=self.dir):
            self.assertEqual(final_models.final_dir(), self.dir)
            final_models.load()

    def test_hash_mismatch_shows_an_error_on_every_page_and_scores_nothing(self):
        from datetime import date, time, timedelta

        from health.test_arousal import make_person
        from people.test_sessions import add
        from people.testing import make_user

        person = make_person("alpha", days=(date(2026, 9, 17), date(2026, 9, 18)))
        add(person, "rest", time(10, 0), 20)
        add(person, "stress_task", time(10, 20), 20)
        with open(os.path.join(self.dir, "svm.joblib"), "ab") as handle:
            handle.write(b"tampered")
        self.client.force_login(make_user("staff-x@example.org", staff=True)[0])
        with override_settings(FINAL_MODELS_DIR=self.dir):
            day = self.client.get(reverse("people:arousal", args=["alpha"]),
                                  {"date": "2026-09-17"}).content.decode()
            sess = self.client.get(reverse("people:sessions", args=["alpha"])).content.decode()
            model = self.client.get(reverse("people:model", args=["alpha"])).content.decode()
        for html in (day, sess, model):
            self.assertIn("does not match its model card", html)
        self.assertIn("No assessment available", day)
        self.assertNotIn("Share predicted stress", sess)
        self.assertNotIn('class="score-summary"', sess)
        self.assertNotIn('class="confusion"', sess)
        self.assertIn("cannot be used", model)


class NeverWritesTests(TestCase):
    def test_the_loader_never_opens_a_file_for_writing_or_saves_a_model(self):
        path = os.path.join(os.path.dirname(final_models.__file__), "final_models.py")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        self.assertIsNone(re.search(r"open\([^)]*['\"][wax]b?\+?['\"]", source))
        self.assertIsNone(re.search(r"\.fit\(|joblib\.dump|pickle\.dump", source))


@unittest.skipUnless(HAVE_REAL, "the frozen wearable-ml model files are not present")
class RealFrozenModelTests(TestCase):
    def test_the_real_files_verify_and_match_amendment_8(self):
        final = final_models.load()
        self.assertEqual(final.card["features"], FEATURES)
        self.assertIn("per second", final.card["slope"])
        self.assertEqual(final.card["models"]["mlp"]["max_iter"], 2000)
        for key in ("svm", "rf", "mlp"):
            self.assertEqual(list(final.models[key].feature_names_in_), FEATURES, key)

    def test_the_real_models_score_without_fitting(self):
        from people.fitguard import fit_guard

        final = final_models.load()
        rows = [dict(zip(FEATURES, [70.0 + i, 5.0, 60.0, 85.0, 0.0])) for i in range(5)]
        with fit_guard():
            first = final_models.predict_all(final, rows)
            second = final_models.predict_all(final, rows)
        # Labels are identical. The forest predicts with several threads, so its
        # probabilities can differ in the last bit between calls; never more.
        for key in final_models.MODEL_KEYS:
            self.assertEqual(first[key][0], second[key][0], key)
            for a, b in zip(first[key][1], second[key][1]):
                self.assertAlmostEqual(a, b, delta=1e-12, msg=key)


@unittest.skipUnless(HAVE_RESULTS, "the wearable-ml result files are not present")
class WesadResultTests(TestCase):
    def test_every_section_is_read_from_its_file(self):
        import csv
        results = wesad_results.load_all()
        self.assertEqual(results["errors"], {})
        with open(wesad_results.path_of(wesad_results.FILES["table_iii"]), encoding="utf-8") as handle:
            svm = next(r for r in csv.DictReader(handle) if r["task"] == "binary"
                       and r["model"] == "svm" and r["metric"] == "macro_f1")
        macro = dict(results["table_iii"][0][1])
        self.assertEqual(macro["SVM"]["mean"], float(svm["mean"]))
        self.assertEqual(len(results["table_iv"][0][1]), 9)
        self.assertEqual(len(results["confusion"]), 4)
        self.assertEqual(len(results["table_v"]), 12)

    def test_a_missing_result_folder_gives_messages_not_errors(self):
        with tempfile.TemporaryDirectory() as empty, override_settings(WEARABLE_ML_DIR=empty):
            results = wesad_results.load_all()
        self.assertEqual(set(results["errors"]), {"table_iii", "table_iv", "confusion", "table_v"})
        self.assertIn("Result file not found", results["errors"]["table_iii"])


class ModelPageTests(StaffTestCase):
    def get(self, **kwargs):
        return self.client.get(reverse("people:model", args=["anas"]), kwargs)

    @unittest.skipUnless(HAVE_REAL and HAVE_RESULTS, "wearable-ml files are not present")
    def test_it_shows_the_card_the_chosen_results_and_the_claims(self):
        html = " ".join(self.get().content.decode().split())
        for text in ("Table III", "Table IV", "Confusion matrices", "Table V",
                     "MLP-SVM interaction", "Amendment 8", "per second",
                     "Heart rate only", "Fifteen people", "converged one",
                     "EXPLORATORY (Amendment 7), max_iter=2000", 'class="person-badge"'):
            self.assertIn(text, html, text)
        self.assertNotIn("cannot be used", html)
        # Not the exploratory MLP comparison tables (they belong in the paper).
        self.assertNotIn("max_iter=300 vs 2000", html)

    def test_it_survives_a_missing_card_and_missing_results(self):
        with tempfile.TemporaryDirectory() as empty, \
                override_settings(FINAL_MODELS_DIR=empty, WEARABLE_ML_DIR=empty):
            response = self.get()
        self.assertEqual(response.status_code, 200)
        html = " ".join(response.content.decode().split())
        self.assertIn("cannot describe the models honestly", html)
        self.assertIn("Result file not found", html)

    def test_the_old_how_this_works_address_shows_the_model_page(self):
        response = self.client.get(reverse("people:arousal_methodology", args=["anas"]))
        self.assertTemplateUsed(response, "people/model.html")

    def test_only_whitelisted_figures_are_served(self):
        response = self.client.get(reverse("people:model_figure", args=["anas", "secrets"]))
        self.assertEqual(response.status_code, 404)
        if os.path.exists(wesad_results.path_of(wesad_results.FIGURES["heatmap"])):
            response = self.client.get(reverse("people:model_figure", args=["anas", "heatmap"]))
            self.assertEqual(response["Content-Type"], "image/png")
            b"".join(response.streaming_content)
