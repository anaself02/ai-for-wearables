"""Tests for the day assessment: the four frozen WESAD models applied to one day.

Four properties matter here, and each is worth stating plainly because each
protects something that would otherwise fail quietly:

  1. A prediction is never shown without its caveat. The model is trained on
     laboratory stress and is measurably out of distribution on a consumer
     device's data, so a bare state label would overclaim. This is enforced
     twice: the `Assessment.predicted` constructor refuses to build without the
     out-of-distribution evidence, and the template renders the caveat in the
     same branch as the headline (people/test_arousal_page.py).

  2. Everything degrades to an explanation, never to a crash. A missing model
     file, an uninstalled ML stack, a scikit-learn that did not write the
     pickle, or a day with too little heart-rate data must all produce a result
     that says so.

  3. The feature computation matches the training project. `basic_features`
     here is a reimplementation of per_second_features in
     wearable-ml/eval/resolution.py (the R2 table the frozen models were fitted
     on); a golden-value test pins the two together so a drift fails here
     rather than silently changing predictions.

  4. Nothing learns from the data being scored. The models were fitted on WESAD
     only; the end-to-end test below runs the real model under a guard that
     makes every fit and save raise.

Except for the one end-to-end test, nothing here loads the real models (stand-ins
come from health.test_final_models). Every reading is synthetic.
"""

import hashlib
import os
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest import mock

from django.conf import settings
from django.test import TestCase, override_settings

from health import arousal, final_models
from health.test_final_models import fake_final, patched_final
from people import ingest, repository
from people.fitguard import fit_guard
from people.models import Person
from people.sources import SourceFile
from people.testing import hr_csv_bytes, utc_day_file

DAY = date(2026, 9, 18)

# The five features the frozen models consume, in fitted order.
FEATURE_NAMES = ["HR_mean", "HR_std", "HR_min", "HR_max", "HR_slope"]

# A stand-in for the training_distribution of the model card.
DISTRIBUTION = {
    "features": {
        "HR_mean": {"mean": 76.7, "std": 11.6, "min": 52.4, "max": 131.4},
        "HR_std": {"mean": 11.2, "std": 5.3, "min": 1.5, "max": 31.9},
        "HR_min": {"mean": 55.8, "std": 9.0, "min": 40.0, "max": 112.9},
        "HR_max": {"mean": 106.2, "std": 19.5, "min": 57.3, "max": 147.7},
        "HR_slope": {"mean": 0.0, "std": 0.25, "min": -2.0, "max": 2.6},
    },
}


def make_person(slug="subject", days=(date(2026, 9, 17), date(2026, 9, 18)),
                spacing=3, seed=1, base=62, spread=10, tz="America/Toronto"):
    """A synthetic person with full UTC days of readings at the given spacing."""
    person = Person.objects.create(slug=slug, display_name=slug.title(),
                                   device_label="Fitbit Air",
                                   adapter_key="fitbit-takeout", timezone=tz)
    files = [SourceFile(*utc_day_file(d, spacing=spacing, seed=seed, base=base,
                                      spread=spread)) for d in days]
    ingest.commit_plan(ingest.build_plan(person, files))
    return person


def make_short_person(minutes, spacing=3, slug="short"):
    person = Person.objects.create(slug=slug, display_name="Short",
                                   device_label="Fitbit Air",
                                   adapter_key="fitbit-takeout")
    start = datetime(2026, 9, 18, 14, 0, tzinfo=timezone.utc)
    data = hr_csv_bytes(start, start + timedelta(minutes=minutes), spacing=spacing)
    ingest.commit_plan(ingest.build_plan(
        person, [SourceFile("heart_rate_2026-09-18.csv", data)]))
    return person


class BasicFeaturesTests(TestCase):
    """Property 3: the feature code has not drifted from the training code."""

    def test_matches_training_implementation_on_known_values(self):
        # Golden values, produced by the training implementation itself:
        #
        #   wearable-ml/.venv/Scripts/python.exe -c "from eval import resolution as r; \
        #     print(r.per_second_features([0.,2.,3.,6.,8.,9.,12.,15.],
        #                                 [60.,62.,61.,65.,64.,63.,70.,68.]))"
        #
        # Regenerate them that way if the training code legitimately changes.
        # std is the population standard deviation (ddof=0), and the slope is
        # in bpm PER SECOND against the timestamps - the per-reading slope this
        # replaced (Amendment 8) would give 1.202 here.
        times = [0.0, 2.0, 3.0, 6.0, 8.0, 9.0, 12.0, 15.0]
        values = [60.0, 62.0, 61.0, 65.0, 64.0, 63.0, 70.0, 68.0]
        result = arousal.basic_features(values, times)

        self.assertAlmostEqual(result["mean"], 64.125, places=10)
        self.assertAlmostEqual(result["std"], 3.2185982973959333, places=10)
        self.assertAlmostEqual(result["min"], 60.0, places=10)
        self.assertAlmostEqual(result["max"], 70.0, places=10)
        self.assertAlmostEqual(result["slope"], 0.5902636916835673, places=10)

    def test_the_slope_is_per_second_not_per_reading(self):
        # +1 bpm per reading, readings 3 s apart: 1/3 bpm per second.
        result = arousal.basic_features([60.0, 61.0, 62.0, 63.0], [0.0, 3.0, 6.0, 9.0])
        self.assertAlmostEqual(result["slope"], 1.0 / 3.0, places=12)

    def test_window_features_fit_the_slope_against_reading_times(self):
        import numpy as np
        epochs = np.array([1000, 1003, 1006, 1009, 1012, 1015, 1018, 1021, 1024, 1027], dtype="int64")
        bpm = 60.0 + (epochs - 1000) / 3.0
        rows, kept, sizes = arousal.window_features(epochs, bpm, [1000])
        self.assertEqual((kept, sizes), ([1000], [10]))
        self.assertAlmostEqual(rows[0]["HR_slope"], 1.0 / 3.0, places=12)

    def test_slope_is_zero_for_a_single_reading(self):
        self.assertEqual(arousal.basic_features([70.0], [0.0])["slope"], 0.0)

    def test_empty_or_mismatched_input_is_rejected(self):
        with self.assertRaises(ValueError):
            arousal.basic_features([], [])
        with self.assertRaises(ValueError):
            arousal.basic_features([60.0, 61.0], [0.0])


class AssessmentConstructionTests(TestCase):
    """Property 1, enforced in the data model rather than by convention."""

    SHARES = {"threshold": 0.4, "svm": 0.3, "rf": 0.2, "mlp": 0.1}

    def predicted(self, share_outside):
        return arousal.Assessment.predicted(
            day=DAY, shares=self.SHARES, waking_shares=self.SHARES,
            n_windows=10, n_waking_windows=10, mean_bpm=62.0,
            ood_rows=[{"feature": "HR_std", "share_outside": share_outside,
                       "median_shift": -1.85}])

    def test_a_prediction_cannot_be_built_without_its_caveat_evidence(self):
        with self.assertRaises(ValueError):
            arousal.Assessment.predicted(
                day=DAY, shares=self.SHARES, waking_shares=self.SHARES,
                n_windows=10, n_waking_windows=10, mean_bpm=62.0, ood_rows=[])

    def test_a_prediction_always_carries_a_caveat_and_low_confidence(self):
        assessment = self.predicted(0.52)
        self.assertTrue(assessment.caveat)
        self.assertIn("not a clinical or validated measure", assessment.caveat)
        self.assertEqual(assessment.confidence, "low confidence")
        self.assertEqual(assessment.headline, arousal.HEADLINE)
        self.assertEqual(assessment.shares, self.SHARES)

    def test_unavailable_carries_a_reason_and_no_headline(self):
        assessment = arousal.Assessment.unavailable(DAY, "no model")
        self.assertFalse(assessment.available)
        self.assertEqual(assessment.reason, "no model")
        self.assertEqual(assessment.headline, "")
        self.assertEqual(assessment.caveat, "")


class OutOfDistributionRuleTests(TestCase):
    """Amendment 8: 25% or more of the windows outside -> flagged, not interpretable."""

    def test_at_the_flag_share_the_day_is_flagged_not_interpretable(self):
        flagged = AssessmentConstructionTests.predicted(AssessmentConstructionTests(), 0.25)
        self.assertTrue(flagged.out_of_distribution)
        notes = " ".join(flagged.notes)
        self.assertIn("OUT OF DISTRIBUTION", notes)
        self.assertIn("NOT interpretable", notes)

    def test_just_below_the_flag_share_there_is_no_flag(self):
        below = AssessmentConstructionTests.predicted(AssessmentConstructionTests(), 0.249)
        self.assertFalse(below.out_of_distribution)
        self.assertEqual(below.notes, [])
        self.assertEqual(arousal.notes_for(0.1), [])

    def test_the_thresholds_are_the_predeclared_ones(self):
        self.assertEqual(arousal.OOD_FLAG_SHARE, 0.25)
        self.assertEqual(arousal.MIN_WINDOWS_TO_SCORE, 60)


class AssessTests(TestCase):
    """Property 2: every failure becomes an explanation, not an exception."""

    @classmethod
    def setUpTestData(cls):
        cls.person = make_person()

    def assess(self, person=None, day=DAY, final=None):
        with patched_final(final):
            return arousal.assess(person or self.person, day)

    def test_all_four_models_score_a_full_local_day(self):
        assessment = self.assess(day=date(2026, 9, 17))

        self.assertTrue(assessment.available)
        self.assertEqual(assessment.headline, arousal.HEADLINE)
        self.assertEqual(list(assessment.shares), final_models.MODEL_KEYS)
        self.assertEqual(list(assessment.waking_shares), final_models.MODEL_KEYS)
        for share in assessment.shares.values():
            self.assertTrue(0.0 <= share <= 1.0)
        self.assertEqual(assessment.n_windows, 2879)       # 24 h, 60 s / 30 s step
        self.assertEqual(assessment.n_waking_windows, 1800)  # 08:00-23:00 local
        self.assertEqual(len(assessment.ood_rows), len(FEATURE_NAMES))
        self.assertTrue(assessment.caveat)

    def test_the_shares_are_each_models_own(self):
        # The stand-ins call stress above different HR_mean cuts, so a model
        # with a lower cut must call at least as many windows stress.
        shares = self.assess(day=date(2026, 9, 17)).shares
        self.assertGreaterEqual(shares["threshold"], shares["mlp"])
        self.assertGreaterEqual(shares["mlp"], shares["svm"])
        self.assertGreaterEqual(shares["svm"], shares["rf"])

    def test_the_result_carries_device_spacing_and_timezone(self):
        assessment = self.assess(day=date(2026, 9, 17))
        self.assertEqual(assessment.device_names, ["Fitbit Air"])
        self.assertEqual(assessment.spacing["median"], 3.0)
        self.assertEqual(assessment.n_readings, 28800)
        self.assertEqual(assessment.timezone, "America/Toronto")
        self.assertEqual(assessment.median_values_per_window, 20.0)
        self.assertAlmostEqual(assessment.wesad_values_per_window, 20.0)

    def test_features_are_passed_in_the_fitted_column_order(self):
        # Feeding the right five numbers in the wrong order raises nothing -
        # it just returns a different answer - so the order is asserted.
        final = fake_final()
        self.assess(day=date(2026, 9, 17), final=final)
        for key in ("svm", "rf", "mlp"):
            self.assertEqual(final.models[key].columns_seen, FEATURE_NAMES, key)

    def test_a_person_is_required(self):
        for bad in ("subject", None, 1):
            with self.assertRaises(TypeError):
                arousal.assess(bad, DAY)

    def test_missing_model_files_degrade_with_a_readable_reason(self):
        with override_settings(FINAL_MODELS_DIR="/nonexistent/models/final"):
            assessment = arousal.assess(self.person, date(2026, 9, 17))
        self.assertFalse(assessment.available)
        self.assertIn("frozen model card was not found", assessment.reason)

    def test_an_altered_model_file_refuses_to_score(self):
        with mock.patch.object(final_models, "load", side_effect=final_models.FinalModelsUnavailable(
                "Frozen model file svm.joblib does not match its model card")):
            assessment = arousal.assess(self.person, date(2026, 9, 17))
        self.assertFalse(assessment.available)
        self.assertIn("does not match its model card", assessment.reason)
        self.assertEqual(assessment.shares, {})

    def test_a_day_with_no_readings_degrades_with_a_readable_reason(self):
        assessment = self.assess(day=date(2026, 1, 1))
        self.assertFalse(assessment.available)
        self.assertIn("No heart-rate readings", assessment.reason)

    def test_too_few_windows_degrades_and_says_how_many_are_needed(self):
        short = make_short_person(minutes=10)           # ~19 windows
        assessment = self.assess(short, date(2026, 9, 18))
        self.assertFalse(assessment.available)
        self.assertIn("Too few scorable windows", assessment.reason)
        self.assertIn("at least 60", assessment.reason)

    def test_readings_too_sparse_for_any_window_degrades(self):
        sparse = make_short_person(minutes=30, spacing=10, slug="sparse")
        assessment = self.assess(sparse, date(2026, 9, 18))   # 6 readings / minute
        self.assertFalse(assessment.available)
        self.assertIn("Not enough heart-rate data", assessment.reason)

    def test_an_unforeseen_error_degrades_instead_of_raising(self):
        final = fake_final()
        final.models["svm"].explode = True
        assessment = self.assess(day=date(2026, 9, 17), final=final)
        self.assertFalse(assessment.available)
        self.assertIn("kaboom", assessment.reason)

    def test_a_daylight_saving_day_is_scored_over_its_real_25_hours(self):
        person = make_person("dst", days=(date(2026, 11, 1), date(2026, 11, 2)))
        assessment = self.assess(person, date(2026, 11, 1))
        self.assertTrue(assessment.available)
        self.assertEqual(assessment.n_windows, 2999)       # 25 h, not 24


class ScorableDaysTests(TestCase):
    def test_days_are_listed_newest_first_with_window_counts(self):
        person = make_person()
        days = arousal.scorable_days(person)
        self.assertEqual([d["day"] for d in days],
                         [date(2026, 9, 18), date(2026, 9, 17), date(2026, 9, 16)])
        by_day = {d["day"]: d for d in days}
        self.assertEqual(by_day[date(2026, 9, 17)]["windows"], 2879)
        self.assertEqual(by_day[date(2026, 9, 17)]["readings"], 28800)
        self.assertTrue(all(d["scorable"] for d in days))

    def test_the_default_is_the_most_recent_scorable_day(self):
        person = make_person()
        self.assertEqual(arousal.default_day(arousal.scorable_days(person)),
                         date(2026, 9, 18))

    def test_a_day_with_too_few_windows_is_not_scorable_or_default(self):
        short = make_short_person(minutes=10)
        days = arousal.scorable_days(short)
        self.assertEqual(len(days), 1)
        self.assertFalse(days[0]["scorable"])
        self.assertIsNone(arousal.default_day(days))

    def test_a_person_is_required(self):
        with self.assertRaises(TypeError):
            arousal.scorable_days("subject")


class OutOfDistributionTests(TestCase):
    def test_flags_values_outside_the_training_range(self):
        # HR_std of 0.2 is below the training minimum of 1.5 in every window.
        rows = [{"HR_mean": 62.0, "HR_std": 0.2, "HR_min": 60.0,
                 "HR_max": 64.0, "HR_slope": 0.0} for _ in range(10)]

        report = arousal.out_of_distribution(rows, FEATURE_NAMES, DISTRIBUTION)
        by_feature = {row["feature"]: row for row in report}

        self.assertEqual(by_feature["HR_std"]["share_outside"], 1.0)
        self.assertEqual(by_feature["HR_mean"]["share_outside"], 0.0)
        self.assertLess(by_feature["HR_std"]["median_shift"], -2.0)


MODELS_DIR = settings.FINAL_MODELS_DIR


def fingerprint(directory):
    result = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            with open(path, "rb") as handle:
                result[name] = (os.path.getsize(path), os.path.getmtime(path),
                                hashlib.sha256(handle.read()).hexdigest())
    return result


@unittest.skipUnless(os.path.exists(os.path.join(MODELS_DIR, "model_card.json")),
                     "the frozen wearable-ml model files are not present")
class RealModelEndToEndTests(TestCase):
    """Property 4: the real frozen models score a day and learn nothing."""

    def test_the_real_models_score_a_day_under_the_no_fit_guard_and_are_untouched(self):
        person = make_person("real")
        before = fingerprint(MODELS_DIR)
        with fit_guard():
            assessment = arousal.assess(person, date(2026, 9, 17))
        self.assertTrue(assessment.available, assessment.reason)
        self.assertEqual(assessment.n_windows, 2879)
        self.assertEqual(list(assessment.shares), final_models.MODEL_KEYS)
        self.assertTrue(assessment.caveat)
        self.assertEqual(fingerprint(MODELS_DIR), before,
                         "scoring must not modify any file in the model folder")

