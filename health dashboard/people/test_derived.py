"""The derived-value cache: a cached value is exactly the fresh one, and a change
of readings, sessions, rules or model files recomputes it.

Scoring runs with toy models built in a temporary folder by
health.test_final_models.build_folder (fitted there on made-up numbers, never on
anyone's data), so the real hash checks and the cache key both run. Every
reading is synthetic.
"""

import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
from django.test import TestCase, override_settings

from health import arousal, final_models
from health.test_arousal import make_person
from health.test_final_models import build_folder, fake_final, patched_final, write_card
from people import derived, repository, sessions
from people.models import DerivedValue, HeartRateDay, Session

DAY = date(2026, 9, 17)


def toy_folder():
    directory = tempfile.mkdtemp()
    build_folder(directory)
    return directory


def add(person, kind, start, minutes):
    begin = sessions.local_to_utc(DAY, start, person.timezone)
    return Session.objects.create(person=person, kind=kind, start_utc=begin,
                                  end_utc=begin + timedelta(minutes=minutes))


class CodecTests(TestCase):
    def test_values_round_trip_exactly(self):
        tz = ZoneInfo("America/Toronto")
        value = {"f": [0.1 + 0.2, 1e-300, -0.0, 2.5, 1 / 3], "i": 7, "b": True, "n": None,
                 "d": date(2026, 1, 10), "t": (1, "a", (2.0,)),
                 "dt": datetime(2026, 11, 1, 1, 30, tzinfo=tz),
                 "utc": datetime(2026, 1, 1, tzinfo=timezone.utc)}
        back = derived.decode(derived.encode(value))
        self.assertEqual(back, value)
        self.assertEqual([math.copysign(1, v) for v in back["f"]], [math.copysign(1, v) for v in value["f"]])
        self.assertIs(back["dt"].tzinfo, tz)
        self.assertEqual(back["dt"].utcoffset(), value["dt"].utcoffset())
        self.assertIsInstance(back["t"], tuple)
        self.assertTrue(math.isnan(derived.decode(derived.encode(float("nan")))))

    def test_anything_not_stored_exactly_is_refused(self):
        for bad in (np.float64(1.0), np.int64(1), {1: "x"}, {"__dt__": "x"}, object()):
            with self.assertRaises(TypeError):
                derived.encode(bad)


class CachedEqualsFreshTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.folder = toy_folder()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)
        super().tearDownClass()

    def setUp(self):
        self.settings = override_settings(FINAL_MODELS_DIR=self.folder)
        self.settings.enable()
        self.addCleanup(self.settings.disable)
        self.person = make_person("cached")
        add(self.person, "rest", time(10, 0), 20)
        add(self.person, "stress_task", time(11, 0), 20)

    def same(self, a, b):
        self.assertEqual(derived.encode(a), derived.encode(b))
        self.assertEqual(a, b)

    def test_a_scored_day_is_stored_and_read_back_identical(self):
        first = arousal.assess(self.person, DAY)
        self.assertTrue(first.available)
        self.assertEqual(DerivedValue.objects.filter(person=self.person, kind="assessment").count(), 1)
        with mock.patch.object(arousal, "_assess", side_effect=AssertionError("recomputed")):
            cached = arousal.assess(self.person, DAY)
        fresh, _ = arousal._assess(self.person, DAY, final_models.load())
        self.same(cached, fresh)
        self.same(first, fresh)

    def test_the_session_grade_is_stored_and_read_back_identical(self):
        sessions.score(self.person)
        with mock.patch.object(sessions, "_score", side_effect=AssertionError("recomputed")):
            cached = sessions.score(self.person)
        self.assertTrue(cached.available)
        self.same(cached, sessions._score(self.person, final_models.load())[0])

    def test_day_list_and_summaries_are_stored_and_read_back_identical(self):
        days, summaries = arousal.scorable_days(self.person), repository.daily_summaries(self.person)
        with mock.patch.object(arousal, "count_scorable_windows", side_effect=AssertionError), \
                mock.patch.object(repository, "summarise_local_day", side_effect=AssertionError):
            self.same(arousal.scorable_days(self.person), days)
            self.same(repository.daily_summaries(self.person), summaries)
        fresh = [repository.summarise_local_day(self.person, s["day"]) for s in summaries]
        self.same(summaries, fresh)

    def test_changed_readings_are_recomputed(self):
        before = arousal.assess(self.person, DAY)
        row = HeartRateDay.objects.get(person=self.person, utc_date=DAY)
        bpm = np.frombuffer(bytes(row.bpm_x10), dtype="<u2").copy()
        bpm[: len(bpm) // 2] += 300                            # +30 bpm over half the day
        row.bpm_x10 = bpm.astype("<u2").tobytes()
        row.save()
        after = arousal.assess(self.person, DAY)
        self.assertNotEqual(after.mean_bpm, before.mean_bpm)
        self.same(after, arousal._assess(self.person, DAY, final_models.load())[0])
        summary = [s for s in repository.daily_summaries(self.person) if s["day"] == DAY][0]
        self.same(summary, repository.summarise_local_day(self.person, DAY))

    def test_changed_sources_are_recomputed(self):
        arousal.assess(self.person, DAY)
        HeartRateDay.objects.filter(person=self.person).update(sources={"Other watch": 1})
        self.assertEqual(arousal.assess(self.person, DAY).device_names, ["Other watch"])

    def test_changed_sessions_are_recomputed(self):
        before = sessions.score(self.person)
        Session.objects.filter(person=self.person, kind="stress_task").update(kind="recovery")
        after = sessions.score(self.person)
        self.assertNotEqual(derived.encode(after), derived.encode(before))
        self.same(after, sessions._score(self.person, final_models.load())[0])

    def test_changed_model_files_are_recomputed(self):
        before = arousal.assess(self.person, DAY)
        path = os.path.join(self.folder, "threshold.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"feature": "HR_mean", "cut": 0.0}, handle)      # every window above it
        card = final_models.read_card(self.folder)
        with open(path, "rb") as handle:
            card["models"]["threshold"]["sha256"] = hashlib.sha256(handle.read()).hexdigest()
        write_card(self.folder, card)
        try:
            after = arousal.assess(self.person, DAY)
            self.assertEqual(after.shares["threshold"], 1.0)
            self.assertNotEqual(after.shares["threshold"], before.shares["threshold"])
            self.same(after, arousal._assess(self.person, DAY, final_models.load())[0])
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)
            os.makedirs(self.folder)
            build_folder(self.folder)

    def test_an_altered_model_file_is_still_refused_and_nothing_cached_is_served(self):
        arousal.assess(self.person, DAY)
        path = os.path.join(self.folder, "threshold.json")
        original = open(path, "rb").read()
        try:
            with open(path, "wb") as handle:
                handle.write(original.replace(b"70.0", b"71.0"))
            result = arousal.assess(self.person, DAY)
            self.assertFalse(result.available)
            self.assertIn("does not match its model card", result.reason)
        finally:
            with open(path, "wb") as handle:
                handle.write(original)

    def test_a_changed_rule_is_recomputed(self):
        arousal.scorable_days(self.person)
        with mock.patch.object(arousal, "COMPLETE_DAY_HOURS", 25):
            self.assertFalse(any(entry["complete"] for entry in arousal.scorable_days(self.person)))

    def test_stand_in_models_are_never_cached(self):
        with patched_final(fake_final()):
            arousal.assess(self.person, DAY)
            sessions.score(self.person)
        self.assertFalse(DerivedValue.objects.filter(kind__in=["assessment", "sessions"]).exists())

    def test_people_never_share_a_cached_value(self):
        other = make_person("other", seed=5, base=80)
        mine, theirs = arousal.assess(self.person, DAY), arousal.assess(other, DAY)
        self.assertNotEqual(mine.mean_bpm, theirs.mean_bpm)
        self.assertEqual(DerivedValue.objects.filter(person=other, kind="assessment").count(), 1)


class HashOncePerFileTests(TestCase):
    def test_a_file_is_hashed_once_and_again_when_it_changes(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = os.path.join(directory, "model.bin")
        with open(path, "wb") as handle:
            handle.write(b"one")
        real_open = open
        opened = []

        def counting_open(name, *args, **kwargs):
            opened.append(name)
            return real_open(name, *args, **kwargs)

        with mock.patch("builtins.open", counting_open):
            first = final_models._sha256(path)
            self.assertEqual(final_models._sha256(path), first)
            self.assertEqual(opened.count(path), 1)
        with open(path, "wb") as handle:
            handle.write(b"two!")
        self.assertNotEqual(final_models._sha256(path), first)
