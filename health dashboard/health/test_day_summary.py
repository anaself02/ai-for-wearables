"""The Days tiles and timeline: right percentage and minutes, "Use with caution"
exactly when the day is partial or out of range, plain words only.

Assessments are built directly from made-up window labels; nothing is scored."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase

from health import arousal, day_summary

TZ = "America/Toronto"
MIDNIGHT = int(datetime(2026, 9, 17, tzinfo=ZoneInfo(TZ)).timestamp())
N = 1200                                       # windows, every 30 s: 10 hours of the day


def at(hh, mm):
    return MIDNIGHT + hh * 3600 + mm * 60


def make(flagged, trained=None, partial=False, hours=22.0, share_outside=0.05, shift=-1.0):
    """An assessment whose threshold flags the windows at `flagged` (indices)."""
    starts = [at(8, 0) + 30 * i for i in range(N)]
    threshold = [1 if i in flagged else 0 for i in range(N)]
    trained = trained or {}
    flags = {"threshold": threshold}
    for key in day_summary.TRAINED:
        chosen = trained.get(key, set())
        flags[key] = [1 if i in chosen else 0 for i in range(N)]
    shares = {key: sum(labels) / N for key, labels in flags.items()}
    return arousal.Assessment.predicted(
        day=date(2026, 9, 17), shares=shares, waking_shares=shares, n_windows=N,
        n_waking_windows=N, mean_bpm=70.0,
        ood_rows=[{"feature": "HR_std", "share_outside": share_outside, "median_shift": shift},
                  {"feature": "HR_mean", "share_outside": 0.0, "median_shift": 0.1}],
        coverage={"partial": partial, "hours": hours},
        window_starts=starts, flags=flags, threshold=78.0)


# 48 consecutive windows from 10:40 (index 320), plus 2 scattered ones: 50 flagged.
STRETCH = set(range(320, 368)) | {10, 900}


def tile(assessment, label):
    return next(t for t in day_summary.tiles(assessment, TZ) if t["label"] == label)


class RuleTileTests(SimpleTestCase):
    def test_the_share_minutes_and_longest_stretch(self):
        # 50 of 1200 windows = 4.2% -> 4%; 50 windows x 30 s = 25 minutes;
        # the run 10:40 .. last start 11:03:30 + 60 s = 11:04:30 holds 48 of the 50.
        t = tile(make(STRETCH), "Simple rule")
        self.assertEqual((t["value"], t["note"]), ("4%", "25 min · longest 10:40–11:04"))
        self.assertTrue(t["number"])

    def test_nothing_flagged_and_one_window(self):
        self.assertEqual(tile(make(set()), "Simple rule")["value"], "0%")
        self.assertEqual(tile(make(set()), "Simple rule")["note"], "0 min")
        one = tile(make({5}), "Simple rule")
        self.assertEqual((one["value"], one["note"]), ("<1%", "1 min"))   # no "longest" for one window

    def test_the_tiles_are_in_order(self):
        self.assertEqual([t["label"] for t in day_summary.tiles(make(STRETCH), TZ)],
                         ["Simple rule", "Trained models", "Recorded", "Reliability"])


class TrainedTileTests(SimpleTestCase):
    def value(self, trained):
        t = tile(make(STRETCH, trained=trained), "Trained models")
        return t["value"], t["note"]

    def test_nothing_flagged(self):
        self.assertEqual(self.value({}), ("0%", "0 min"))

    def test_all_round_to_zero(self):
        self.assertEqual(self.value({"svm": {1}, "rf": {2}, "mlp": {3}}), ("<1%", "1 min"))

    def test_all_agree(self):
        self.assertEqual(self.value({k: set(range(120)) for k in day_summary.TRAINED}), ("10%", "60 min"))

    def test_a_range(self):
        self.assertEqual(self.value({"svm": set(range(60)), "rf": set(range(36)), "mlp": set(range(24))}),
                         ("2–5%", "12–30 min"))

    def test_a_range_from_a_model_that_flagged_nothing_or_almost_nothing(self):
        self.assertEqual(self.value({"rf": set(range(36)), "mlp": set(range(24))}), ("0–3%", "0–18 min"))
        self.assertEqual(self.value({"svm": {1}, "rf": set(range(36)), "mlp": set(range(24))}),
                         ("<1–3%", "1–18 min"))

    def test_the_table_uses_plain_names_and_whole_percents(self):
        rows = day_summary.model_rows(make(STRETCH, trained={"svm": {1}}))
        self.assertEqual(rows, [("Simple rule (heart rate above 78 bpm)", "4%"), ("SVM", "<1%"),
                                ("Random forest", "0%"), ("Neural network (MLP)", "0%")])


class RecordedAndReliabilityTileTests(SimpleTestCase):
    def tile(self, label, **kwargs):
        return tile(make(STRETCH, **kwargs), label)

    def test_recorded_hours(self):
        recorded = self.tile("Recorded")
        self.assertEqual((recorded["value"], recorded["unit"], recorded["note"]), ("22", "h", "complete day"))
        partial = self.tile("Recorded", partial=True, hours=9.6)
        self.assertEqual((partial["value"], partial["unit"], partial["note"]), ("10", "h", "partial day"))

    def test_complete_and_in_range_is_ok(self):
        t = self.tile("Reliability")
        self.assertEqual((t["value"], t["caution"], t["number"]), ("OK", False, False))
        self.assertEqual(t["note"], "complete day, heart rate in the lab range")

    def test_partial_only(self):
        t = self.tile("Reliability", partial=True, hours=9.6)
        self.assertEqual((t["value"], t["caution"], t["note"]), ("Use with caution", True, "only 10 h recorded"))

    def test_out_of_range_only_in_plain_words(self):
        t = self.tile("Reliability", share_outside=0.40, shift=-1.8)
        self.assertEqual((t["caution"], t["note"]), (True, "watch smooths heart rate more than the lab data"))
        self.assertEqual(self.tile("Reliability", share_outside=0.40, shift=2.0)["note"],
                         "heart rate more uneven than the lab data")

    def test_both(self):
        self.assertEqual(self.tile("Reliability", partial=True, hours=10.0, share_outside=0.40)["note"],
                         "only 10 h recorded; watch smooths heart rate more than the lab data")

    def test_caution_exactly_at_the_flag(self):
        below = arousal.OOD_FLAG_SHARE - 0.001
        self.assertFalse(self.tile("Reliability", share_outside=below)["caution"])
        self.assertTrue(self.tile("Reliability", share_outside=arousal.OOD_FLAG_SHARE)["caution"])

    def test_no_decimals_feature_names_or_jargon_in_the_tiles(self):
        for t in day_summary.tiles(make(STRETCH, partial=True, share_outside=0.6), TZ):
            text = " ".join([t["label"], t["value"], t["note"]])
            for word in ("HR_", "sd", "macro", "OOD", "0.", "distribution"):
                self.assertNotIn(word, text, word)


def day_values(first_minute, last_minute, bpm=70.0):
    values = [None] * 1440
    for m in range(first_minute, last_minute + 1):
        values[m] = bpm + (m % 30)
    return values


class TimelineTests(SimpleTestCase):
    def shapes(self, values, sessions=()):
        return day_summary.timeline(make(STRETCH), values, MIDNIGHT, MIDNIGHT + 86400, list(sessions), TZ)

    def test_the_axis_spans_the_hours_with_data_rounded_out(self):
        shapes = self.shapes(day_values(8 * 60 + 5, 17 * 60 + 50))     # 08:05 .. 17:50
        self.assertEqual(shapes["width"], 600.0)                          # 08:00 .. 18:00
        self.assertEqual(shapes["ticks"][0], "08:00")
        self.assertEqual(shapes["ticks"][-1], "18:00")
        self.assertEqual(len(shapes["ticks"]), 11)                        # every hour

    def test_at_least_six_hours_are_shown(self):
        shapes = self.shapes(day_values(10 * 60, 11 * 60 + 30))         # 1.5 h of data
        self.assertEqual(shapes["width"], 360.0)
        self.assertEqual(shapes["ticks"][0], "08:00")
        self.assertEqual(shapes["ticks"][-1], "14:00")

    def test_a_long_span_ticks_every_two_hours_and_ends_on_a_tick(self):
        shapes = self.shapes(day_values(0, 1439))
        self.assertEqual(shapes["width"], 1440.0)
        self.assertEqual(shapes["ticks"], ["00:00", "02:00", "04:00", "06:00", "08:00", "10:00",
                                           "12:00", "14:00", "16:00", "18:00", "20:00", "22:00", "24:00"])
        odd = self.shapes(day_values(6 * 60, 18 * 60 + 30))               # 06:00 .. 19:00 = 13 h
        self.assertEqual(odd["width"] % 120, 0)

    def test_two_or_three_reference_lines_inside_the_range(self):
        shapes = self.shapes(day_values(8 * 60, 17 * 60))                 # 70 .. 99 bpm
        values = [r["bpm"] for r in shapes["references"]]
        self.assertTrue(2 <= len(values) <= 3, values)
        self.assertTrue(all(shapes["low"] < v < shapes["high"] for v in values))
        for r in shapes["references"]:
            self.assertAlmostEqual(r["px"], r["y"] * 1.4, places=1)

    def test_bands_carry_a_short_label_and_one_of_two_shades(self):
        sessions = [(at(10, 0), at(10, 20), "rest"), (at(10, 40), at(11, 0), "stress_task"),
                    (at(12, 0), at(12, 20), "recovery"), (at(13, 0), at(13, 10), "natural_stress")]
        bands = self.shapes(day_values(8 * 60, 17 * 60), sessions)["sessions"]
        self.assertEqual([(b["label"], b["shade"]) for b in bands],
                         [("Rest", "calm"), ("Stress", "stress"), ("Recovery", "calm"),
                          ("Natural stress", "stress")])
        self.assertEqual((bands[0]["x"], bands[0]["w"]), (120.0, 20.0))  # from 08:00
        self.assertAlmostEqual(bands[0]["left"], 120 / 600 * 100, places=2)    # 08:00 .. 18:00

    def test_back_to_back_bands_carry_a_code_the_times_and_a_tooltip(self):
        sessions = [(at(10, 0), at(10, 10), "rest"), (at(10, 10), at(10, 20), "stress_task"),
                    (at(10, 20), at(10, 40), "recovery"), (at(12, 0), at(12, 30), "natural_stress")]
        bands = self.shapes(day_values(8 * 60, 17 * 60), sessions)["sessions"]
        self.assertEqual([b["code"] for b in bands], ["R", "S", "Rc", "N"])
        self.assertEqual([b["times"] for b in bands],
                         ["10:00–10:10", "10:10–10:20", "10:20–10:40", "12:00–12:30"])
        self.assertEqual(bands[1]["title"], "Stress 10:10–10:20")
        self.assertEqual([b["label"] for b in bands], ["Rest", "Stress", "Recovery", "Natural stress"])
        self.assertAlmostEqual(bands[1]["left"], bands[0]["left"] + bands[0]["pct"], places=2)  # touching

    def test_flag_bars_and_the_line_start_from_the_first_shown_hour(self):
        shapes = self.shapes(day_values(8 * 60, 17 * 60))
        self.assertTrue(shapes["path"].startswith("M0.5 "))
        self.assertIn((160.0, 24.5), shapes["rows"][0]["bars"])         # 10:40 = 160 min after 08:00

    def test_both_band_shades_are_defined_for_day_and_night(self):
        from pathlib import Path
        css = (Path(__file__).resolve().parent.parent / "static" / "app.css").read_text(encoding="utf-8")
        self.assertIn(".tl-session-calm { fill: var(--rule); }", css)
        self.assertIn(".tl-session-stress { fill: var(--rule-strong); }", css)
