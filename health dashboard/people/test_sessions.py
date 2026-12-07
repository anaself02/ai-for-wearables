"""The Sessions tab: entering labels, the labelling rule, grading, access, export.

Every reading is synthetic (people.testing). Most tests use stand-ins for the
four frozen WESAD models (health.test_final_models); the guard test uses the real
frozen models when the sibling wearable-ml project is present, and skips otherwise.
"""

import logging
import os
import re
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from unittest import mock, skipUnless
from zoneinfo import ZoneInfo

from django.conf import settings
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from health import arousal, final_models
from health.test_final_models import fake_final, patched_final
from health.test_arousal import make_person
from people import sessions
from people.fitguard import fit_guard
from people.models import Session
from people.session_forms import SessionForm
from people.testing import StaffTestCase, make_user

TZ = "America/Toronto"
DAY = date(2026, 9, 17)          # synthetic readings cover 2026-09-17 and -18 UTC
NOTE = "zebra-note-should-never-leave"
HAVE_FINAL = os.path.exists(os.path.join(settings.FINAL_MODELS_DIR, "model_card.json"))


def patched_models():
    return patched_final()


def add(person, kind, start, minutes, note="", rating=None, day=DAY):
    """A session from local clock time on `day`."""
    begin = sessions.local_to_utc(day, start, person.timezone)
    return Session.objects.create(person=person, kind=kind, start_utc=begin,
                                  end_utc=begin + timedelta(minutes=minutes),
                                  note=note, rating=rating)


def form(person, instance=None, **data):
    values = {"date": "2026-09-17", "start_time": "10:00", "end_time": "10:10",
              "kind": "rest", "rating": "", "note": ""}
    values.update(data)
    return SessionForm(values, person=person, instance=instance)


def score_block(html):
    start = html.index('<div class="session-score">')
    end = html.index("</section>", start)
    return html[start:end]


class ValidationTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.person = make_person("alpha", days=(DAY,))

    def test_end_must_be_after_start(self):
        for end in ("10:00", "09:59"):
            f = form(self.person, end_time=end)
            self.assertFalse(f.is_valid(), end)
            self.assertIn("The end must be after the start.", f.non_field_errors())

    def test_overlapping_sessions_are_rejected_touching_ones_are_not(self):
        add(self.person, "rest", time(10, 0), 10)
        overlap = form(self.person, start_time="10:05", end_time="10:20")
        self.assertFalse(overlap.is_valid())
        self.assertIn("overlaps", " ".join(overlap.non_field_errors()))
        inside = form(self.person, start_time="10:02", end_time="10:03")
        self.assertFalse(inside.is_valid())
        touching = form(self.person, start_time="10:10", end_time="10:20")
        self.assertTrue(touching.is_valid(), touching.errors)

    def test_editing_a_session_does_not_clash_with_itself(self):
        session = add(self.person, "rest", time(10, 0), 10)
        f = form(self.person, instance=session, end_time="10:15")
        self.assertTrue(f.is_valid(), f.errors)
        f.save()
        session.refresh_from_db()
        self.assertEqual(session.end_utc - session.start_utc, timedelta(minutes=15))

    def test_another_persons_session_is_not_an_overlap(self):
        other = make_person("beta", days=(DAY,))
        add(other, "rest", time(10, 0), 10)
        self.assertTrue(form(self.person).is_valid())

    def test_rating_must_be_1_to_5_and_note_is_short(self):
        self.assertFalse(form(self.person, rating="6").is_valid())
        self.assertFalse(form(self.person, note="x" * 201).is_valid())
        self.assertTrue(form(self.person, rating="3", note="ok").is_valid())


class DaylightSavingTests(TestCase):
    def test_local_time_is_stored_in_utc_with_the_right_offset(self):
        summer = sessions.local_to_utc(date(2026, 7, 1), time(10, 0), TZ)
        winter = sessions.local_to_utc(date(2026, 12, 1), time(10, 0), TZ)
        self.assertEqual(summer, datetime(2026, 7, 1, 14, 0, tzinfo=timezone.utc))
        self.assertEqual(winter, datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc))

    def test_a_time_that_does_not_exist_is_refused(self):
        with self.assertRaisesRegex(sessions.SessionError, "does not exist"):
            sessions.local_to_utc(date(2026, 3, 8), time(2, 30), TZ)

    def test_a_time_that_happens_twice_is_refused(self):
        with self.assertRaisesRegex(sessions.SessionError, "happens twice"):
            sessions.local_to_utc(date(2026, 11, 1), time(1, 30), TZ)

    def test_a_session_across_the_change_has_its_real_length(self):
        start = sessions.local_to_utc(date(2026, 11, 1), time(0, 30), TZ)
        end = sessions.local_to_utc(date(2026, 11, 1), time(3, 0), TZ)
        self.assertEqual(end - start, timedelta(hours=3, minutes=30))
        start = sessions.local_to_utc(date(2026, 3, 8), time(1, 0), TZ)
        end = sessions.local_to_utc(date(2026, 3, 8), time(4, 0), TZ)
        self.assertEqual(end - start, timedelta(hours=2))

    def test_the_form_uses_the_same_conversion(self):
        person = make_person("alpha", days=(DAY,))
        f = form(person, date="2026-11-01", start_time="00:30", end_time="03:00")
        self.assertTrue(f.is_valid(), f.errors)
        session = f.save()
        self.assertEqual(session.end_utc - session.start_utc, timedelta(hours=3, minutes=30))


class WindowRuleTests(TestCase):
    def epochs(self, day, clock, minutes):
        start = int(sessions.local_to_utc(day, clock, TZ).timestamp())
        return start, start + minutes * 60

    def test_windows_lie_fully_inside_the_session_after_the_buffer(self):
        start, end = self.epochs(DAY, time(10, 0, 10), 10)   # off-grid start
        starts = sessions.label_window_starts(start, end, TZ)
        self.assertTrue(len(starts) > 0)
        self.assertTrue(all(s >= start + sessions.LABEL_LAG_SECONDS for s in starts))
        self.assertTrue(all(s + arousal.WINDOW_SECONDS <= end for s in starts))

    def test_windows_crossing_a_boundary_are_dropped(self):
        start, end = self.epochs(DAY, time(10, 0), 10)
        starts = list(sessions.label_window_starts(start, end, TZ))
        midnight = int(datetime(2026, 9, 17, tzinfo=ZoneInfo(TZ)).timestamp())
        grid = range(midnight, midnight + 86400, arousal.STEP_SECONDS)
        crossing = [s for s in grid if s < end < s + arousal.WINDOW_SECONDS
                    or s < start < s + arousal.WINDOW_SECONDS]
        self.assertTrue(crossing)
        self.assertFalse(set(crossing) & set(starts))
        # 10 min, minus the 60 s buffer, minus the last 60 s window length: 17 windows.
        self.assertEqual(len(starts), 17)

    def test_the_buffer_excludes_the_first_minute(self):
        start, end = self.epochs(DAY, time(10, 0), 2)
        self.assertEqual(list(sessions.label_window_starts(start, end, TZ)),
                         [start + 60])
        start, end = self.epochs(DAY, time(10, 0), 1)
        self.assertEqual(len(sessions.label_window_starts(start, end, TZ)), 0)

    def test_windows_are_on_the_same_grid_as_the_arousal_page(self):
        start, end = self.epochs(DAY, time(10, 0, 10), 30)
        day_grid = set(arousal.window_starts(DAY, TZ).tolist())
        self.assertTrue(set(sessions.label_window_starts(start, end, TZ).tolist()) <= day_grid)

    def test_label_mapping(self):
        self.assertEqual(sessions.PRIMARY_LABELS,
                         {Session.Kind.REST: 0, Session.Kind.STRESS_TASK: 1})
        self.assertNotIn(Session.Kind.RECOVERY, sessions.PRIMARY_LABELS)
        self.assertNotIn(Session.Kind.NATURAL_STRESS, sessions.PRIMARY_LABELS)


class GradingTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.person = make_person("alpha", days=(DAY, DAY + timedelta(days=1)))

    def test_too_few_windows_shows_counts_only(self):
        add(self.person, "rest", time(10, 0), 10)
        add(self.person, "stress_task", time(10, 10), 10)
        with patched_models():
            result = sessions.score(self.person)
        self.assertTrue(result.available)
        self.assertFalse(result.enough)
        self.assertEqual(result.counts, {"non_stress": 17, "stress": 17, "other": 0})
        self.assertEqual(result.results, [])

    def test_recovery_and_natural_stress_are_not_in_the_primary_score(self):
        add(self.person, "rest", time(10, 0), 20)
        add(self.person, "stress_task", time(10, 20), 20)
        add(self.person, "recovery", time(10, 40), 20)
        add(self.person, "natural_stress", time(12, 0), 10)
        with patched_models():
            result = sessions.score(self.person)
        self.assertEqual(result.counts, {"non_stress": 37, "stress": 37, "other": 37 + 17})
        primary = [row["primary"] for row in result.per_session]
        self.assertEqual(primary, [True, True, False, False])

    def test_every_model_is_scored_on_the_same_windows(self):
        add(self.person, "rest", time(10, 0), 20)
        add(self.person, "stress_task", time(10, 20), 20)
        with patched_models():
            result = sessions.score(self.person)
        self.assertTrue(result.enough)
        self.assertEqual([title for title, _ in result.results],
                         [title for _, title in sessions.MODEL_NAMES])
        for title, m in result.results:
            rows = [sum(r) for r in m["confusion"]]
            self.assertEqual(rows, [37, 37], title)
            self.assertEqual([c["support"] for c in m["per_class"]], [37, 37], title)
        for title, m in result.results:
            self.assertIsNotNone(m["auroc"], title)
            self.assertTrue(0.0 <= m["auroc"] <= 1.0, title)

    def test_all_windows_are_predicted_in_one_call_with_the_same_result_as_one_call_per_session(self):
        for kind, start in (("rest", time(10, 0)), ("stress_task", time(10, 20)),
                            ("recovery", time(10, 40)), ("rest", time(12, 0)),
                            ("natural_stress", time(13, 0))):
            add(self.person, kind, start, 10 if start.hour >= 12 else 20)
        real = final_models.predict_all
        calls = []

        def counting(final, rows):
            calls.append(len(rows))
            return real(final, rows)

        with patched_models(), mock.patch.object(final_models, "predict_all", counting):
            result = sessions.score(self.person)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], sum(row["windows"] for row in result.per_session))

        # The per-session shares equal what separate calls on each session's windows give.
        final = fake_final()
        for number, session, epochs, cover, rows in sessions.session_windows(self.person):
            separate = real(final, rows)
            shown = dict(result.per_session[number - 1]["stress"])
            for key in final_models.MODEL_KEYS:
                want = (sum(separate[key][0]) / len(rows)) if rows else None
                self.assertEqual(shown[key], want, (number, key))

    def test_no_sessions_and_no_frozen_models_are_said_plainly(self):
        self.assertEqual(sessions.score(self.person).reason, "No sessions recorded yet.")
        add(self.person, "rest", time(10, 0), 10)
        with tempfile.TemporaryDirectory() as empty, override_settings(FINAL_MODELS_DIR=empty):
            result = sessions.score(self.person)
        self.assertFalse(result.available)
        self.assertIn("frozen model card was not found", result.reason)

    def exact(self, kind, start, seconds):
        begin = sessions.local_to_utc(DAY, start, self.person.timezone)
        return Session.objects.create(person=self.person, kind=kind, start_utc=begin,
                                      end_utc=begin + timedelta(seconds=seconds))

    def test_the_30_window_rule_at_its_boundary(self):
        # 990 s holds windows from start + 60 s to end - 60 s: exactly 30.
        self.assertEqual(sessions.MIN_WINDOWS_PER_CLASS, 30)
        self.exact("rest", time(10, 0), 990)
        stress = self.exact("stress_task", time(10, 30), 960)       # 29 windows
        with patched_models():
            result = sessions.score(self.person)
        self.assertEqual(result.counts, {"non_stress": 30, "stress": 29, "other": 0})
        self.assertFalse(result.enough)
        self.assertEqual(result.results, [])
        stress.delete()
        self.exact("stress_task", time(10, 30), 990)                # 30 windows
        with patched_models():
            result = sessions.score(self.person)
        self.assertEqual(result.counts, {"non_stress": 30, "stress": 30, "other": 0})
        self.assertTrue(result.enough)
        self.assertEqual([title for title, _ in result.results],
                         [title for _, title in final_models.MODEL_NAMES])

    def test_every_session_reports_all_four_models_share(self):
        add(self.person, "rest", time(10, 0), 10)
        add(self.person, "recovery", time(10, 10), 10)
        with patched_models():
            result = sessions.score(self.person)
        for row in result.per_session:
            self.assertEqual([key for key, _ in row["stress"]], final_models.MODEL_KEYS)

    def test_out_of_distribution_sessions_are_flagged_not_interpretable(self):
        add(self.person, "rest", time(10, 0), 20)
        add(self.person, "stress_task", time(10, 20), 20)
        narrow = {"min": 1000.0, "max": 1001.0, "mean": 1000.5, "std": 1.0}
        with patched_final(fake_final(stats=narrow)):
            result = sessions.score(self.person)
        self.assertTrue(result.out_of_distribution)
        self.assertTrue(result.results)                  # still shown ...
        self.assertIn("NOT interpretable", result.caveat)  # ... and flagged
        wide = {"min": -1000.0, "max": 1000.0, "mean": 70.0, "std": 10.0}
        with patched_final(fake_final(stats=wide)):
            result = sessions.score(self.person)
        self.assertFalse(result.out_of_distribution)
        self.assertNotIn("NOT interpretable", result.caveat)

    def test_coverage_counts_readings_and_warns_when_low(self):
        session = add(self.person, "rest", time(10, 0), 10)
        start = int(session.start_utc.timestamp())
        import numpy as np
        full = sessions.coverage(np.arange(start, start + 600, 3), start, start + 600, TZ)
        self.assertEqual((full["readings"], full["share"], full["low"]), (200, 1.0, False))
        half = sessions.coverage(np.arange(start, start + 300, 3), start, start + 600, TZ)
        self.assertEqual((half["share"], half["low"]), (0.5, True))
        none = sessions.coverage(np.array([], dtype="int64"), start, start + 600, TZ)
        self.assertEqual((none["readings"], none["first"], none["low"]), (0, None, True))


class PageAndCaveatTests(StaffTestCase):
    @classmethod
    def setUpTestData(cls):
        cls.person = make_person("alpha", days=(DAY, DAY + timedelta(days=1)))

    def get(self):
        with patched_models():
            return self.client.get(reverse("people:sessions", args=["alpha"])).content.decode()

    def test_the_score_never_renders_without_its_caveat(self):
        cases = [((10, 10)), ((20, 20))]          # not enough, then enough
        for rest, stress in cases:
            Session.objects.all().delete()
            add(self.person, "rest", time(10, 0), rest)
            add(self.person, "stress_task", time(11, 0), stress)
            html = self.get()
            block = score_block(html)
            for needed in ("not a clinical measure", "outside the WESAD",
                           "Fitbit Air", "median reading spacing",
                           "No confidence interval is possible",
                           "do not generalise"):
                self.assertIn(needed, block, (rest, needed))
            outside = html.replace(block, "")
            for score_text in ("Macro-F1", "Share predicted stress", "Primary score",
                               'class="confusion"', 'class="score-summary"'):
                self.assertNotIn(score_text, outside, score_text)
            if rest == 20:
                self.assertIn("Macro-F1", block)
                self.assertLess(block.index("not a clinical"), block.index("Macro-F1"))
            else:
                self.assertIn("Metrics need at least 30 labelled windows per class", block)
                self.assertNotIn("Macro-F1", block)

    def test_a_score_cannot_be_built_without_its_evidence(self):
        with self.assertRaises(ValueError):
            sessions.SessionScore.graded(ood_rows=[])

    def test_the_template_prints_scores_only_inside_the_caveat_block(self):
        path = os.path.join(settings.BASE_DIR, "templates", "people", "sessions.html")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        block_start = source.index('<div class="session-score">')
        # The warning (or, in distribution, the caveat) opens the block in both
        # branches; every score is printed after it.
        caveat = source.index("score-warning")
        self.assertEqual(source.count("score-warning"), 2)
        self.assertEqual(source.count("not a clinical measure"), 2)
        self.assertEqual(source.count("score.worst_ood_feature"), 2)
        self.assertLess(block_start, caveat)
        for name in ("score.results", "score_rows", "score.per_session", "score.counts", "score.enough"):
            for match in re.finditer(re.escape(name), source):
                self.assertGreater(match.start(), caveat, name)

    def test_the_page_shows_the_help_constants_and_missing_wesad(self):
        add(self.person, "rest", time(10, 0), 10)
        html = " ".join(self.get().split())
        for text in ("10 minutes of seated rest", "backwards aloud by 13",
                     "Only on yourself", "Stop at any time", "subjective",
                     "60 s</strong> after the session start", "30</strong> labelled windows per class"):
            self.assertIn(text, html, text)
        with tempfile.TemporaryDirectory() as empty, override_settings(FINAL_MODELS_DIR=empty):
            html = self.client.get(reverse("people:sessions", args=["alpha"])).content.decode()
        self.assertIn("frozen model card was not found", html)

    def page(self, final=None):
        with patched_final(final):
            return self.client.get(reverse("people:sessions", args=["alpha"])).content.decode()

    def enough_sessions(self):
        add(self.person, "rest", time(10, 0), 20)
        add(self.person, "stress_task", time(11, 0), 20)

    def test_out_of_distribution_shows_one_warning_and_no_duplicates(self):
        self.enough_sessions()
        block = score_block(self.page())            # the stand-in range puts windows outside
        with patched_final():
            worst = sessions.score(self.person).worst_ood_feature
        self.assertEqual(block.count("NOT interpretable"), 1)
        self.assertEqual(block.count("score-warning"), 1)
        self.assertNotIn("OUT OF DISTRIBUTION:", block)
        self.assertIn('class="notice score-warning"', block)
        warning = block[:block.index('<div class="score-grid">')]
        for text in ("NOT interpretable", "outside the WESAD training range ({})".format(worst),
                     "Wrist heart rate only, models trained on laboratory stress (WESAD), not a clinical measure."):
            self.assertIn(text, warning, text)

    def test_in_distribution_shows_the_plain_caveat_in_the_same_place(self):
        self.enough_sessions()
        wide = {"min": -1000.0, "max": 1000.0, "mean": 70.0, "std": 10.0}
        block = score_block(self.page(fake_final(stats=wide)))
        self.assertNotIn("NOT interpretable", block)
        self.assertIn('class="score-caveat score-warning"', block)
        self.assertIn("under the 25% flag", block)
        self.assertIn("not a clinical measure", block)
        self.assertLess(block.index("score-warning"), block.index("score-summary"))

    def test_the_results_layout(self):
        self.enough_sessions()
        block = " ".join(score_block(self.page()).split())
        grid = block[block.index('<div class="score-grid">'):block.index("<h3>Per session</h3>")]
        self.assertEqual(grid.count('<div class="score-col">'), 2)
        left, right = grid.split('<div class="score-col">')[1:]
        self.assertEqual(left.count('<li>'), 4)
        self.assertIn("What the models are and what they cannot claim", left)
        summary = left[left.index('class="score-summary"'):]
        for head in ("Macro-F1", "Balanced accuracy", "AUROC", "Stress recall", "Non-stress recall"):
            self.assertIn(head, summary, head)
        # Short model names: the threshold's cut is in the bullets, not in every row.
        for title in ("Threshold", "SVM", "Random forest", "MLP"):
            self.assertIn('<th scope="row">{}</th>'.format(title), summary, title)
            self.assertIn("<h4>{}</h4>".format(title), right, title)
        self.assertNotIn("Threshold (HR_mean cut)", summary + right)
        self.assertIn("Threshold cut: stress above HR_mean", left)
        self.assertEqual(right.count('class="confusion"'), 4)
        self.assertNotIn("Precision", block)             # the per-model tables are gone
        per_session = block[block.index('class="session-table"'):block.index("How this is scored")]
        self.assertIn('colspan="4" class="group">Share predicted stress', per_session)
        for short in ("Threshold", "SVM", "RF", "MLP"):
            self.assertIn('<th class="num">{}</th>'.format(short), per_session)
        self.assertNotIn("table-scroll", per_session)
        details = block[block.index('<details class="pending score-how">'):]
        self.assertNotIn("<details open", block)
        self.assertIn("No confidence interval is possible", details)
        self.assertIn("Export session results", block)

    def tiles(self, html):
        block = score_block(html)
        row = block[block.index('<dl class="tiles">'):block.index("</dl>", block.index('<dl class="tiles">'))]
        return re.findall(r'<div class="(tile[^"]*)">\s*<dt class="tile-label">(.*?)</dt>\s*'
                          r'<dd class="tile-value[^"]*">(.*?)(?:<span class="unit">.*?</span>)?</dd>\s*<dd class="tile-note">(.*?)</dd>', row, re.S)

    def test_the_tiles_match_the_computed_scores(self):
        self.enough_sessions()
        html = self.page()
        with patched_final():
            result = sessions.score(self.person)
        f1 = {title: m["macro_f1"] for title, m in result.results}
        names = dict(final_models.MODEL_NAMES)
        trained = sorted("{:.2f}".format(f1[names[k]]) for k in ("svm", "rf", "mlp"))
        tiles = self.tiles(html)
        self.assertEqual([label for _, label, _, _ in tiles],
                         ["Labelled windows", "Simple rule", "Trained models", "Reliability"])
        self.assertEqual(tiles[0][2], "{} / {}".format(result.counts["non_stress"], result.counts["stress"]))
        self.assertEqual(tiles[1][2], "{:.2f}".format(f1[names["threshold"]]))
        self.assertEqual(tiles[2][2], trained[0] if trained[0] == trained[-1]
                         else "{}–{}".format(trained[0], trained[-1]))
        self.assertIn("macro-F1", tiles[1][3])
        # Tiles sit after the warning and before the summary table, inside the score block.
        block = score_block(html)
        self.assertLess(block.index("score-warning"), block.index('<dl class="tiles">'))
        self.assertLess(block.index('<dl class="tiles">'), block.index('class="score-summary"'))
        self.assertNotIn('class="tiles"', html.replace(block, ""))

    def test_use_with_caution_exactly_when_out_of_distribution(self):
        self.enough_sessions()
        flagged = self.tiles(self.page())[3]                  # the stand-in range puts windows outside
        self.assertEqual(flagged[:3], ("tile caution", "Reliability", "Use with caution"))
        self.assertIn("than the lab data", flagged[3])
        wide = {"min": -1000.0, "max": 1000.0, "mean": 70.0, "std": 10.0}
        fine = self.tiles(self.page(fake_final(stats=wide)))
        self.assertEqual(fine[3][:3], ("tile", "Reliability", "OK"))
        self.assertEqual([c for c, _, _, _ in fine], ["tile"] * 4)

    def test_counts_only_tiles_show_no_metric(self):
        add(self.person, "rest", time(10, 0), 10)
        add(self.person, "stress_task", time(11, 0), 10)
        tiles = self.tiles(self.page())
        self.assertIn("need 30 each", tiles[0][3])
        self.assertEqual([v for _, _, v, _ in tiles[1:3]], ["–", "–"])
        self.assertNotRegex(tiles[1][2] + tiles[2][2], r"\d")

    def test_counts_only_keeps_the_layout_without_metrics(self):
        add(self.person, "rest", time(10, 0), 10)
        add(self.person, "stress_task", time(11, 0), 10)
        block = score_block(self.page())
        self.assertIn('<div class="score-grid counts-only">', block)
        self.assertEqual(block.count('<div class="score-col">'), 1)
        self.assertIn("Labelled windows: non-stress", block)
        self.assertEqual(block.count("Metrics need at least 30 labelled windows per class"), 1)
        self.assertIn('class="session-table"', block)
        self.assertNotIn('class="score-summary"', block)
        self.assertNotIn('class="confusion"', block)
        self.assertNotIn("Confusion matrices", block)

    def test_the_layout_styles_use_existing_tokens_and_stack_when_narrow(self):
        path = os.path.join(settings.BASE_DIR, "static", "app.css")
        with open(path, encoding="utf-8") as handle:
            css = handle.read()
        start = css.index("/* ---- sessions")
        part = css[start:css.index("/* ---- people", start)]
        # About 55/45, so the summary keeps every header on one line at 1440 px.
        self.assertIn(".score-grid { display: grid; grid-template-columns: minmax(0, 11fr) minmax(0, 9fr)", part)
        self.assertIn(".score-summary th, .score-summary td { white-space: nowrap;", part)
        self.assertRegex(part, r"@media \(max-width: \d+px\) \{\s*\.score-grid \{ grid-template-columns: minmax\(0, 1fr\); \}")
        self.assertNotRegex(part, r"#[0-9a-fA-F]{3,8}\b|\b(rgb|rgba|hsl|hsla)\(|--accent")
        for token in set(re.findall(r"var\((--[\w-]+)\)", part)):
            self.assertRegex(css, r"(?m)^\s*%s\s*:" % re.escape(token), token)

    def test_how_to_run_a_session_is_one_closed_section_before_the_form(self):
        html = self.page()
        self.assertEqual(html.count('<details class="pending session-howto">'), 1)
        self.assertNotIn('<details class="pending session-howto" open', html)
        howto = html[html.index('<details class="pending session-howto">'):]
        howto = howto[:howto.index("</details>")]
        self.assertIn("<summary>How to run a session</summary>", howto)
        for text in ("10 minutes of seated rest", "backwards aloud by 13", "Only on yourself",
                     "Limits of these labels", "They are subjective", "The body lags behind the label"):
            self.assertIn(text, howto, text)
        self.assertNotIn('id="how-heading"', html)
        order = [html.index(marker) for marker in (
            'class="notice"', 'session-howto', 'id="form-heading"', 'id="list-heading"', 'id="score-heading"')]
        self.assertEqual(order, sorted(order))

    def test_the_form_puts_five_fields_on_one_row_then_note_and_button(self):
        html = self.page()
        form = html[html.index('<form method="post" class="session-form"'):]
        form = form[:form.index("</form>")]
        names = re.findall(r'<div class="field field-(\w+)">', form)
        self.assertEqual(names, ["date", "start_time", "end_time", "kind", "rating", "note"])
        for name in names:                                  # a label for every control
            self.assertRegex(form, r'<label for="id_%s">' % name)
            self.assertRegex(form, r'id="id_%s"' % name)
        self.assertIn("Stress rating (1-5, optional)", form)
        self.assertLess(form.index("field-note"), form.index('<div class="form-submit">'))
        css = open(os.path.join(settings.BASE_DIR, "static", "app.css"), encoding="utf-8").read()
        self.assertIn(".session-form { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));", css)
        self.assertIn(".session-form .field-note { grid-column: 1 / span 4; }", css)
        self.assertRegex(css, r"@media \(max-width: 860px\) \{\s*\.session-form \{ grid-template-columns: repeat\(3, minmax\(0, 1fr\)\); \}")

    def test_the_form_still_validates_and_shows_errors_by_its_fields(self):
        url = reverse("people:sessions", args=["alpha"])
        response = self.client.post(url, {"date": "2026-09-17", "start_time": "10:00",
                                          "end_time": "09:00", "kind": "rest"})
        html = response.content.decode()
        self.assertIn('class="field-error', html)
        self.assertIn("The end must be after the start.", html)
        self.assertEqual(Session.objects.filter(person=self.person).count(), 0)

    def test_the_session_list_is_compact_with_actions_on_one_line(self):
        add(self.person, "rest", time(10, 0), 10)
        add(self.person, "stress_task", time(11, 0), 10)
        html = self.page()
        listing = html[html.index('id="list-heading"'):html.index('id="score-heading"')]
        intro = re.findall(r'<p class="muted small">(.*?)</p>', listing, re.S)
        self.assertEqual(len(intro), 1)
        self.assertNotIn("\n", intro[0].strip())
        self.assertIn('<table class="session-list">', listing)
        self.assertEqual(listing.count('<div class="row-actions">'), 2)
        for actions in re.findall(r'<div class="row-actions">(.*?)</div>', listing, re.S):
            self.assertIn(">Edit</a>", actions)
            self.assertIn(">Delete</button>", actions)
        css = open(os.path.join(settings.BASE_DIR, "static", "app.css"), encoding="utf-8").read()
        self.assertIn(".row-actions { display: flex;", css)
        self.assertIn(".session-list th, .session-list td { padding: var(--s1) var(--s2); white-space: normal; }", css)

    def test_add_edit_and_delete_through_the_page(self):
        url = reverse("people:sessions", args=["alpha"])
        with patched_models():
            response = self.client.post(url, {"date": "2026-09-17", "start_time": "10:00",
                                              "end_time": "10:10", "kind": "rest"})
            self.assertRedirects(response, url)
            session = Session.objects.get()
            edit = reverse("people:session_edit", args=["alpha", session.pk])
            self.assertEqual(self.client.get(edit).status_code, 200)
            self.client.post(edit, {"date": "2026-09-17", "start_time": "10:00",
                                    "end_time": "10:20", "kind": "stress_task"})
            session.refresh_from_db()
            self.assertEqual(session.kind, "stress_task")
            self.client.post(reverse("people:session_delete", args=["alpha", session.pk]))
        self.assertFalse(Session.objects.exists())


class AccessTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.alpha = make_person("alpha", days=(DAY,))
        cls.beta = make_person("beta", days=(DAY,))
        cls.owner_a, _ = make_user("a@example.com", linked_to=cls.alpha)
        cls.beta_session = add(cls.beta, "rest", time(10, 0), 10, note=NOTE)

    def as_user(self, user):
        client = Client()
        client.force_login(user)
        return client

    def test_an_owner_cannot_reach_the_other_persons_sessions(self):
        client = self.as_user(self.owner_a)
        pk = self.beta_session.pk
        for url in (reverse("people:sessions", args=["beta"]),
                    reverse("people:sessions_export", args=["beta"]),
                    reverse("people:session_edit", args=["beta", pk]),
                    reverse("people:session_edit", args=["alpha", pk])):
            self.assertEqual(client.get(url).status_code, 404, url)
        for url in (reverse("people:session_delete", args=["beta", pk]),
                    reverse("people:session_delete", args=["alpha", pk])):
            self.assertEqual(client.post(url).status_code, 404, url)
        self.assertTrue(Session.objects.filter(pk=pk).exists())

    def test_a_session_is_never_shown_under_another_name_even_for_staff(self):
        staff, _ = make_user("staff@example.com", staff=True)
        client = self.as_user(staff)
        self.assertEqual(client.get(reverse("people:session_edit",
                                            args=["alpha", self.beta_session.pk])).status_code, 404)
        with patched_models():
            html = client.get(reverse("people:sessions", args=["alpha"])).content.decode()
        self.assertNotIn(NOTE, html)
        self.assertIn("No sessions recorded yet.", html)

    def test_anonymous_is_sent_to_login(self):
        response = Client().get(reverse("people:sessions", args=["alpha"]))
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login/", response["Location"])


class ExportTests(StaffTestCase):
    def test_export_has_no_notes_and_no_real_dates(self):
        person = make_person("alpha", days=(DAY, DAY + timedelta(days=1)))
        add(person, "rest", time(10, 0), 10, note=NOTE, rating=2)
        add(person, "stress_task", time(10, 30), 10, note=NOTE, rating=4)
        add(person, "recovery", time(9, 0), 10, note=NOTE, day=DAY + timedelta(days=1))
        with patched_models():
            response = self.client.get(reverse("people:sessions_export", args=["alpha"]))
        text = response.content.decode()
        self.assertEqual(response["Content-Type"], "text/csv")
        self.assertNotIn(NOTE, text)
        self.assertNotRegex(text, r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}")
        self.assertNotRegex(text, r"(?i)\b(sep|september|2026)\b")
        lines = text.strip().splitlines()
        self.assertEqual(lines[0].split(","), sessions.EXPORT_COLUMNS)
        self.assertEqual([line.split(",")[0] for line in lines[1:]],
                         ["Session 1", "Session 2", "Session 3"])
        self.assertEqual([line.split(",")[3] for line in lines[1:]], ["0", "30", "1380"])
        self.assertNotIn("note", lines[0])

    def test_the_note_is_never_logged(self):
        person = make_person("alpha", days=(DAY,))
        url = reverse("people:sessions", args=["alpha"])
        with patched_models(), self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger("probe").debug("probe")
            self.client.post(url, {"date": "2026-09-17", "start_time": "10:00",
                                   "end_time": "10:10", "kind": "rest", "note": NOTE})
            self.client.post(url, {"date": "2026-09-17", "start_time": "10:05",
                                   "end_time": "10:20", "kind": "rest", "note": NOTE})
            self.client.get(url)
            self.client.get(reverse("people:sessions_export", args=["alpha"]))
        self.assertNotIn(NOTE, "\n".join(logs.output))
        self.assertEqual(Session.objects.filter(person=person).count(), 1)


class NeverFitsOnSessionsTests(StaffTestCase):
    SOURCES = ("sessions.py", "views_sessions.py", "session_forms.py")

    def test_sessions_source_makes_no_fit_or_save_call(self):
        forbidden = re.compile(r"\bfit\(|\.fit_transform\(|partial_fit|joblib\.dump|"
                               r"pickle\.dump|GridSearchCV|RandomizedSearchCV|\bclone\(")
        root = os.path.dirname(os.path.abspath(sessions.__file__))
        offenders = []
        for name in self.SOURCES:
            with open(os.path.join(root, name), encoding="utf-8") as handle:
                offenders += ["{}: {}".format(name, line.strip()) for line in handle
                              if forbidden.search(line)]
        self.assertEqual(offenders, [])

    def test_the_in_memory_training_path_is_gone(self):
        import importlib.util
        self.assertIsNone(importlib.util.find_spec("health.wesad_binary"))

    @skipUnless(HAVE_FINAL, "the frozen wearable-ml models are not present")
    def test_the_whole_sessions_flow_runs_with_every_fit_patched_to_raise(self):
        person = make_person("alpha", days=(DAY, DAY + timedelta(days=1)))
        add(person, "rest", time(10, 0), 20)
        add(person, "stress_task", time(10, 20), 20)
        url = reverse("people:sessions", args=["alpha"])
        with fit_guard():
            self.client.post(url, {"date": "2026-09-17", "start_time": "11:00",
                                   "end_time": "11:20", "kind": "recovery"})
            html = self.client.get(url).content.decode()
            self.assertIn("Macro-F1", html)
            self.assertEqual(self.client.get(
                reverse("people:sessions_export", args=["alpha"])).status_code, 200)
            result = sessions.score(person)
        self.assertTrue(result.enough)
        self.assertEqual(result.n_wesad_subjects, 15)
