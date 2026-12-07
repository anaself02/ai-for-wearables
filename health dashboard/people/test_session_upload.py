"""Uploading many labelled sessions from a CSV or Excel file.

Every row and every account here is synthetic. The grade is stubbed on the page
tests (the WESAD models are not what is under test); `sessions.score` is counted
to prove the cached grade is refreshed once per upload, not once per row.
"""

import io
import json
import re
import shutil
import tempfile
import time as clock
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from unittest import mock

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from people import deletion, session_upload, sessions
from people.models import Person, Session
from people.session_forms import SessionForm
from people.testing import make_user

HEADER = "date_local,start_local,end_local,kind,rating_1_5,note\n"
GOOD = HEADER + (
    "2026-11-02,10:00,10:10,rest,1,seated\n"
    "2026-11-02,10:10,10:20,Stress task,4,counting back\n"
    "2026-11-02,10:20,10:40,recovery,,\n")
# A test fixture in the layout of a generated sessions file: extra columns the upload
# ignores (person, start/end in both local and UTC, case, expected), a quoted note with
# a comma, and a kind in plain words. Written to a temporary folder by the test that
# uses it; no file outside the test run is read.
FIXTURE_SESSIONS = (
    "person,date_local,start_local,end_local,start_utc,end_utc,kind,rating_1_5,note,case,expected\n"
    'Test fixture,2026-11-02,10:00,10:10,2026-11-02T15:00:00Z,2026-11-02T15:10:00Z,rest,1,"seated, still",T1,non-stress\n'
    "Test fixture,2026-11-02,10:10,10:20,2026-11-02T15:10:00Z,2026-11-02T15:20:00Z,stress_task,4,counting back,T1,stress\n"
    "Test fixture,2026-11-02,10:20,10:40,2026-11-02T15:20:00Z,2026-11-02T15:40:00Z,recovery,2,seated,T1,non-stress\n")


def csv_file(text, name="sessions.csv"):
    return SimpleUploadedFile(name, text.encode("utf-8"), content_type="text/csv")


def xlsx_bytes(rows):
    from openpyxl import Workbook
    book = Workbook()
    for row in rows:
        book.active.append(row)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


class UploadCase(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="upload-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        patcher = override_settings(AUDIT_LOG_PATH=self.tmp / "audit.log")
        patcher.enable()
        self.addCleanup(patcher.disable)
        stub = mock.patch.object(sessions, "score", return_value=sessions.SessionScore.unavailable("stub"))
        self.score = stub.start()
        self.addCleanup(stub.stop)

        self.alpha = Person.objects.create(slug="alpha", display_name="Alpha", device_label="Fitbit Air",
                                           adapter_key="fitbit-takeout")
        self.beta = Person.objects.create(slug="beta", display_name="Beta", device_label="Fitbit Air",
                                          adapter_key="fitbit-takeout")
        self.staff, _ = make_user("staff@example.com", staff=True)
        self.alpha_user, _ = make_user("alpha@example.com", linked_to=self.alpha)
        self.beta_user, _ = make_user("beta@example.com", linked_to=self.beta)
        self.client.force_login(self.staff)

    def check(self, content, slug="alpha", name="sessions.csv", client=None):
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        return (client or self.client).post(
            reverse("people:sessions_upload", args=[slug]),
            {"file": SimpleUploadedFile(name, data)})

    def confirm(self, response, slug="alpha", client=None, **kw):
        return (client or self.client).post(
            reverse("people:sessions_upload_confirm", args=[slug]),
            {"token": response.context["upload"]["token"]}, **kw)

    def upload(self, content, slug="alpha", name="sessions.csv", client=None):
        """Check, then confirm. -> the message shown after the redirect."""
        response = self.check(content, slug, name, client)
        self.assertEqual(response.status_code, 200)
        done = self.confirm(response, slug, client, follow=True)
        return [str(m) for m in done.context["messages"]]

    def audit_lines(self):
        path = self.tmp / "audit.log"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


class FormatTests(UploadCase):
    def test_a_valid_file_with_local_times_is_added_with_kinds_ratings_and_notes(self):
        self.assertEqual(self.upload(GOOD), ["3 added, 0 skipped."])
        rows = list(Session.objects.filter(person=self.alpha).order_by("start_utc"))
        self.assertEqual([r.kind for r in rows], ["rest", "stress_task", "recovery"])
        self.assertEqual([r.rating for r in rows], [1, 4, None])
        self.assertEqual(rows[0].note, "seated")
        self.assertEqual(rows[0].start_utc, datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc))
        self.assertEqual(rows[0].end_utc, datetime(2026, 11, 2, 15, 10, tzinfo=timezone.utc))
        self.assertEqual(Session.objects.filter(person=self.beta).count(), 0)

    def test_utc_times_with_z_work_and_headers_are_case_insensitive_with_extra_columns(self):
        text = ("Start_UTC;END_UTC;Kind;Rating;Note;Case\r\n"
                "2026-11-04T15:00:00Z;2026-11-04T15:10:00Z;REST;2;calm;A3\r\n")
        self.assertEqual(self.upload(text.encode("utf-8-sig")), ["1 added, 0 skipped."])
        row = Session.objects.get(person=self.alpha)
        self.assertEqual((row.kind, row.rating, row.note), ("rest", 2, "calm"))
        self.assertEqual(row.start_utc, datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc))

    def test_both_time_formats_use_utc_and_must_agree(self):
        head = "date_local,start_local,end_local,start_utc,end_utc,kind\n"
        same = head + "2026-11-02,10:00,10:10,2026-11-02T15:00:00Z,2026-11-02T15:10:00Z,rest\n"
        off = head + "2026-11-02,10:00,10:10,2026-11-02T16:00:00Z,2026-11-02T16:10:00Z,rest\n"
        rows = session_upload.check_file(self.alpha, "a.csv", same.encode())
        self.assertEqual([r.status for r in rows], ["ok"])
        rows = session_upload.check_file(self.alpha, "a.csv", off.encode())
        self.assertEqual(rows[0].status, "error")
        self.assertIn("do not match", rows[0].reason)

    def test_an_excel_first_sheet_with_date_time_and_text_cells(self):
        data = xlsx_bytes([
            ["Date_Local", "Start_Local", "End_Local", "KIND", "Rating_1_5", "Note", "Extra"],
            [date(2026, 11, 2), time(10, 0), time(10, 10), "Rest", 1, "seated", "ignored"],
            ["2026-11-02", "10:10", "10:20", "Stress task", 4.0, None, "x"],
            [datetime(2026, 11, 2), datetime(2026, 11, 2, 10, 20), 0.4444444444, "recovery", None, "", ""],
        ])
        self.assertEqual(self.upload(data, name="sessions.xlsx"), ["3 added, 0 skipped."])
        rows = list(Session.objects.filter(person=self.alpha).order_by("start_utc"))
        self.assertEqual([r.kind for r in rows], ["rest", "stress_task", "recovery"])
        self.assertEqual(rows[1].rating, 4)
        self.assertEqual(rows[2].end_utc, datetime(2026, 11, 2, 15, 40, tzinfo=timezone.utc))

    def test_a_broken_workbook_or_a_wrong_extension_is_refused_whole(self):
        for name, data in (("a.xlsx", b"not a zip"), ("a.txt", GOOD.encode()), ("a.csv", b"")):
            response = self.check(data, name=name)
            self.assertIn("error", response.context["upload"], name)
        self.assertEqual(Session.objects.count(), 0)

    def test_a_file_without_the_needed_columns_is_refused_with_the_format(self):
        response = self.check("start,end,what\n1,2,3\n")
        self.assertIn("date_local", response.context["upload"]["error"])
        self.assertIn("Download the template", response.context["upload"]["error"])

    def test_the_template_has_a_header_and_two_rows_and_passes_its_own_check(self):
        response = self.client.get(reverse("people:sessions_template", args=["alpha"]))
        self.assertIn("attachment", response["Content-Disposition"])
        lines = response.content.decode().strip().splitlines()
        self.assertEqual((len(lines), lines[0]), (3, ",".join(session_upload.TEMPLATE_HEADER)))
        rows = session_upload.check_file(self.alpha, "t.csv", response.content)
        self.assertEqual([r.status for r in rows], ["ok", "ok"])

    def test_a_generated_sessions_file_with_extra_columns_is_accepted_as_it_is(self):
        path = self.tmp / "TEST_FIXTURE_sessions.csv"
        path.write_text(FIXTURE_SESSIONS, encoding="utf-8", newline="")
        rows = session_upload.check_file(self.alpha, path.name, path.read_bytes())
        self.assertEqual(session_upload.counts(rows), {"ok": 3, "exists": 0, "error": 0, "total": 3})
        self.assertEqual([r.kind for r in rows], ["rest", "stress_task", "recovery"])
        self.assertEqual(rows[0].note, "seated, still")
        self.assertEqual(rows[0].start, datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc))


class RowRuleTests(UploadCase):
    def test_a_bad_row_is_skipped_and_the_others_are_added(self):
        text = HEADER + (
            "2026-11-02,10:00,10:10,rest,1,fine\n"
            "2026-11-02,11:00,10:50,rest,1,end before start\n"
            "2026-11-02,12:00,12:10,sleep,1,unknown kind\n"
            "2026-11-02,13:00,13:10,rest,9,rating out of range\n"
            "2026-11-02,14:00,14:10,rest,2,fine too\n"
            "2026-11-02,15:00,,rest,,no end\n"
            "2026-11-02,00:00,13:00,rest,,too long\n"
            "2026-11-03,25:00,26:00,rest,,not a time\n")
        response = self.check(text)
        counts = response.context["upload"]["counts"]
        self.assertEqual((counts["ok"], counts["error"], counts["total"]), (2, 6, 8))
        reasons = {r.number: r.reason for r in response.context["upload"]["rows"] if r.status == "error"}
        self.assertIn("end must be after the start", reasons[3])
        self.assertIn("Unknown kind", reasons[4])
        self.assertIn("rating", reasons[5])
        self.assertIn("needs date_local", reasons[7])
        self.assertIn("at most 12 hours", reasons[8])
        self.assertIn("HH:MM", reasons[9])
        done = self.confirm(response, follow=True)
        message = " ".join(str(m) for m in done.context["messages"])
        self.assertTrue(message.startswith("2 added, 6 skipped ("), message)
        self.assertIn("row 4: Unknown kind", message)
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 2)

    def test_a_time_in_the_spring_gap_is_refused_like_the_form_does(self):
        rows = session_upload.check_file(
            self.alpha, "a.csv", (HEADER + "2026-03-08,02:30,02:40,rest,,\n").encode())
        self.assertEqual(rows[0].status, "error")
        self.assertIn("does not exist", rows[0].reason)

    def test_the_maximum_length_is_also_a_rule_of_the_add_form(self):
        form = SessionForm({"date": "2026-11-02", "start_time": "00:00", "end_time": "13:00",
                            "kind": "rest"}, person=self.alpha)
        self.assertFalse(form.is_valid())
        self.assertIn("at most 12 hours", str(form.errors))

    def test_overlap_with_a_stored_session_is_refused_and_touching_is_not(self):
        Session.objects.create(person=self.alpha, kind="rest",
                               start_utc=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
                               end_utc=datetime(2026, 11, 2, 15, 10, tzinfo=timezone.utc))
        text = HEADER + ("2026-11-02,10:05,10:15,recovery,,\n"       # overlaps the stored one
                         "2026-11-02,10:10,10:20,recovery,,\n")      # starts when it ends
        rows = session_upload.check_file(self.alpha, "a.csv", text.encode())
        self.assertEqual([r.status for r in rows], ["error", "ok"])
        self.assertEqual(rows[0].reason, "Overlaps an existing session.")

    def test_overlap_between_rows_of_the_file_is_refused_for_the_later_row(self):
        text = HEADER + ("2026-11-02,10:00,10:10,rest,,\n"
                         "2026-11-02,10:05,10:15,stress_task,,\n"
                         "2026-11-02,10:10,10:20,stress_task,,\n")
        rows = session_upload.check_file(self.alpha, "a.csv", text.encode())
        self.assertEqual([r.status for r in rows], ["ok", "error", "ok"])
        self.assertEqual(rows[1].reason, "Overlaps row 2.")

    def test_another_profiles_sessions_never_count_as_overlap_or_as_existing(self):
        self.upload(GOOD, slug="beta")
        self.assertEqual(self.upload(GOOD, slug="alpha"), ["3 added, 0 skipped."])


class RepeatAndRaceTests(UploadCase):
    def test_the_same_file_twice_adds_nothing(self):
        self.upload(GOOD)
        response = self.check(GOOD)
        self.assertEqual(response.context["upload"]["counts"], {"ok": 0, "exists": 3, "error": 0, "total": 3})
        self.assertContains(response, "No row can be added")
        self.assertNotContains(response, "upload-confirm")
        # Even a confirm forced past the page adds nothing.
        done = self.confirm(response, follow=True)
        self.assertTrue(str(list(done.context["messages"])[0]).startswith("0 added, 3 skipped ("))
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 3)

    def test_a_row_stored_between_check_and_confirm_is_skipped_not_doubled(self):
        response = self.check(GOOD)
        self.upload(GOOD)                                    # another upload lands first
        done = self.confirm(response, follow=True)
        self.assertTrue(str(list(done.context["messages"])[0]).startswith("0 added, 3 skipped"))
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 3)

    def test_a_repeated_row_in_one_file_is_added_once(self):
        row = "2026-11-02,10:00,10:10,rest,,\n"
        self.assertTrue(self.upload(HEADER + row + row)[0].startswith("1 added, 1 skipped (row 3: Same as row 2"))
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 1)

    def test_a_failure_in_the_transaction_adds_nothing(self):
        response = self.check(GOOD)
        with mock.patch.object(deletion, "audit_line", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.confirm(response)
        self.assertEqual(Session.objects.count(), 0)


class SafetyTests(UploadCase):
    def test_the_signed_check_cannot_be_forged_reused_across_profiles_or_left_to_expire(self):
        response = self.check(GOOD)
        token = response.context["upload"]["token"]
        url = reverse("people:sessions_upload_confirm", args=["alpha"])
        for bad in ("", "garbage", token[:-3] + "xyz"):
            self.assertIn("error", self.client.post(url, {"token": bad}).context["upload"], bad)
        other = self.client.post(reverse("people:sessions_upload_confirm", args=["beta"]), {"token": token})
        self.assertIn("different profile", other.context["upload"]["error"])
        with mock.patch.object(session_upload, "SIGNED_MAX_AGE", -1):
            self.assertIn("expired", self.client.post(url, {"token": token}).context["upload"]["error"])
        self.assertEqual(Session.objects.count(), 0)

    def test_it_is_post_only_and_csrf_protected(self):
        for name in ("sessions_upload", "sessions_upload_confirm"):
            self.assertEqual(self.client.get(reverse("people:" + name, args=["alpha"])).status_code, 405)
        strict = Client(enforce_csrf_checks=True)
        strict.force_login(self.staff)
        self.assertEqual(strict.post(reverse("people:sessions_upload", args=["alpha"]),
                                     {"file": csv_file(GOOD)}).status_code, 403)

    def test_the_owner_may_upload_and_nobody_else_may(self):
        owner = Client()
        owner.force_login(self.alpha_user)
        self.assertEqual(self.upload(GOOD, client=owner), ["3 added, 0 skipped."])
        other = Client()
        other.force_login(self.beta_user)
        response = self.check(GOOD, client=other)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.client.get(reverse("people:sessions_template", args=["alpha"])).status_code, 200)
        self.assertEqual(other.get(reverse("people:sessions_template", args=["alpha"])).status_code, 404)
        token = session_upload.sign(self.alpha, session_upload.check_file(self.alpha, "a.csv", GOOD.encode()))
        forged = other.post(reverse("people:sessions_upload_confirm", args=["alpha"]), {"token": token})
        self.assertEqual(forged.status_code, 404)
        anonymous = Client().post(reverse("people:sessions_upload", args=["alpha"]), {"file": csv_file(GOOD)})
        self.assertEqual(anonymous.status_code, 302)
        self.assertEqual(Session.objects.filter(person=self.beta).count(), 0)

    def test_the_file_is_not_kept_and_the_note_is_not_logged(self):
        spool = Path(tempfile.mkdtemp(prefix="upload-spool-"))
        self.addCleanup(shutil.rmtree, spool, ignore_errors=True)
        with override_settings(UPLOAD_SPOOL_DIR=spool):
            self.upload(HEADER + "2026-11-02,10:00,10:10,rest,1,secret-note-xyz\n")
        self.assertEqual(list(spool.iterdir()), [])
        self.assertNotIn("secret-note-xyz", (self.tmp / "audit.log").read_text(encoding="utf-8"))

    def test_one_audit_line_per_confirmed_upload_and_none_for_a_check(self):
        response = self.check(GOOD + "2026-11-02,10:00,10:05,rest,,\n")
        self.assertEqual(self.audit_lines(), [])
        self.confirm(response)
        [line] = self.audit_lines()
        self.assertEqual((line["action"], line["slug"], line["account_id"]),
                         ("upload sessions", "alpha", self.staff.pk))
        self.assertEqual((line["counts"]["sessions"], line["counts"]["skipped"]), (3, 1))
        self.assertEqual(line["backup"], "")

    def test_the_admin_page_lists_an_upload_in_the_audit_table(self):
        self.upload(GOOD)
        html = self.client.get(reverse("profiles:list")).content.decode()
        self.assertIn("Recent deletions and uploads", html)
        self.assertIn("Upload sessions", html)


class PageTests(UploadCase):
    def test_the_sessions_page_offers_the_upload_next_to_the_add_form(self):
        html = self.client.get(reverse("people:sessions", args=["alpha"])).content.decode()
        for text in ("Add a session", "Upload labelled sessions (CSV or Excel)", "Download template",
                     reverse("people:sessions_upload", args=["alpha"]), 'enctype="multipart/form-data"',
                     "csrfmiddlewaretoken"):
            self.assertIn(text, html, text)
        self.assertLess(html.index("Add a session"), html.index("Upload labelled sessions (CSV or Excel)"))

    def test_the_preview_shows_a_status_per_row_and_a_confirm_that_counts_the_ok_rows(self):
        self.upload(HEADER + "2026-11-02,10:00,10:10,rest,,\n")
        text = GOOD + "2026-11-02,11:00,10:00,rest,,\n"
        html = self.check(text).content.decode()
        self.assertIn('class="row-exists"', html)
        self.assertEqual(html.count('class="row-ok"'), 2)
        self.assertIn('class="row-error"', html)
        self.assertIn("Skipped: Already exists.", html)
        self.assertIn("<strong>Error:</strong> The end must be after the start.", html)
        self.assertIn("Add 2 sessions", html)
        self.assertIn("Nothing is saved yet", html)
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 1)     # the check stored nothing


class RefusedRowPreviewTests(UploadCase):
    def test_a_refused_row_still_shows_what_was_understood_and_the_first_reason(self):
        bad = HEADER + "2026-11-02,10:00,10:10,sleep,7,x\n"
        rows = session_upload.check_file(self.alpha, "a.csv", bad.encode())
        row = rows[0]
        self.assertEqual(row.status, "error")
        self.assertEqual(row.reason.split(":")[0], "Unknown kind 'sleep'")      # the first problem
        self.assertEqual((row.kind, row.start.hour, row.end.minute), ("sleep", 15, 10))
        html = self.check(bad).content.decode()
        self.assertIn("2026-11-02 10:00", html)                                   # the time was read
        self.assertIn("sleep", html)


class SpeedTests(UploadCase):
    def hundred_rows(self):
        lines = [HEADER.strip()]
        for i in range(100):
            day = date(2026, 11, 2) + timedelta(days=i // 20)   # not the 11-01 clock change
            minute = (i % 20) * 30
            kind = ("rest", "stress_task", "recovery", "natural_stress")[i % 4]
            lines.append("{},{:02d}:{:02d},{:02d}:{:02d},{},{},row {}".format(
                day, minute // 60, minute % 60, (minute + 10) // 60, (minute + 10) % 60,
                kind, i % 5 + 1, i))
        return "\n".join(lines) + "\n"

    def test_100_rows_are_checked_and_saved_in_seconds_with_one_grade_refresh(self):
        text = self.hundred_rows()
        started = clock.perf_counter()
        response = self.check(text)
        checked = clock.perf_counter() - started
        self.assertEqual(response.context["upload"]["counts"]["ok"], 100)
        self.score.reset_mock()
        started = clock.perf_counter()
        done = self.confirm(response)
        saved = clock.perf_counter() - started
        self.assertEqual(done.status_code, 302)
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 100)
        self.assertEqual(self.score.call_count, 1)            # once, not once per row
        self.assertLess(checked, 3)
        self.assertLess(saved, 3)

    def test_the_grade_is_refreshed_only_when_something_was_added(self):
        self.upload(GOOD)
        response = self.check(GOOD)                            # everything already exists
        self.score.reset_mock()                                # the page itself shows the grade
        self.confirm(response)
        self.assertEqual(self.score.call_count, 0)
        response = self.check(GOOD.replace("2026-11-02", "2026-11-03"))
        self.score.reset_mock()
        self.confirm(response)
        self.assertEqual(self.score.call_count, 1)

    def test_the_inserts_are_one_bulk_query_not_one_per_row(self):
        response = self.check(self.hundred_rows())
        from django.db import connection
        from django.test.utils import CaptureQueriesContext
        with CaptureQueriesContext(connection) as queries:
            self.confirm(response)
        inserts = [q for q in queries if q["sql"].startswith('INSERT INTO "people_session"')]
        self.assertEqual(len(inserts), 1)
        self.assertLess(len(queries), 12)
