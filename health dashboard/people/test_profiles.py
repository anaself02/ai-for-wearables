"""Adding and deleting profiles, and deleting a profile's data.

Every test runs on the test database with synthetic people (Alpha: bpm 77,
Beta: bpm 133) and writes its backups and audit log to a temporary folder, never
to the real backups folder or log.

These are TransactionTestCases: SQLite's backup cannot run while the connection
holds an open write transaction, which a plain TestCase always does, and the
backup is part of what is tested. serialized_rollback restores the seeded
profiles (Anas, Rahil) for the tests that follow.
"""

import json
import shutil
import sqlite3
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import Client, TransactionTestCase, override_settings
from django.urls import reverse

from people import deletion, repository
from people.models import (DerivedValue, HeartRateDay, Person, ProfileClaim, Recording,
                           Session)
from people.test_views import make_person
from people.testing import make_user

DAY1, DAY2 = date(2026, 7, 15), date(2026, 7, 16)


class ProfileCase(TransactionTestCase):
    """Two people with readings, import records, a session, a cached value and a
    claim each; Alpha is linked to an account, Beta to another. The client is
    signed in as staff."""

    serialized_rollback = True

    def setUp(self):
        super().setUp()
        self.staff_user, _ = make_user("staff@example.com", staff=True)
        self.client.force_login(self.staff_user)
        self.tmp = Path(tempfile.mkdtemp(prefix="profiles-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        patcher = override_settings(PROFILE_BACKUP_DIR=self.tmp / "backups",
                                    AUDIT_LOG_PATH=self.tmp / "audit.log",
                                    UPLOAD_SPOOL_DIR=self.tmp / "spool")
        patcher.enable()
        self.addCleanup(patcher.disable)

        self.alpha = make_person("alpha", "Alpha", "Fitbit Air", [DAY1, DAY2], 77)
        self.beta = make_person("beta", "Beta", "Fitbit Charge", [DAY1, DAY2], 133)
        self.alpha_user, _ = make_user("alpha@example.com", linked_to=self.alpha)
        self.beta_user, _ = make_user("beta@example.com", linked_to=self.beta)
        for person, user in ((self.alpha, self.alpha_user), (self.beta, self.beta_user)):
            Session.objects.create(person=person, kind="rest",
                                   start_utc=datetime(2026, 7, 15, 14, tzinfo=timezone.utc),
                                   end_utc=datetime(2026, 7, 15, 15, tzinfo=timezone.utc))
            DerivedValue.objects.create(person=person, kind="summary", label="2026-07-15",
                                        key="k", value="1")
            ProfileClaim.objects.create(person=person, user=user,
                                        status=ProfileClaim.Status.APPROVED)
        self.beta_before = self.snapshot(self.beta)

    def snapshot(self, person):
        return {
            "days": list(HeartRateDay.objects.filter(person=person)
                         .values_list("utc_date", "n", "offsets", "bpm_x10")),
            "recordings": Recording.objects.filter(person=person).count(),
            "sessions": Session.objects.filter(person=person).count(),
            "cached": DerivedValue.objects.filter(person=person).count(),
            "claims": ProfileClaim.objects.filter(person=person).count(),
            "owner": Person.objects.get(pk=person.pk).owner_id,
        }

    def assert_beta_untouched(self):
        self.assertEqual(self.snapshot(self.beta), self.beta_before)

    def backups(self):
        folder = self.tmp / "backups"
        return sorted(folder.glob("*.sqlite3")) if folder.exists() else []

    def audit_lines(self):
        path = self.tmp / "audit.log"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def messages_of(self, response):
        return [str(m) for m in response.context["messages"]]


# ---------------------------------------------------------------------------
# adding
# ---------------------------------------------------------------------------

class AddProfileTests(ProfileCase):
    url = reverse("profiles:list")

    def test_add_a_profile_and_it_appears_on_the_home_page(self):
        response = self.client.post(self.url, {
            "display_name": "Gamma Person", "slug": "gamma", "adapter_key": "fitbit-takeout",
            "device_label": "Fitbit Sense"}, follow=True)
        gamma = Person.objects.get(slug="gamma")
        self.assertEqual((gamma.display_name, gamma.device_label, gamma.adapter_key),
                         ("Gamma Person", "Fitbit Sense", "fitbit-takeout"))
        self.assertIsNone(gamma.owner_id)
        self.assertTrue(any("Added Gamma Person" in m for m in self.messages_of(response)))
        home = self.client.get(reverse("people:home"))
        self.assertContains(home, "Gamma Person")
        self.assertContains(home, reverse("people:person", args=["gamma"]))

    def test_an_empty_slug_is_made_from_the_name(self):
        self.client.post(self.url, {"display_name": "Zoë Ann", "slug": "",
                                    "adapter_key": "fitbit-takeout", "device_label": "Fitbit Air"})
        self.assertTrue(Person.objects.filter(slug="zoe-ann", display_name="Zoë Ann").exists())

    def test_the_form_offers_the_existing_readers_with_fitbit_by_default(self):
        html = self.client.get(self.url).content.decode()
        self.assertRegex(html, r'<option value="fitbit-takeout" selected>')
        self.assertIn('<option value="emotibit">', html)
        self.assertIn('id="id_slug"', html)

    def test_a_name_already_used_is_refused_ignoring_case(self):
        response = self.client.post(self.url, {"display_name": "alpha", "slug": "alpha-2",
                                               "adapter_key": "fitbit-takeout",
                                               "device_label": "Fitbit Air"})
        self.assertContains(response, "A profile named alpha already exists.")
        self.assertFalse(Person.objects.filter(slug="alpha-2").exists())

    def test_a_slug_already_used_is_refused(self):
        response = self.client.post(self.url, {"display_name": "Another", "slug": "beta",
                                               "adapter_key": "fitbit-takeout",
                                               "device_label": "Fitbit Air"})
        self.assertContains(response, "The slug beta is already used.")
        self.assertFalse(Person.objects.filter(display_name="Another").exists())

    def test_an_unknown_reader_is_refused(self):
        response = self.client.post(self.url, {"display_name": "Delta", "slug": "delta",
                                               "adapter_key": "garmin", "device_label": "x"})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(Person.objects.filter(slug="delta").exists())

    def test_the_stock_admin_no_longer_adds_or_deletes_profiles(self):
        superuser, _ = make_user("boss@example.com", superuser=True)
        self.client.force_login(superuser)
        self.assertEqual(self.client.get(reverse("admin:people_person_add")).status_code, 403)
        index = self.client.get(reverse("admin:index"))
        self.assertContains(index, reverse("profiles:list"))


# ---------------------------------------------------------------------------
# deleting a profile
# ---------------------------------------------------------------------------

class DeleteProfileTests(ProfileCase):
    def url(self, slug="alpha"):
        return reverse("profiles:delete", args=[slug])

    def test_the_confirmation_page_lists_the_counts_and_asks_for_the_name(self):
        html = self.client.get(self.url()).content.decode()
        counts = deletion.counts_for_person(self.alpha, include_links=True)
        self.assertEqual((counts.readings, counts.days, counts.sessions, counts.imports,
                          counts.claims, counts.linked), (57600, 3, 1, 2, 1, 1))
        for text in ("57,600", "Local days with readings", "Labelled sessions",
                     "Import records", 'name="confirm_name"', "Type <strong",
                     "csrfmiddlewaretoken", 'method="post"', str(self.tmp / "backups")):
            self.assertIn(text, html, text)
        self.assertTrue(Person.objects.filter(slug="alpha").exists())     # a GET deletes nothing
        self.assertEqual(self.backups(), [])

    def test_deleting_removes_the_profile_and_all_its_data_and_nothing_of_others(self):
        response = self.client.post(self.url(), {"confirm_name": "Alpha"}, follow=True)
        self.assertFalse(Person.objects.filter(slug="alpha").exists())
        for model in (HeartRateDay, Recording, Session, DerivedValue, ProfileClaim):
            self.assertFalse(model.objects.filter(person_id=self.alpha.pk).exists(), model)
        self.assert_beta_untouched()
        # The account is kept; only its link went with the profile.
        account = get_user_model().objects.get(pk=self.alpha_user.pk)
        self.assertIsNone(getattr(account, "person", None))
        message = " ".join(self.messages_of(response))
        self.assertIn("Deleted the profile Alpha", message)
        self.assertIn(str(self.backups()[0]), message)

    def test_a_wrong_name_is_refused_and_nothing_is_deleted_or_backed_up(self):
        for typed in ("", "alpha", "Beta", "Alph"):
            response = self.client.post(self.url(), {"confirm_name": typed})
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, "The name typed does not match Alpha.")
        self.assertEqual(self.snapshot(self.alpha)["days"].__len__(), 2)
        self.assertEqual(self.backups(), [])
        self.assertEqual(self.audit_lines(), [])

    def test_the_backup_is_written_before_the_delete_and_holds_the_data(self):
        seen = []
        real = deletion._delete_data

        def spy(person):
            seen.append([p.name for p in self.backups()])
            return real(person)

        with mock.patch.object(deletion, "_delete_data", spy):
            self.client.post(self.url(), {"confirm_name": "Alpha"})
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), 1)
        self.assertRegex(seen[0][0], r"^db-pre-delete-alpha-\d{8}-\d{6}\.sqlite3$")
        copy = sqlite3.connect(str(self.backups()[0]))
        try:
            n = copy.execute("SELECT SUM(n) FROM people_heartrateday WHERE person_id = ?",
                             [self.alpha.pk]).fetchone()[0]
        finally:
            copy.close()
        self.assertEqual(n, 57600)

    def test_a_failed_backup_deletes_nothing(self):
        with mock.patch.object(deletion.sqlite3, "connect", side_effect=sqlite3.OperationalError):
            response = self.client.post(self.url(), {"confirm_name": "Alpha"})
        self.assertContains(response, "could not be backed up")
        self.assertTrue(Person.objects.filter(slug="alpha").exists())

    def test_a_backup_inside_a_transaction_is_refused_rather_than_left_to_hang(self):
        from django.db import transaction
        with transaction.atomic():
            with self.assertRaisesMessage(deletion.DeleteError, "inside a transaction"):
                deletion.backup_database(self.alpha)

    def test_a_failure_inside_the_transaction_deletes_nothing(self):
        before = self.snapshot(self.alpha)
        with mock.patch.object(deletion, "_audit", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.client.post(self.url(), {"confirm_name": "Alpha"})
        self.assertEqual(self.snapshot(self.alpha), before)

    def test_the_delete_is_audited_and_shown_on_the_admin_page(self):
        self.client.post(self.url(), {"confirm_name": "Alpha"})
        [line] = self.audit_lines()
        self.assertEqual((line["action"], line["profile"], line["account_id"]),
                         ("delete profile", "Alpha", self.staff_user.pk))
        self.assertEqual(line["counts"]["readings"], 57600)
        self.assertNotIn("@", json.dumps(line))          # never an email in a log
        html = self.client.get(reverse("profiles:list")).content.decode()
        self.assertIn("Recent deletions", html)
        self.assertIn("staff@example.com", html)
        self.assertIn(Path(line["backup"]).name, html)

    def test_a_get_or_a_post_without_csrf_deletes_nothing(self):
        strict = Client(enforce_csrf_checks=True)
        strict.force_login(self.staff_user)
        self.assertEqual(strict.post(self.url(), {"confirm_name": "Alpha"}).status_code, 403)
        self.client.get(self.url() + "?confirm_name=Alpha")
        self.assertTrue(Person.objects.filter(slug="alpha").exists())

    def test_non_staff_cannot_open_or_post_the_profile_page_or_delete(self):
        for user in (self.alpha_user, self.beta_user):
            client = Client()
            client.force_login(user)
            self.assertEqual(client.get(reverse("profiles:list")).status_code, 404)
            self.assertEqual(client.get(self.url()).status_code, 404)
            self.assertEqual(client.post(self.url(), {"confirm_name": "Alpha"}).status_code, 404)
            self.assertEqual(client.post(reverse("profiles:list"), {
                "display_name": "Sneaky", "slug": "sneaky", "adapter_key": "fitbit-takeout",
                "device_label": "x"}).status_code, 404)
        self.assertTrue(Person.objects.filter(slug="alpha").exists())
        self.assertFalse(Person.objects.filter(slug="sneaky").exists())


# ---------------------------------------------------------------------------
# deleting a profile's data
# ---------------------------------------------------------------------------

class DeleteAllDataTests(ProfileCase):
    def url(self, slug="alpha"):
        return reverse("people:delete_all_data", args=[slug])

    def test_the_import_page_offers_both_deletes(self):
        html = self.client.get(reverse("people:import_data", args=["alpha"])).content.decode()
        self.assertIn(self.url(), html)
        self.assertIn(reverse("people:delete_day", args=["alpha", DAY1]), html)
        self.assertIn("Delete all data for this profile", html)

    def test_deleting_all_data_keeps_the_profile_and_its_link(self):
        response = self.client.post(self.url(), {"confirm_name": "Alpha"}, follow=True)
        alpha = Person.objects.get(slug="alpha")
        self.assertEqual(alpha.owner_id, self.alpha_user.pk)
        self.assertEqual(ProfileClaim.objects.filter(person=alpha).count(), 1)
        for model in (HeartRateDay, Recording, Session, DerivedValue):
            self.assertFalse(model.objects.filter(person=alpha).exists(), model)
        self.assert_beta_untouched()
        self.assertEqual(len(self.backups()), 1)
        self.assertIn(str(self.backups()[0]), " ".join(self.messages_of(response)))
        self.assertEqual(self.audit_lines()[0]["action"], "delete all data")
        # The same files can be imported again, since their records are gone.
        self.assertContains(self.client.get(reverse("people:person", args=["alpha"])),
                            "No data uploaded yet.")

    def test_the_owner_may_delete_their_own_data(self):
        client = Client()
        client.force_login(self.alpha_user)
        self.assertEqual(client.get(self.url()).status_code, 200)
        client.post(self.url(), {"confirm_name": "Alpha"})
        self.assertFalse(HeartRateDay.objects.filter(person=self.alpha).exists())

    def test_another_account_cannot_delete_this_persons_data(self):
        client = Client()
        client.force_login(self.beta_user)
        self.assertEqual(client.get(self.url()).status_code, 404)
        self.assertEqual(client.post(self.url(), {"confirm_name": "Alpha"}).status_code, 404)
        self.assertEqual(client.post(reverse("people:delete_day", args=["alpha", DAY1]),
                                     {"confirm_name": "Alpha"}).status_code, 404)
        self.assertEqual(HeartRateDay.objects.filter(person=self.alpha).count(), 2)
        self.assertEqual(self.backups(), [])

    def test_a_wrong_name_is_refused(self):
        response = self.client.post(self.url(), {"confirm_name": "Beta"})
        self.assertContains(response, "The name typed does not match Alpha.")
        self.assertEqual(HeartRateDay.objects.filter(person=self.alpha).count(), 2)


class DeleteOneDayTests(ProfileCase):
    def url(self, day=DAY1, slug="alpha"):
        return reverse("people:delete_day", args=[slug, day])

    def test_the_confirmation_counts_only_that_local_day(self):
        html = self.client.get(self.url()).content.decode()
        self.assertIn("28,800", html)                       # 24 h at 3 s, in Toronto
        self.assertIn("1 labelled session(s) that overlap this day", html)

    def test_deleting_one_day_removes_only_that_day(self):
        before = {d: len(repository.local_day_readings(self.alpha, d)[0])
                  for d in (date(2026, 7, 14), DAY1, DAY2)}
        self.assertEqual(before, {date(2026, 7, 14): 4800, DAY1: 28800, DAY2: 24000})
        self.client.post(self.url(), {"confirm_name": "Alpha"})
        after = {d: len(repository.local_day_readings(self.alpha, d)[0]) for d in before}
        self.assertEqual(after, {date(2026, 7, 14): 4800, DAY1: 0, DAY2: 24000})
        # Both UTC rows survive, cut and re-summarised; the session is kept.
        rows = {r.utc_date: r for r in HeartRateDay.objects.filter(person=self.alpha)}
        self.assertEqual((rows[DAY1].n, rows[DAY2].n), (4800, 24000))
        self.assertEqual(rows[DAY1].sources, {"Fitbit Air": 4800})
        self.assertEqual(rows[DAY2].first_utc, datetime(2026, 7, 16, 4, tzinfo=timezone.utc))
        self.assertEqual(Session.objects.filter(person=self.alpha).count(), 1)
        # The import records that overlapped the day are gone, so the files can be loaded again.
        self.assertEqual(Recording.objects.filter(person=self.alpha).count(), 0)
        self.assert_beta_untouched()
        self.assertEqual(len(self.backups()), 1)
        [line] = self.audit_lines()
        self.assertEqual((line["action"], line["day"], line["counts"]["readings"]),
                         ("delete one day", "2026-07-15", 28800))

    def test_a_day_held_in_one_utc_row_deletes_the_row(self):
        self.client.post(self.url(day=date(2026, 7, 14)), {"confirm_name": "Alpha"})
        self.assertEqual(len(repository.local_day_readings(self.alpha, date(2026, 7, 14))[0]), 0)
        self.assertEqual(HeartRateDay.objects.get(person=self.alpha, utc_date=DAY1).n, 24000)

    def test_a_day_without_readings_is_a_404_and_cannot_be_deleted(self):
        self.assertEqual(self.client.get(self.url(day=date(2026, 1, 1))).status_code, 404)
        response = self.client.post(self.url(day=date(2026, 1, 1)), {"confirm_name": "Alpha"})
        self.assertContains(response, "has no readings on 2026-01-01")
        self.assertEqual(self.backups(), [])

    def test_a_wrong_name_is_refused(self):
        response = self.client.post(self.url(), {"confirm_name": "ALPHA"})
        self.assertContains(response, "The name typed does not match Alpha.")
        self.assertEqual(len(repository.local_day_readings(self.alpha, DAY1)[0]), 28800)


class CachedResultsTests(ProfileCase):
    def test_deleting_a_day_or_all_data_clears_the_persons_cached_results_only(self):
        self.client.post(reverse("people:delete_day", args=["alpha", DAY1]),
                         {"confirm_name": "Alpha"})
        self.assertFalse(DerivedValue.objects.filter(person=self.alpha).exists())
        DerivedValue.objects.create(person=self.alpha, kind="summary", label="x", key="k",
                                    value="1")
        self.client.post(reverse("people:delete_all_data", args=["alpha"]),
                         {"confirm_name": "Alpha"})
        self.assertFalse(DerivedValue.objects.filter(person=self.alpha).exists())
        self.assert_beta_untouched()

    def test_values_cached_by_a_page_visit_are_gone_and_recomputed_after_the_delete(self):
        overview = reverse("people:person", args=["alpha"])
        self.client.get(overview)                    # fills the per-day summary cache
        cached = DerivedValue.objects.filter(person=self.alpha, label=DAY1.isoformat())
        self.assertTrue(cached.exclude(kind="summary", key="k").exists())
        self.client.post(reverse("people:delete_day", args=["alpha", DAY1]),
                         {"confirm_name": "Alpha"})
        self.assertFalse(DerivedValue.objects.filter(person=self.alpha).exists())
        html = self.client.get(overview).content.decode()
        self.assertNotIn(reverse("people:heart_rate_day", args=["alpha", DAY1]), html)
        self.assertIn(reverse("people:heart_rate_day", args=["alpha", DAY2]), html)
        self.assertIsNone(repository.summarise_local_day(self.alpha, DAY1))
        raw = self.client.get(reverse("people:raw_index", args=["alpha"])).content.decode()
        self.assertNotIn(reverse("people:raw_day", args=["alpha", DAY1]), raw)
