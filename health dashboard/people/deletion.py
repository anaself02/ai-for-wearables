"""Deleting a profile, all of a profile's data, or one local day of it.

Three deletes, one set of rules, because each one destroys readings that exist
nowhere else once the uploaded files are gone:

  * the caller shows exactly what will go (`counts_for_*`) and has the person's
    name typed back before calling a delete here;
  * the database is copied first (`backup_database`), with SQLite's own backup
    API so the copy is consistent even while the server runs; if the copy fails,
    nothing is deleted;
  * every row goes in one transaction, so a failure part-way deletes nothing;
  * a line is appended to the audit log (who, when, what, counts) inside that
    transaction, so a delete that cannot be recorded does not happen either.

The audit log names the account by its id, never by its email: emails are never
written to a log (docs/ETHICS_AND_PRIVACY.md). The admin page looks the email up
when it shows the entries, for staff only.

Deleting a profile keeps the accounts: `Person.owner` is on the profile, so the
link goes with it, and the claims go by cascade. Cached values (`DerivedValue`)
for the person are always deleted: they are keyed by the readings and would be
recomputed anyway, but a delete should leave nothing computed from data that is
gone.
"""

import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from django.conf import settings
from django.db import connection, transaction
from django.db.models import Sum

from . import ingest, repository, spool
from .models import DerivedValue, HeartRateDay, Person, ProfileClaim, Recording, Session

#: How many audit lines the admin page shows.
AUDIT_SHOWN = 10


class DeleteError(Exception):
    """A delete was refused; nothing was changed. The message is shown as is."""


@dataclass
class Counts:
    readings: int = 0
    days: int = 0           # local days with data (whole profile), or 1 (one day)
    sessions: int = 0
    imports: int = 0
    cached: int = 0
    claims: int = 0
    linked: int = 0         # 1 if an account is linked to the profile


# ---------------------------------------------------------------------------
# what will be deleted
# ---------------------------------------------------------------------------

def counts_for_person(person, include_links):
    """Everything belonging to `person`; links and claims only for a profile delete."""
    repository.require_person(person)
    counts = Counts(
        readings=person.heart_rate_days.aggregate(n=Sum("n"))["n"] or 0,
        days=len(repository.local_dates_with_data(person)),
        sessions=person.sessions.count(),
        imports=person.recordings.count(),
        cached=person.derived_values.count(),
    )
    if include_links:
        counts.claims = person.claims.count()
        counts.linked = 1 if person.owner_id else 0
    return counts


def _day_span(person, day):
    """(start, end) aware UTC datetimes of one local day in the person's zone."""
    start, end = repository.local_day_bounds(day, person.timezone)
    return (datetime.fromtimestamp(start, timezone.utc),
            datetime.fromtimestamp(end, timezone.utc))


def _overlapping_imports(person, day):
    start, end = _day_span(person, day)
    return person.recordings.filter(first_utc__lt=end, last_utc__gte=start)


def _overlapping_sessions(person, day):
    start, end = _day_span(person, day)
    return person.sessions.filter(start_utc__lt=end, end_utc__gt=start)


def counts_for_day(person, day):
    """The readings of one local day, the import records that overlap it, and the
    sessions that overlap it (shown, but kept: see delete_local_day).

    -> (Counts, number of overlapping sessions, which are kept).
    """
    epochs, _ = repository.local_day_readings(person, day)
    counts = Counts(readings=int(len(epochs)), days=1 if len(epochs) else 0,
                    imports=_overlapping_imports(person, day).count(),
                    cached=person.derived_values.count())
    return counts, _overlapping_sessions(person, day).count()


# ---------------------------------------------------------------------------
# backup
# ---------------------------------------------------------------------------

def backup_database(person):
    """Copy the whole database to PROFILE_BACKUP_DIR; return the copy's path.

    Uses sqlite3's online backup, which copies a consistent snapshot through the
    open connection, instead of copying the file, which could catch it mid-write.
    Raises DeleteError if no copy could be made.
    """
    if connection.vendor != "sqlite":
        raise DeleteError("Backups are only implemented for SQLite; nothing was deleted.")
    if connection.in_atomic_block:
        # SQLite's backup waits for the source's own write lock, which an open
        # transaction never releases: it would hang, not fail. Requests run in
        # autocommit (no ATOMIC_REQUESTS), so this only guards against misuse.
        raise DeleteError("The database cannot be backed up inside a transaction; "
                          "nothing was deleted.")
    folder = Path(settings.PROFILE_BACKUP_DIR)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "db-pre-delete-{}-{}.sqlite3".format(person.slug, stamp)
        suffix = 1
        while target.exists():          # two deletes in the same second
            suffix += 1
            target = folder / "db-pre-delete-{}-{}-{}.sqlite3".format(person.slug, stamp, suffix)
        connection.ensure_connection()
        copy = sqlite3.connect(str(target))
        try:
            connection.connection.backup(copy)
        finally:
            copy.close()
    except (OSError, sqlite3.Error) as exc:
        raise DeleteError("The database could not be backed up ({}); nothing was "
                          "deleted.".format(exc.__class__.__name__))
    return target


# ---------------------------------------------------------------------------
# audit log
# ---------------------------------------------------------------------------

def _audit(actor, action, person, counts, backup, day=None):
    audit_line(actor, action, person, asdict(counts), backup, day)


def audit_line(actor, action, person, counts, backup="", day=None):
    """Append one JSON line to the audit log. `counts` is a plain dict. Also used
    by the session upload (people/session_upload.py), which has no backup."""
    entry = {
        "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "account_id": actor.pk,
        "action": action,
        "profile": person.display_name,
        "slug": person.slug,
        "day": day.isoformat() if day else None,
        "counts": counts,
        "backup": str(backup),
    }
    path = Path(settings.AUDIT_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def recent_audit(limit=AUDIT_SHOWN):
    """The newest `limit` audit entries, newest first. Unreadable lines are skipped."""
    path = Path(settings.AUDIT_LOG_PATH)
    if not path.exists():
        return []
    entries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    return list(reversed(entries[-limit:]))


# ---------------------------------------------------------------------------
# the deletes
# ---------------------------------------------------------------------------

def confirm_name(person, typed):
    """Refuse unless the person's name was typed back exactly (outer spaces ignored)."""
    if (typed or "").strip() != person.display_name:
        raise DeleteError("The name typed does not match {}. Nothing was "
                          "deleted.".format(person.display_name))


def _discard_parked_imports(person):
    """Readings parked for a Confirm click must not land after the delete."""
    root = str(settings.UPLOAD_SPOOL_DIR)
    if not os.path.isdir(root):
        return
    for token in os.listdir(root):
        spool.discard(person, token)


def _delete_data(person):
    """Every row of data for `person`; not the profile, its links or claims."""
    HeartRateDay.objects.filter(person=person).delete()
    Recording.objects.filter(person=person).delete()
    Session.objects.filter(person=person).delete()
    DerivedValue.objects.filter(person=person).delete()


def delete_profile(person, actor, typed):
    """Delete the profile and everything that belongs to it. Accounts are kept.

    -> (Counts, backup path).
    """
    confirm_name(person, typed)
    counts = counts_for_person(person, include_links=True)
    backup = backup_database(person)
    with transaction.atomic():
        person = Person.objects.select_for_update().get(pk=person.pk)
        _delete_data(person)
        ProfileClaim.objects.filter(person=person).delete()
        person.delete()     # Person.owner is on this row: the account itself stays
        _audit(actor, "delete profile", person, counts, backup)
    _discard_parked_imports(person)
    return counts, backup


def delete_all_data(person, actor, typed):
    """Delete readings, import records, sessions and cached values; keep the
    profile and its account link. -> (Counts, backup path)."""
    confirm_name(person, typed)
    counts = counts_for_person(person, include_links=False)
    backup = backup_database(person)
    with transaction.atomic():
        person = Person.objects.select_for_update().get(pk=person.pk)
        _delete_data(person)
        _audit(actor, "delete all data", person, counts, backup)
    _discard_parked_imports(person)
    return counts, backup


def _rescale_sources(sources, kept):
    """Per-source counts for a UTC day after some of its readings were removed.

    Readings are stored without a per-reading source, so with one source the count
    is exact; with several it is shared out in the old proportions (largest
    remainder). Only the names are shown anywhere, never these counts.
    """
    if not sources:
        return {}
    if len(sources) == 1:
        return {name: kept for name in sources}
    total = sum(sources.values()) or 1
    shares = {name: count * kept / total for name, count in sources.items()}
    out = {name: int(share) for name, share in shares.items()}
    for name in sorted(shares, key=lambda n: shares[n] - out[n], reverse=True)[:kept - sum(out.values())]:
        out[name] += 1
    return {name: count for name, count in out.items() if count}


def delete_local_day(person, day, actor, typed):
    """Delete the readings of one LOCAL day (in the person's timezone).

    Readings are stored per UTC day, so the one or two UTC rows a local day touches
    are cut, re-packed and their statistics recomputed; a row left empty is
    deleted. Import records that overlap the day are deleted too, so the same file
    can be imported again (its readings on neighbouring days are merged by
    timestamp and never doubled). Sessions are labels typed by hand, not imported
    data, so they are kept. -> (Counts, backup path).
    """
    confirm_name(person, typed)
    counts, _ = counts_for_day(person, day)
    if not counts.readings:
        raise DeleteError("{} has no readings on {}. Nothing was deleted.".format(
            person.display_name, day.isoformat()))
    backup = backup_database(person)
    start, end = repository.local_day_bounds(day, person.timezone)
    with transaction.atomic():
        person = Person.objects.select_for_update().get(pk=person.pk)
        rows = HeartRateDay.objects.filter(
            person=person, utc_date__in=repository.utc_dates_for(day, person.timezone))
        for row in rows:
            epochs, bpm = row.unpack()
            keep = (epochs < start) | (epochs >= end)
            if keep.all():
                continue
            if not keep.any():
                row.delete()
                continue
            epochs, bpm = epochs[keep], bpm[keep]
            offsets, packed = HeartRateDay.pack(epochs, bpm)
            for field, value in ingest.day_stats(epochs, bpm).items():
                setattr(row, field, value)
            row.offsets, row.bpm_x10 = offsets, packed
            row.sources = _rescale_sources(row.sources, int(np.count_nonzero(keep)))
            row.save()
        _overlapping_imports(person, day).delete()
        DerivedValue.objects.filter(person=person).delete()
        _audit(actor, "delete one day", person, counts, backup, day=day)
    return counts, backup
