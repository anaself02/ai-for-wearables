"""Uploading many labelled sessions at once, from a CSV or an Excel file.

Two steps, like the heart-rate import:

  1. CHECK reads the file, validates every row with the rules of the add form
     (people.sessions: local time to UTC with daylight-saving refusals, end after
     start, a maximum length, no overlap with the person's sessions or between
     rows; plus kind and rating) and returns one status per row: OK, ERROR with a
     reason, or EXISTS (same start, end and kind as a session already stored, or
     as an earlier row). Nothing is stored.
  2. CONFIRM saves only the OK rows, in one transaction with one bulk insert, and
     writes one audit line. Rows are validated again at that moment, against the
     database as it is then, so two uploads can never double or overlap rows.

The file is not kept. What links the two steps is the checked rows, signed with
Django's signer and carried in the confirm form, so nothing waits on the server.
The signature stops a changed form from adding rows that were never checked.

Format (first sheet of a .xlsx, or a .csv with commas or semicolons; headers are
case-insensitive and extra columns are ignored):

    date_local, start_local, end_local     HH:MM in the profile's timezone, or
    start_utc, end_utc                     ISO with Z (if both pairs are present
                                           UTC is used and the two must agree)
    kind                                   rest | stress_task | recovery | natural_stress
                                           ("Rest", "Stress task" ... also accepted)
    rating_1_5 (optional), note (optional)

Labels only grade: nothing here trains, tunes or adapts anything. The note stays
in the local database; it is never logged (the audit line holds counts only).
"""

import csv
import io
import logging
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from django.core import signing
from django.db import transaction

from . import deletion, sessions
from .models import Person, Session

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_ROWS = 1000
MAX_XLSX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
NOTE_MAX = Session._meta.get_field("note").max_length
SIGNING_SALT = "people.session_upload"
SIGNED_MAX_AGE = 3600

OK, ERROR, EXISTS = "ok", "error", "exists"

TEMPLATE_HEADER = ["date_local", "start_local", "end_local", "kind", "rating_1_5", "note"]
TEMPLATE_ROWS = [
    ["2026-11-02", "10:00", "10:10", "rest", "1", "seated, still"],
    ["2026-11-02", "10:10", "10:20", "stress_task", "4", "counting back by 13 aloud"],
]
ACCEPTED = ("columns date_local, start_local, end_local (HH:MM) or start_utc, end_utc "
            "(ISO with Z), then kind, and optionally rating_1_5 and note")


class UploadError(Exception):
    """The whole file is refused; the message is shown as is."""


class RowError(ValueError):
    """One row is refused; the message is its reason."""


@dataclass
class Row:
    number: int                 # the row's line in the file (the header is row 1)
    start: datetime = None
    end: datetime = None
    kind: str = ""
    rating: int = None
    note: str = ""
    status: str = OK
    reason: str = ""

    def to_payload(self):
        return {"n": self.number,
                "start": self.start.isoformat() if self.start else None,
                "end": self.end.isoformat() if self.end else None,
                "kind": self.kind, "rating": self.rating, "note": self.note,
                "error": self.reason if self.status == ERROR else ""}

    @classmethod
    def from_payload(cls, item):
        row = cls(number=item["n"], kind=item["kind"], rating=item["rating"],
                  note=item["note"],
                  start=datetime.fromisoformat(item["start"]) if item["start"] else None,
                  end=datetime.fromisoformat(item["end"]) if item["end"] else None)
        if item["error"]:
            row.status, row.reason = ERROR, item["error"]
        return row


# ---------------------------------------------------------------------------
# the template
# ---------------------------------------------------------------------------

def template_csv():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(TEMPLATE_HEADER)
    writer.writerows(TEMPLATE_ROWS)
    return out.getvalue()


# ---------------------------------------------------------------------------
# reading a file into raw rows
# ---------------------------------------------------------------------------

def _header_key(cell):
    key = ("" if cell is None else str(cell)).strip().lstrip("﻿").lower()
    key = key.replace(" ", "_")
    return {"rating": "rating_1_5", "rating_1-5": "rating_1_5"}.get(key, key)


def _csv_table(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")        # Excel's "CSV" on a Windows machine
    first = text.split("\n", 1)[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = next(reader, None)
    if not header:
        raise UploadError("The file is empty.")
    return header, ((n, row) for n, row in enumerate(reader, start=2))


def _xlsx_table(name, data):
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        declared = sum(info.file_size for info in archive.infolist())
        archive.close()
    except zipfile.BadZipFile:
        raise UploadError("{} is not a valid Excel (.xlsx) file.".format(name))
    if declared > MAX_XLSX_UNCOMPRESSED_BYTES:
        raise UploadError("{} is too large to read as a workbook.".format(name))
    try:
        from openpyxl import load_workbook
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        rows = list(workbook.worksheets[0].iter_rows(values_only=True))
        workbook.close()
    except Exception:
        raise UploadError("{} could not be read as an Excel (.xlsx) file.".format(name))
    if not rows:
        raise UploadError("The first sheet is empty.")
    return list(rows[0]), ((n, list(row)) for n, row in enumerate(rows[1:], start=2))


def read_table(name, data):
    """-> [(row number, {header: cell})] for the file's non-blank rows."""
    if len(data) > MAX_FILE_BYTES:
        raise UploadError("That file is larger than {} MB, which is far more than a "
                          "list of sessions.".format(MAX_FILE_BYTES // (1024 * 1024)))
    lower = (name or "").lower()
    if lower.endswith(".xlsx"):
        header, body = _xlsx_table(name, data)
    elif lower.endswith(".csv"):
        header, body = _csv_table(data)
    else:
        raise UploadError("Choose a .csv or .xlsx file.")

    keys = [_header_key(c) for c in header]
    times_ok = ({"start_utc", "end_utc"} <= set(keys)
                or {"date_local", "start_local", "end_local"} <= set(keys))
    if "kind" not in keys or not times_ok:
        raise UploadError("The first row must have {}. Download the template for an "
                          "example.".format(ACCEPTED))
    table = []
    for number, cells in body:
        record = {key: cell for key, cell in zip(keys, cells) if key}
        if all(c is None or str(c).strip() == "" for c in record.values()):
            continue
        table.append((number, record))
        if len(table) > MAX_ROWS:
            raise UploadError("More than {} rows. Split the file.".format(MAX_ROWS))
    if not table:
        raise UploadError("The file has a header but no rows.")
    return table


# ---------------------------------------------------------------------------
# one row, without the database
# ---------------------------------------------------------------------------

def _cell(record, key):
    value = record.get(key)
    if value is None:
        return ""
    return value.strip() if isinstance(value, str) else value


def _date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return date(1899, 12, 30) + timedelta(days=int(value))     # an Excel serial date
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise RowError("date_local must be YYYY-MM-DD.")


def _clock(value, label):
    if isinstance(value, datetime):
        return value.time().replace(microsecond=0)
    if isinstance(value, time):
        return value.replace(microsecond=0)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1:
        seconds = round(value * 86400)                              # an Excel time of day
        return time(seconds // 3600, seconds % 3600 // 60, seconds % 60)
    try:
        return time.fromisoformat(str(value))
    except ValueError:
        raise RowError("{} must be HH:MM.".format(label))


def _utc(value, label):
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value)
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise RowError("{} must be an ISO time ending in Z, like 2026-11-02T15:00:00Z.".format(label))
        if moment.tzinfo is None:
            raise RowError("{} needs a Z or an offset; a time without one is never guessed.".format(label))
    if moment.tzinfo is None:           # an Excel date-time cell in a column that says UTC
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _kind(value):
    key = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if key not in Session.Kind.values:
        raise RowError("Unknown kind {!r}: use rest, stress_task, recovery or natural_stress.".format(
            str(value)[:30]))
    return key


def _rating(value):
    if value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if number is None or number != int(number) or not 1 <= number <= 5:
        raise RowError("The rating must be a whole number from 1 to 5, or empty.")
    return int(number)


def _times(person, record):
    """(start, end) UTC from the row's time columns, or raise RowError."""
    s_utc, e_utc = _cell(record, "start_utc"), _cell(record, "end_utc")
    day, s_loc, e_loc = (_cell(record, "date_local"), _cell(record, "start_local"),
                         _cell(record, "end_local"))
    have_utc = s_utc != "" and e_utc != ""
    have_local = day != "" and s_loc != "" and e_loc != ""
    if not (have_utc or have_local):
        raise RowError("The row needs date_local, start_local and end_local, or "
                       "start_utc and end_utc.")
    start = end = None
    if have_utc:
        start, end = _utc(s_utc, "start_utc"), _utc(e_utc, "end_utc")
    if have_local:
        try:
            local = (sessions.local_to_utc(_date(day), _clock(s_loc, "start_local"), person.timezone),
                     sessions.local_to_utc(_date(day), _clock(e_loc, "end_local"), person.timezone))
        except sessions.SessionError as exc:
            raise RowError(str(exc))
        if have_utc and local != (start, end):
            raise RowError("start_utc and end_utc do not match date_local, start_local "
                           "and end_local in {}.".format(person.timezone))
        start, end = local
    try:
        sessions.check_times(start, end)
    except sessions.SessionError as exc:
        raise RowError(str(exc))
    return start, end


def parse_row(person, number, record):
    """A Row from one raw record: the time, kind, rating and note rules. Every field
    is read on its own, so the preview shows what was understood even in a refused
    row; the first problem found is its reason. A refused row is never stored."""
    row = Row(number=number)
    problems = []

    def attempt(read):
        try:
            return read()
        except RowError as exc:
            problems.append(str(exc))

    try:                                    # the times first: they are what a row is about
        row.start, row.end = _times(person, record)
    except RowError as exc:
        problems.append(str(exc))
        row.start = row.end = None
    row.kind = attempt(lambda: _kind(_cell(record, "kind"))) or str(_cell(record, "kind"))
    row.rating = attempt(lambda: _rating(_cell(record, "rating_1_5")))
    row.note = str(_cell(record, "note"))
    if len(row.note) > NOTE_MAX:
        problems.append("The note is longer than {} characters.".format(NOTE_MAX))
    if problems:
        row.status, row.reason = ERROR, problems[0]
    return row


# ---------------------------------------------------------------------------
# all rows, against the database
# ---------------------------------------------------------------------------

def validate(person, rows):
    """Set each row's status and reason: ERROR rows stay as they are, the rest are
    OK, EXISTS (already stored, or the same as an earlier row) or ERROR (overlap).
    One query for the person's sessions, then in memory."""
    stored = list(Session.objects.filter(person=person)
                  .values_list("start_utc", "end_utc", "kind"))
    exact = {tuple(item) for item in stored}
    spans = [(start, end, "an existing session") for start, end, _ in stored]
    seen = {}
    for row in rows:
        if row.status == ERROR:
            continue
        row.status, row.reason = OK, ""
        key = (row.start, row.end, row.kind)
        if key in exact:
            row.status, row.reason = EXISTS, "Already exists."
        elif key in seen:
            row.status, row.reason = EXISTS, "Same as row {}.".format(seen[key])
        else:
            clash = next((label for start, end, label in spans
                          if start < row.end and end > row.start), None)
            if clash:
                row.status, row.reason = ERROR, "Overlaps {}.".format(clash)
            else:
                spans.append((row.start, row.end, "row {}".format(row.number)))
                seen[key] = row.number
    return rows


def check_file(person, name, data):
    """Read and validate a file. Raises UploadError if the file as a whole is refused."""
    rows = [parse_row(person, number, record) for number, record in read_table(name, data)]
    return validate(person, rows)


def counts(rows):
    return {"ok": sum(r.status == OK for r in rows), "exists": sum(r.status == EXISTS for r in rows),
            "error": sum(r.status == ERROR for r in rows), "total": len(rows)}


# ---------------------------------------------------------------------------
# between the two steps
# ---------------------------------------------------------------------------

def sign(person, rows):
    return signing.dumps({"slug": person.slug, "rows": [r.to_payload() for r in rows]},
                         salt=SIGNING_SALT, compress=True)


def unsign(person, token):
    """The checked rows from a confirm form, or UploadError if it is not valid."""
    try:
        data = signing.loads(token or "", salt=SIGNING_SALT, max_age=SIGNED_MAX_AGE)
    except signing.BadSignature:
        raise UploadError("That check has expired or is not valid. Choose the file again.")
    if data.get("slug") != person.slug:
        raise UploadError("That check was made for a different profile. Choose the file again.")
    return [Row.from_payload(item) for item in data["rows"]]


# ---------------------------------------------------------------------------
# confirm
# ---------------------------------------------------------------------------

@dataclass
class Result:
    added: int
    skipped: list           # the Rows that were not saved

    def message(self):
        text = "{} added, {} skipped".format(self.added, len(self.skipped))
        if self.skipped:
            shown = ["row {}: {}".format(r.number, r.reason.rstrip(".")) for r in self.skipped[:8]]
            more = len(self.skipped) - len(shown)
            text += " ({}{})".format("; ".join(shown), "; and {} more".format(more) if more else "")
        return text + "."


def commit(person, actor, rows):
    """Save the OK rows in one transaction and one bulk insert. The rows are
    validated again inside it. Cached scores are refreshed once, at the end."""
    with transaction.atomic():
        Person.objects.select_for_update().get(pk=person.pk)
        validate(person, rows)
        fresh = [r for r in rows if r.status == OK]
        skipped = [r for r in rows if r.status != OK]
        Session.objects.bulk_create([
            Session(person=person, kind=r.kind, start_utc=r.start, end_utc=r.end,
                    rating=r.rating, note=r.note) for r in fresh])
        deletion.audit_line(actor, "upload sessions", person, {
            "sessions": len(fresh), "skipped": len(skipped), "readings": 0, "days": 0,
            "imports": 0})
    if fresh:
        try:
            sessions.score(person)      # once, so the next visit finds the grade cached
        except Exception:
            logger.exception("Refreshing the session grade after an upload failed")
    return Result(len(fresh), skipped)
