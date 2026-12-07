"""Values computed from stored readings, computed once and reused.

Pages used to recompute everything on every visit: every local day's windows to
list the scorable days, the four models' predictions for the chosen day, the
session grading, and the daily summaries behind Overview and Raw rows. With
about three million readings that is seconds per tab. This module keeps each
result in `DerivedValue` under a key that changes whenever anything it depends
on changes, so a cached value is always the value a fresh computation would give:

  readings  - sha256 of each UTC day's packed readings (offsets and bpm bytes)
              and its source names, for every UTC day the value reads;
  person    - the person's id and timezone (local days are cut in it);
  rules     - every upper-case constant of health.arousal and people.sessions
              (window, step, minimum samples, complete-day hours, OOD flag...);
  code      - sha256 of the source files that compute the values;
  models    - for model output, sha256 of the verified model card, which holds
              each frozen file's sha256 (health.final_models.cache_fingerprint).

Nothing is computed differently: the value stored is the one the original code
returned, written as JSON (floats round-trip exactly) with tags for dates,
datetimes, tuples and the two result dataclasses. people/test_derived.py checks
cached against fresh, and that a change of readings or models recomputes.
"""

import dataclasses
import hashlib
import json
import logging
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from django.db import IntegrityError, transaction

from .models import DerivedValue, HeartRateDay

logger = logging.getLogger(__name__)

VERSION = 1
#: Source files whose code shapes a cached value. Editing any of them changes
#: every key, so nothing computed by older code is ever served.
CODE_FILES = ["health/arousal.py", "health/final_models.py", "people/repository.py",
              "people/sessions.py", "people/derived.py", "people/models.py"]


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def code_fingerprint():
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode())
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def rules():
    """Every upper-case scalar constant of the scoring modules, read at call time
    (so a test that patches one gets a different key)."""
    from health import arousal

    from . import sessions

    out = {}
    for module in (arousal, sessions):
        for name, value in vars(module).items():
            if name.isupper() and isinstance(value, (bool, int, float, str)):
                out["{}.{}".format(module.__name__, name)] = value
    return out


def utc_digests(person, utc_dates):
    """{utc_date: sha256 of that day's packed readings and sources} (one query)."""
    out = {}
    rows = HeartRateDay.objects.filter(person=person, utc_date__in=sorted(set(utc_dates)))
    for day, offsets, bpm, sources in rows.values_list("utc_date", "offsets", "bpm_x10", "sources"):
        digest = hashlib.sha256()
        digest.update(bytes(offsets))
        digest.update(b"|")
        digest.update(bytes(bpm))
        digest.update(b"|")
        digest.update(json.dumps(sources, sort_keys=True).encode())
        out[day] = digest.hexdigest()
    return out


def make_key(person, kind, label, utc_dates, digests, extra=None):
    payload = [VERSION, code_fingerprint(), rules(), kind, person.pk, person.timezone, label,
               [[d.isoformat(), digests.get(d)] for d in sorted(set(utc_dates))], extra]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# exact JSON
# ---------------------------------------------------------------------------

def _dataclasses():
    from health.arousal import Assessment

    from .sessions import SessionScore

    return {"Assessment": Assessment, "SessionScore": SessionScore}


def _tag(value):
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        if type(value) not in (bool, int, float, str, type(None)):
            raise TypeError("Not a plain scalar: {!r}".format(type(value)))
        return value
    if isinstance(value, datetime):
        tz = value.tzinfo
        if tz is timezone.utc:
            name = "UTC!"
        elif isinstance(tz, ZoneInfo):
            name = tz.key
        else:
            raise TypeError("Unsupported tzinfo: {!r}".format(tz))
        return {"__dt__": value.isoformat(), "tz": name}
    if isinstance(value, date):
        return {"__date__": value.isoformat()}
    if isinstance(value, tuple):
        return {"__tuple__": [_tag(v) for v in value]}
    if isinstance(value, list):
        return [_tag(v) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Only string keys are stored")
        if any(k.startswith("__") for k in value):
            raise TypeError("Reserved key")
        return {k: _tag(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and type(value).__name__ in _dataclasses():
        return {"__dc__": type(value).__name__,
                "fields": {f.name: _tag(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    raise TypeError("Cannot store {!r}".format(type(value)))


def _untag(value):
    if isinstance(value, list):
        return [_untag(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__dt__" in value:
        moment = datetime.fromisoformat(value["__dt__"])
        return moment.astimezone(timezone.utc if value["tz"] == "UTC!" else ZoneInfo(value["tz"]))
    if "__date__" in value:
        return date.fromisoformat(value["__date__"])
    if "__tuple__" in value:
        return tuple(_untag(v) for v in value["__tuple__"])
    if "__dc__" in value:
        cls = _dataclasses()[value["__dc__"]]
        return cls(**{k: _untag(v) for k, v in value["fields"].items()})
    return {k: _untag(v) for k, v in value.items()}


def encode(value):
    return json.dumps(_tag(value), separators=(",", ":"))


def decode(text):
    return _untag(json.loads(text))


# ---------------------------------------------------------------------------
# get or compute
# ---------------------------------------------------------------------------

def _store(person, kind, label, key, value):
    try:
        text = encode(value)
    except TypeError:
        logger.exception("Not caching %s %s: value cannot be stored exactly", kind, label)
        return
    try:
        with transaction.atomic():
            DerivedValue.objects.update_or_create(
                person=person, kind=kind, label=label, defaults={"key": key, "value": text})
    except IntegrityError:          # another request stored it first; theirs is equal
        pass


def cached(person, kind, label, key, compute):
    """The stored value for (person, kind, label) if its key matches, else
    compute() -> (value, keep), store it when keep, and return it."""
    row = DerivedValue.objects.filter(person=person, kind=kind, label=label).values_list(
        "key", "value").first()
    if row and row[0] == key:
        return decode(row[1])
    value, keep = compute()
    if keep:
        _store(person, kind, label, key, value)
    return value


def per_local_day(person, kind, days, compute, extra=None):
    """[value for each local day in `days`], each cached under its own day.

    compute(day) -> value. Two queries when everything is cached: the digests of
    the UTC days involved, and the stored rows of this kind.
    """
    from . import repository

    utc = {day: repository.utc_dates_for(day, person.timezone) for day in days}
    digests = utc_digests(person, [d for dates in utc.values() for d in dates])
    stored = dict((label, (key, value)) for label, key, value in
                  DerivedValue.objects.filter(person=person, kind=kind)
                  .values_list("label", "key", "value"))
    out = []
    with transaction.atomic():      # one commit for all the days filled on this visit
        for day in days:
            label = day.isoformat()
            key = make_key(person, kind, label, utc[day], digests, extra)
            hit = stored.get(label)
            if hit and hit[0] == key:
                out.append(decode(hit[1]))
                continue
            value = compute(day)
            _store(person, kind, label, key, value)
            out.append(value)
    return out
