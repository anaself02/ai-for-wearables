"""Who the data belongs to, and the heart-rate readings loaded for them.

This is a two-person course project. Each person collects data only on
themselves, with their own device, and the two are never pooled: the devices
differ, and that difference is a confound the app keeps visible. Every reading
therefore hangs off exactly one `Person`, and nothing in the app reads a
reading without naming whose it is.

There is no login. The app is local-only, so a `Person` is a label for a
dataset, not an account.
"""

import numpy as np
from django.conf import settings
from django.db import models
from django.db.models import Max, Min, Q

#: Readings are stored one UTC day at a time, the way the source files are cut.
#: Re-importing a day is then a plain replace-or-merge, never a duplicate, and a
#: local day is assembled at read time from the one or two UTC days it touches.
SECONDS_PER_DAY = 86400

#: bpm is stored as an unsigned 16-bit integer in tenths of a bpm, so a device
#: that reports 71.5 and one that reports 71 are both held exactly.
BPM_SCALE = 10


class Person(models.Model):
    """One participant and the device they collect with."""

    class Adapter(models.TextChoices):
        FITBIT_TAKEOUT = "fitbit-takeout", "Fitbit / Google Takeout heart_rate CSV"
        EMOTIBIT = "emotibit", "EmotiBit export (parser not implemented)"

    slug = models.SlugField(unique=True)
    display_name = models.CharField(max_length=60)
    device_label = models.CharField(
        max_length=80,
        help_text="The device this person collects with, shown on every page.",
    )
    adapter_key = models.CharField(max_length=32, choices=Adapter.choices)
    timezone = models.CharField(
        max_length=64,
        default="America/Toronto",
        help_text="IANA zone used to cut local days. Files are in UTC.",
    )
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    owner = models.OneToOneField(
        settings.AUTH_USER_MODEL, null=True, blank=True,
        on_delete=models.SET_NULL, related_name="person",
        help_text="The account linked to this profile. One account per profile "
                  "and one profile per account; set only by an administrator.")

    class Meta:
        ordering = ["display_name"]
        verbose_name_plural = "people"

    def __str__(self):
        return "{} ({})".format(self.display_name, self.device_label)

    @property
    def has_data(self):
        return self.heart_rate_days.exists()

    @property
    def status(self):
        return "data loaded" if self.has_data else "awaiting data"

    def utc_range(self):
        """(first, last) reading time as aware UTC datetimes, or None."""
        agg = self.heart_rate_days.aggregate(first=Min("first_utc"),
                                             last=Max("last_utc"))
        if agg["first"] is None:
            return None
        return agg["first"], agg["last"]

    def local_range(self):
        """(first, last) as dates in this person's own timezone, or None."""
        from zoneinfo import ZoneInfo

        span = self.utc_range()
        if span is None:
            return None
        tz = ZoneInfo(self.timezone)
        return span[0].astimezone(tz).date(), span[1].astimezone(tz).date()


class Recording(models.Model):
    """One uploaded file, kept as a record of what was loaded and when.

    The file itself is not kept: its readings live in `HeartRateDay`, and the
    original stays with its owner. The hash is what makes re-uploading the same
    file a no-op.
    """

    person = models.ForeignKey(Person, on_delete=models.CASCADE,
                               related_name="recordings")
    original_filename = models.CharField(max_length=255)
    sha256 = models.CharField(max_length=64)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    row_count = models.PositiveIntegerField()
    first_utc = models.DateTimeField()
    last_utc = models.DateTimeField()
    device_seen = models.CharField(
        max_length=255, blank=True,
        help_text="Source names found in the file itself, e.g. 'Fitbit Air'.",
    )
    timezone_assumed = models.CharField(max_length=64)

    class Meta:
        ordering = ["-uploaded_at"]
        constraints = [
            models.UniqueConstraint(fields=["person", "sha256"],
                                    name="unique_recording_per_person"),
        ]

    def __str__(self):
        return "{} for {}".format(self.original_filename, self.person.display_name)


class HeartRateDay(models.Model):
    """One person's heart-rate readings for one UTC day, packed.

    A day of readings at ~3 s spacing is about 30,000 rows. Storing each as its
    own database row would mean millions of rows for a few months of data;
    packed, a day is a couple of hundred kilobytes and is read in one query.
    """

    person = models.ForeignKey(Person, on_delete=models.CASCADE,
                               related_name="heart_rate_days")
    utc_date = models.DateField()

    n = models.PositiveIntegerField()
    first_utc = models.DateTimeField()
    last_utc = models.DateTimeField()
    bpm_min = models.FloatField()
    bpm_max = models.FloatField()
    bpm_mean = models.FloatField()
    gap_median = models.FloatField(null=True)
    gap_p05 = models.FloatField(null=True)
    gap_p95 = models.FloatField(null=True)
    sources = models.JSONField(default=dict, help_text="{source name: reading count}")

    offsets = models.BinaryField(help_text="uint32 seconds since 00:00 UTC, sorted")
    bpm_x10 = models.BinaryField(help_text="uint16 bpm * 10, same order")

    class Meta:
        ordering = ["utc_date"]
        constraints = [
            models.UniqueConstraint(fields=["person", "utc_date"],
                                    name="unique_heart_rate_day"),
        ]

    def __str__(self):
        return "{} {} ({} readings)".format(self.person.display_name,
                                            self.utc_date, self.n)

    # -- packing -------------------------------------------------------------

    @staticmethod
    def pack(epochs, bpm):
        """(epoch seconds, bpm) arrays for ONE UTC day -> (offsets, bpm_x10) bytes."""
        epochs = np.asarray(epochs, dtype="int64")
        bpm = np.asarray(bpm, dtype=float)
        midnight = (epochs[0] // SECONDS_PER_DAY) * SECONDS_PER_DAY
        offsets = (epochs - midnight).astype("<u4")
        if offsets.max() >= SECONDS_PER_DAY:
            raise ValueError("readings span more than one UTC day")
        scaled = np.rint(bpm * BPM_SCALE)
        if scaled.min() < 0 or scaled.max() > np.iinfo("<u2").max:
            raise ValueError("bpm outside the storable range")
        return offsets.tobytes(), scaled.astype("<u2").tobytes()

    def unpack(self):
        """-> (epoch seconds int64, bpm float64), sorted by time."""
        midnight = int(np.datetime64(self.utc_date, "s").astype("int64"))
        offsets = np.frombuffer(bytes(self.offsets), dtype="<u4").astype("int64")
        bpm = np.frombuffer(bytes(self.bpm_x10), dtype="<u2").astype(float) / BPM_SCALE
        return midnight + offsets, bpm


class ProfileClaim(models.Model):
    """An account's request to be linked to a profile.

    Signing up only ever creates a pending claim. It becomes a link
    (`Person.owner`) when an administrator approves it, and until then the
    account sees no data. Nothing links itself.
    """

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
                             related_name="claims")
    person = models.ForeignKey(Person, on_delete=models.CASCADE,
                               related_name="claims")
    status = models.CharField(max_length=10, choices=Status.choices,
                              default=Status.PENDING)
    created_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            # An account asks for one profile at a time.
            models.UniqueConstraint(
                fields=["user"], condition=Q(status="pending"),
                name="one_pending_claim_per_account"),
        ]

    def __str__(self):
        return "claim for {} ({})".format(self.person.display_name, self.status)


class Session(models.Model):
    """A span of time a person labelled themselves: their own ground truth.

    Used ONLY to grade predictions of models trained on WESAD, never to train,
    tune, calibrate or set a threshold (docs/SESSIONS_PROTOCOL.md). Times are
    entered in the person's local time and stored in UTC. The note stays in this
    database: it is never logged, exported or sent anywhere.
    """

    class Kind(models.TextChoices):
        REST = "rest", "Rest"
        STRESS_TASK = "stress_task", "Stress task"
        RECOVERY = "recovery", "Recovery"
        NATURAL_STRESS = "natural_stress", "Natural stress"

    person = models.ForeignKey(Person, on_delete=models.CASCADE,
                               related_name="sessions")
    kind = models.CharField(max_length=20, choices=Kind.choices)
    start_utc = models.DateTimeField()
    end_utc = models.DateTimeField()
    rating = models.PositiveSmallIntegerField(null=True, blank=True)
    note = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["start_utc"]
        constraints = [
            models.CheckConstraint(condition=Q(end_utc__gt=models.F("start_utc")),
                                   name="session_ends_after_it_starts"),
            models.CheckConstraint(condition=Q(rating__isnull=True)
                                   | Q(rating__gte=1, rating__lte=5),
                                   name="session_rating_1_to_5"),
        ]

    def __str__(self):
        # No note here: __str__ ends up in logs and the admin.
        return "{} session for {}".format(self.get_kind_display(), self.person.display_name)


class DerivedValue(models.Model):
    """A value computed from a person's stored readings, kept so a page does not
    recompute it on every visit (see people/derived.py).

    One row per (person, kind, label), e.g. ("assessment", "2026-12-04"). `key`
    is a sha256 of everything the value depends on: the packed readings and
    sources of the UTC days involved, the person's timezone, the scoring
    constants and source code, and (for model output) the verified model card.
    A row whose key no longer matches is recomputed and replaced, so the cache
    never needs clearing by hand. It holds no reading and no note; deleting
    every row only makes the next visit slower.
    """

    person = models.ForeignKey(Person, on_delete=models.CASCADE,
                               related_name="derived_values")
    kind = models.CharField(max_length=20)
    label = models.CharField(max_length=40)
    key = models.CharField(max_length=64)
    value = models.TextField(help_text="JSON, tagged for dates, datetimes, tuples and dataclasses")
    computed_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["person", "kind", "label"],
                                    name="unique_derived_value"),
        ]

    def __str__(self):
        return "{} {} for {}".format(self.kind, self.label, self.person_id)
