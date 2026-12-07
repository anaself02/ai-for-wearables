"""Score one person's day of stored heart rate with the frozen WESAD models.

This is the dashboard's action/feedback layer: it takes a model trained in a
separate project and does something with its output, rather than drawing
another chart of the same numbers.

MODEL TRAINED ON WESAD ONLY; UPLOADED DATA IS ONLY SCORED
---------------------------------------------------------
Nothing in this module trains, fits, tunes or saves a model. It uses the four
binary models frozen on the public WESAD dataset in the wearable-ml project
(health.final_models) and calls `predict` on a person's windows. A guard test runs this whole path
with every fit and save patched to raise.

WHAT IT IS NOT
--------------
The models were trained on WESAD - fifteen people in a laboratory, where
"stress" is a public-speaking test. They have never seen ordinary daily life,
they only ever answer "stress-like" or "not", and
there is no ground truth for anybody's real days. Every assessment this
module produces therefore travels with its own caveat, and `Assessment` is
built so that a prediction cannot be constructed without one.

WHOSE DATA
----------
Every assessment is for one named person on one local day, read through
people.repository, which refuses to read without a Person. The device and the
spacing between that device's readings travel with the result, because a
Fitbit's smoothed readings every ~2-3 s and an EmotiBit's are different
measurements and the difference is a confound that must stay visible.

HOW IT REACHES THE MODELS
-------------------------
Only the four frozen binary models of wearable-ml PRE_DECLARED.md Amendment 8
(HR_mean threshold, SVM, random forest, MLP), loaded read-only and hash-checked
by health.final_models from ``settings.FINAL_MODELS_DIR``. If any file differs
from its model card, nothing is scored and the reason is shown instead.

Unpickling needs scikit-learn importable in *this* process, which is why the
requirements pin the version the card names. Those imports are kept inside the
functions that need them: a missing or broken ML stack then degrades the
scoring pages instead of stopping the site.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Settings that must match how the model was trained
# ---------------------------------------------------------------------------
# These mirror WINDOW_SECONDS / STEP_SECONDS in wearable-ml's
# project_config.py. A window here has to mean the same span of time it meant
# during training, or the features describe something else.
WINDOW_SECONDS = 60
STEP_SECONDS = 30

# A Fitbit reports roughly one reading every 2-3 s, so a 60 s window holds
# about 20-26. Fewer than half of that and the statistics are not worth
# computing, so the window is dropped.
MIN_SAMPLES_PER_WINDOW = 10

# A day is only offered for scoring when it holds at least this many scorable
# windows (30 minutes of wear). It is a constant the page prints, not a hidden
# cut-off.
MIN_WINDOWS_TO_SCORE = 60

# A day is COMPLETE when at least this many hours hold a reading (minutes with
# at least one reading, divided by 60). Shorter days can still be scored when
# chosen, but are marked partial and are never the default.
COMPLETE_DAY_HOURS = 20
PARTIAL_NOTE = ("This day is PARTIAL: only {:.1f} hours hold readings (a complete "
                "day has at least {}). The result describes those hours only.")

# Predictions made while asleep are not meaningful: the model has no sleep
# class and WESAD contains no sleep. They are still computed - hiding them
# would misrepresent how much of the day they are - but reported separately.
WAKING_START_HOUR = 8
WAKING_END_HOUR = 23

# Display rules, fixed before the first run (wearable-ml/PRE_DECLARED.md,
# Amendments 1 and 8). A day is flagged OUT OF DISTRIBUTION when this share of
# its windows falls outside the WESAD training range on any heart-rate feature;
# its scores are still shown, flagged as not interpretable.
OOD_FLAG_SHARE = 0.25

WESAD_ONLY_NOTICE = "Models trained on WESAD only; uploaded data is only scored."

# The training table (R2, Amendment 5) holds one value per 3 s bin, so at most
# 20 values per 60 s window.
TRAINING_BIN_SECONDS = 3.0

HEADLINE = "Windows that look like laboratory stress, per model"
EXPLANATION = ("Four models trained on WESAD (fifteen people in a laboratory) each "
               "say, for every window of this day, whether its heart-rate pattern "
               "looks more like the stress condition than the calm or amusement "
               "conditions. The share is not a measure of how stressed the person was.")

# Every assessment is labelled low confidence. Nothing here has been
# validated against real-world stress, so there is no honest basis on which
# to ever call one of these predictions high confidence.
CONFIDENCE = "low confidence"


class ArousalUnavailable(Exception):
    """Something needed for an assessment is missing or unusable."""


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Assessment:
    """One person-day's assessment, or an explanation of why there isn't one.

    Build these through the two classmethods, never directly. `predicted`
    requires the out-of-distribution evidence as an argument, which is what
    makes "a label with no caveat" impossible to construct rather than merely
    discouraged.
    """

    day: str
    available: bool
    reason: str = ""
    headline: str = ""
    explanation: str = ""
    confidence: str = ""
    shares: dict = field(default_factory=dict)
    waking_shares: dict = field(default_factory=dict)
    n_windows: int = 0
    n_waking_windows: int = 0
    mean_bpm: float = 0.0
    ood_rows: list = field(default_factory=list)
    worst_ood_feature: str = ""
    worst_ood_share: float = 0.0
    notes: list = field(default_factory=list)
    device_names: list = field(default_factory=list)
    spacing: dict = field(default_factory=dict)
    n_readings: int = 0
    timezone: str = ""
    median_values_per_window: float = 0.0
    wesad_values_per_window: float = 0.0
    coverage: dict = field(default_factory=dict)
    # For the timeline and the plain summary: each scored window's start (UTC
    # epoch seconds), each model's 0/1 label per window, and the threshold cut.
    window_starts: list = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    threshold: float = 0.0

    @classmethod
    def unavailable(cls, day, reason):
        """No prediction, and a plain explanation of why."""
        return cls(day=str(day), available=False, reason=reason)

    @classmethod
    def predicted(cls, day, shares, waking_shares, n_windows,
                  n_waking_windows, mean_bpm, ood_rows, **context):
        """Per-model stress shares, which cannot be built without their caveat evidence."""
        if not ood_rows:
            raise ValueError(
                "An assessment may not be created without its "
                "out-of-distribution evidence.")

        worst = max(ood_rows, key=lambda row: row["share_outside"])
        notes = notes_for(worst["share_outside"])
        coverage = context.get("coverage") or {}
        if coverage.get("partial"):
            notes.insert(0, PARTIAL_NOTE.format(coverage["hours"], COMPLETE_DAY_HOURS))

        return cls(
            day=str(day),
            available=True,
            headline=HEADLINE,
            explanation=EXPLANATION,
            confidence=CONFIDENCE,
            shares=shares,
            waking_shares=waking_shares,
            n_windows=n_windows,
            n_waking_windows=n_waking_windows,
            mean_bpm=mean_bpm,
            ood_rows=ood_rows,
            worst_ood_feature=worst["feature"],
            worst_ood_share=worst["share_outside"],
            notes=notes,
            **context,
        )

    @property
    def out_of_distribution(self):
        return self.available and self.worst_ood_share >= OOD_FLAG_SHARE

    @property
    def caveat(self):
        """The one-line caveat shown beside the headline. Never empty."""
        if not self.available:
            return ""
        return (
            "Wrist heart rate only, from models trained on laboratory stress "
            "- not a clinical or validated measure. {:.0%} of this day's "
            "windows fall outside the range they were trained on ({})."
        ).format(self.worst_ood_share, self.worst_ood_feature)


def notes_for(worst_ood_share):
    """Plain-language notes shown with the shares (Amendment 8 OOD rule)."""
    if worst_ood_share < OOD_FLAG_SHARE:
        return []
    return [
        "This day is OUT OF DISTRIBUTION: at least {:.0%} of its windows fall "
        "outside the WESAD training range on one heart-rate feature.".format(OOD_FLAG_SHARE),
        "The shares are therefore NOT interpretable.",
    ]


# ---------------------------------------------------------------------------
# The model card
# ---------------------------------------------------------------------------

def load_model_card():
    """The frozen models' card, for the Model page; None if it cannot be read.

    The page should still render and say the card is missing.
    """
    from . import final_models

    try:
        return final_models.read_card()
    except final_models.FinalModelsUnavailable as exc:
        logger.warning("Model card unavailable: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def basic_features(values, times):
    """The five engineered features: mean, std, min, max and slope.

    SOURCE OF TRUTH: ``per_second_features`` in wearable-ml/eval/resolution.py,
    which built the R2 table the frozen models were fitted on (Amendments 5 and
    8). test_arousal.py pins the two together with golden values from that
    function, so a drift fails a test rather than silently changing predictions.

    ``slope`` is bpm PER SECOND: the least-squares slope of the values against
    their timestamps in seconds (WESAD: 3 s bin centres; here: the reading
    times). Until Amendment 8 this was fitted against the reading index, a
    change per reading - a unit bug, since a reading is neither a beat nor a
    fixed time step. ``std`` is the population standard deviation (ddof=0).
    Readings are not re-binned into 3 s bins: with a median gap of about 2 s
    that changes the features by well under 0.1 bpm (Amendment 8).

    It is reimplemented rather than imported so this site never puts that
    project's modules on sys.path.
    """
    import numpy as np

    values = np.asarray(values, dtype=float).ravel()
    times = np.asarray(times, dtype=float).ravel()
    if len(values) == 0:
        raise ValueError("basic_features needs at least one value")
    if len(times) != len(values):
        raise ValueError("basic_features needs one timestamp per value")

    if len(values) < 2:
        slope = 0.0
    else:
        slope = float(np.polyfit(times, values, 1)[0])

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "slope": slope,
    }


def window_starts(day, tz_name):
    """Window start times (UTC epoch seconds), anchored to local midnight.

    Built from the real local midnights, so a daylight-saving day is 23 or 25
    hours long and its windows follow.
    """
    import numpy as np

    from people.repository import local_day_bounds

    start, end = local_day_bounds(day, tz_name)
    return np.arange(start, end - WINDOW_SECONDS + 1, STEP_SECONDS)


def grid_starts(anchor, first, last):
    """Window starts on the 30 s grid from `anchor`, from >= first to <= last.

    The arousal page anchors at local midnight; the sessions page anchors at the
    local midnight of the session's day, so both cut the same windows.
    """
    import numpy as np

    lo = anchor + -(-(first - anchor) // STEP_SECONDS) * STEP_SECONDS
    if last < lo:
        return np.array([], dtype="int64")
    return np.arange(lo, last + 1, STEP_SECONDS, dtype="int64")


def window_features(epochs, bpm, starts):
    """The one windowing and feature step shared by every page that scores.

    For each start, the readings in [start, start + 60 s); a window with fewer
    than MIN_SAMPLES_PER_WINDOW readings is dropped. HR_slope is fitted against
    the reading times in seconds from the window start. Returns (feature dicts
    named HR_mean ... HR_slope, kept starts, readings per kept window).
    """
    import numpy as np

    starts = np.asarray(starts, dtype="int64")
    lo = np.searchsorted(epochs, starts, side="left")
    hi = np.searchsorted(epochs, starts + WINDOW_SECONDS, side="left")
    rows, kept, sizes = [], [], []
    for start, first, last in zip(starts, lo, hi):
        if last - first < MIN_SAMPLES_PER_WINDOW:
            continue
        stats = basic_features(bpm[first:last], epochs[first:last] - start)
        rows.append({"HR_" + name: value for name, value in stats.items()})
        kept.append(int(start))
        sizes.append(int(last - first))
    return rows, kept, sizes


def day_coverage(epochs, tz_name):
    """First and last reading (local), readings, and hours with data.

    Hours with data = minutes holding at least one reading, divided by 60.
    """
    import numpy as np

    tz = ZoneInfo(tz_name)
    hours = len(np.unique(np.asarray(epochs) // 60)) / 60 if len(epochs) else 0.0
    return {
        "readings": int(len(epochs)),
        "first": (datetime.fromtimestamp(int(epochs[0]), timezone.utc).astimezone(tz)
                  if len(epochs) else None),
        "last": (datetime.fromtimestamp(int(epochs[-1]), timezone.utc).astimezone(tz)
                 if len(epochs) else None),
        "hours": hours,
        "partial": hours < COMPLETE_DAY_HOURS,
    }


def count_scorable_windows(epochs, day, tz_name):
    """How many 60 s windows of this day hold at least 10 readings."""
    import numpy as np

    if len(epochs) == 0:
        return 0
    starts = window_starts(day, tz_name)
    lo = np.searchsorted(epochs, starts, side="left")
    hi = np.searchsorted(epochs, starts + WINDOW_SECONDS, side="left")
    return int(np.sum((hi - lo) >= MIN_SAMPLES_PER_WINDOW))


def build_windows(epochs, bpm, day, tz_name, feature_names):
    """Slide a 60 s window across a local day and compute features for each.

    Windows are anchored to local midnight and step every 30 s, so a window's
    start is a real clock time and can be reported as "this afternoon".

    Returns (feature dicts, waking flags, readings per window, window starts). Raises
    ArousalUnavailable if the day holds too little data to window at all.
    """
    if len(epochs) == 0:
        raise ArousalUnavailable(
            "No heart-rate readings are stored for this person on this day.")

    rows, kept, sizes = window_features(epochs, bpm, window_starts(day, tz_name))
    tz = ZoneInfo(tz_name)
    waking = [WAKING_START_HOUR
              <= datetime.fromtimestamp(start, timezone.utc).astimezone(tz).hour
              < WAKING_END_HOUR for start in kept]

    if not rows:
        raise ArousalUnavailable(
            "Not enough heart-rate data for this day: no 60-second window "
            "held at least {} readings.".format(MIN_SAMPLES_PER_WINDOW))

    missing = [name for name in feature_names if name not in rows[0]]
    if missing:
        raise ArousalUnavailable(
            "The model expects features this code does not compute: {}."
            .format(", ".join(missing)))

    return rows, waking, sizes, kept


# ---------------------------------------------------------------------------
# Out-of-distribution check
# ---------------------------------------------------------------------------

def out_of_distribution(rows, feature_names, distribution):
    """Measure how far this day's features sit outside the training data.

    Same two measures the wearable-ml demo uses:

      share_outside - the fraction of the day's windows whose value falls
                      outside the min-max range seen in training (the R2
                      table, from the model card). Blunt, but
                      it needs no assumption about the shape of either
                      distribution.
      median_shift  - how far the day's median sits from the training mean,
                      counted in training standard deviations.

    This matters more than it would for most models. The SVM and the MLP judge
    by position in feature space and the forest by cut points learned on WESAD:
    inputs outside the region they were fitted on do not degrade gracefully,
    they land wherever happens to be nearest.
    """
    import numpy as np

    stats = distribution["features"]
    report = []

    for name in feature_names:
        training = stats[name]
        values = np.array([row[name] for row in rows], dtype=float)

        outside = float(np.mean((values < training["min"])
                                | (values > training["max"])))
        shift = (float((np.median(values) - training["mean"]) / training["std"])
                 if training["std"] else 0.0)

        report.append({
            "feature": name,
            "share_outside": outside,
            "median_shift": shift,
            "training_min": training["min"],
            "training_max": training["max"],
            "today_median": float(np.median(values)),
        })

    return report


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------

def _stress_share(labels):
    """Fraction of windows predicted stress (1); None for no windows."""
    return (float(sum(labels)) / len(labels)) if labels else None


def assess(person, day):
    """Score one local day of one person's stored heart rate with the frozen models.

    `person` must be a Person: the readings are read through the repository,
    which refuses anything else. Never raises for an expected problem: missing
    or altered model files, an ML stack that is not installed, or a day with too
    little data all come back as an unavailable Assessment carrying a readable
    reason.
    """
    from people import derived, repository

    from . import final_models

    repository.require_person(person)
    try:
        final = final_models.load()
    except final_models.FinalModelsUnavailable as exc:
        return Assessment.unavailable(day, str(exc))
    except Exception as exc:  # anything unforeseen: degrade, do not 500
        logger.exception("Arousal assessment failed for %s", day)
        return Assessment.unavailable(
            day, "The assessment could not be computed: {}".format(exc))

    models = final_models.cache_fingerprint(final)
    if models is None:            # stand-in models (tests): never cached
        return _assess(person, day, final)[0]
    utc = repository.utc_dates_for(day, person.timezone)
    key = derived.make_key(person, "assessment", str(day), utc,
                           derived.utc_digests(person, utc), extra=models)
    return derived.cached(person, "assessment", str(day), key, lambda: _assess(person, day, final))


def _assess(person, day, final):
    """(Assessment, cacheable): the scoring itself. An unforeseen failure is
    returned as unavailable but not cached, so it is retried on the next visit."""
    from people import repository

    from . import final_models

    try:
        feature_names = final_models.FEATURE_NAMES

        epochs, bpm = repository.local_day_readings(person, day)
        rows, waking, sizes, kept = build_windows(
            epochs, bpm, day, person.timezone, feature_names)

        if len(rows) < MIN_WINDOWS_TO_SCORE:
            raise ArousalUnavailable(
                "Too few scorable windows on this day: {} (at least {} are "
                "needed, which is {} minutes of wear).".format(
                    len(rows), MIN_WINDOWS_TO_SCORE,
                    MIN_WINDOWS_TO_SCORE * STEP_SECONDS // 60))

        import numpy as np

        predictions = final_models.predict_all(final, rows)
        shares, waking_shares = {}, {}
        for key in final_models.MODEL_KEYS:
            labels = predictions[key][0]
            shares[key] = _stress_share(labels)
            waking_shares[key] = _stress_share([p for p, flag in zip(labels, waking) if flag])

        assessment = Assessment.predicted(
            day=day,
            shares=shares,
            waking_shares=waking_shares,
            n_windows=len(rows),
            n_waking_windows=int(sum(waking)),
            mean_bpm=sum(row["HR_mean"] for row in rows) / len(rows),
            ood_rows=out_of_distribution(rows, feature_names, final.distribution),
            device_names=repository.device_names_for_day(person, day),
            spacing=repository.spacing(epochs),
            n_readings=int(len(epochs)),
            timezone=person.timezone,
            median_values_per_window=float(np.median(sizes)),
            wesad_values_per_window=WINDOW_SECONDS / TRAINING_BIN_SECONDS,
            coverage=day_coverage(epochs, person.timezone),
            window_starts=kept,
            flags={key: predictions[key][0] for key in final_models.MODEL_KEYS},
            threshold=final.threshold,
        )
        return assessment, True

    except ArousalUnavailable as exc:
        return Assessment.unavailable(day, str(exc)), True
    except Exception as exc:  # anything unforeseen: degrade, do not 500
        logger.exception("Arousal assessment failed for %s", day)
        return Assessment.unavailable(
            day, "The assessment could not be computed: {}".format(exc)), False


def scorable_days(person):
    """Local days with data, newest first, each with its scorable-window count.

    A day is `scorable` when it holds at least MIN_WINDOWS_TO_SCORE windows of
    at least MIN_SAMPLES_PER_WINDOW readings.
    """
    from people import repository

    from people import derived, repository

    repository.require_person(person)

    def entry(day):
        epochs, _ = repository.local_day_readings(person, day)
        windows = count_scorable_windows(epochs, day, person.timezone)
        hours = day_coverage(epochs, person.timezone)["hours"]
        return {"day": day, "readings": int(len(epochs)),
                "windows": windows, "hours": hours,
                "complete": hours >= COMPLETE_DAY_HOURS,
                "scorable": windows >= MIN_WINDOWS_TO_SCORE}

    # Each day's entry is cached under its readings (people/derived.py).
    return derived.per_local_day(
        person, "day-index", sorted(repository.local_dates_with_data(person), reverse=True), entry)


def default_day(days):
    """The most recent complete, scorable day from `scorable_days`.

    If no day is complete, the most recent scorable one (shown as partial);
    None if nothing can be scored.
    """
    for entry in days:
        if entry["scorable"] and entry["complete"]:
            return entry["day"]
    for entry in days:
        if entry["scorable"]:
            return entry["day"]
    return None
