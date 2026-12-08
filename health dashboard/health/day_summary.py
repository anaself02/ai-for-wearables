"""Plain-language presentation of one scored day: the tiles, the model table and
the timeline shapes. The Sessions page reuses the reliability tile.

Presentation only. Every number here is read from an Assessment that
health.arousal already built (the frozen models' 0/1 label per window); nothing
is scored, fitted or thresholded again. The words avoid feature names and
statistics: those stay in the page's Details section.

  share             = the model's share of scored windows called stress, i.e. of
                      the recorded hours, as a whole percentage ("<1%" when above
                      0 but rounding to 0).
  minutes           = flagged windows x the 30 s step: windows start every 30 s,
                      so each one stands for 30 s of the day.
  longest stretch   = flagged windows merged into runs (a run continues while the
                      next flagged window starts within one step of the previous
                      one's end); the longest run is named.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from . import arousal

TRAINED = ["svm", "rf", "mlp"]
PLAIN_NAMES = {"threshold": "Simple rule (heart rate above {:.0f} bpm)", "svm": "SVM",
               "rf": "Random forest", "mlp": "Neural network (MLP)"}
#: Session kinds: the short label on a timeline band, and its shade (two neutral
#: shades, so calm and stressful sessions can be told apart in both themes).
BAND = {"rest": ("Rest", "calm"), "recovery": ("Recovery", "calm"),
        "stress_task": ("Stress", "stress"), "natural_stress": ("Natural stress", "stress")}
#: Short code shown when a band is too narrow for its name (full name stays in the tooltip).
BAND_CODE = {"rest": "R", "recovery": "Rc", "stress_task": "S", "natural_stress": "N"}
MIN_SPAN_HOURS = 6

SHORT_NAMES = {"threshold": "Simple rule", "svm": "SVM", "rf": "Random forest",
               "mlp": "Neural network"}
#: Printed under the tile row, in the same branch, so a share never stands alone.
CAVEAT_LINE = ("Heart rate only, compared with stress in a laboratory study; "
               "not a medical measure.")
CAUTION, OK = "Use with caution", "OK"
LAB = "than the lab data"

# The worst out-of-range feature, in a few plain words, by direction (below / above).
OOD_WORDS = {
    "HR_std": ("watch smooths heart rate more " + LAB, "heart rate more uneven " + LAB),
    "HR_mean": ("heart rate lower " + LAB, "heart rate higher " + LAB),
    "HR_min": ("lowest heart rates lower " + LAB, "lowest heart rates higher " + LAB),
    "HR_max": ("highest heart rates lower " + LAB, "highest heart rates higher " + LAB),
    "HR_slope": ("heart rate changes faster " + LAB, "heart rate changes faster " + LAB),
}


def whole_percent(share):
    """0.043 -> 4 (half up, never banker's rounding)."""
    return int(share * 100 + 0.5)


def percent_text(share, flagged):
    """"0%" when nothing is flagged, "<1%" when something is but it rounds to 0."""
    if not flagged:
        return "0%"
    value = whole_percent(share)
    return "<1%" if value == 0 else "{}%".format(value)


def minutes(flagged):
    return int(flagged * arousal.STEP_SECONDS / 60 + 0.5)


def runs(starts, labels):
    """[(first start, end, windows)] of flagged windows, merged as described above."""
    out = []
    for start, label in zip(starts, labels):
        if not label:
            continue
        end = start + arousal.WINDOW_SECONDS
        if out and start <= out[-1][1] + arousal.STEP_SECONDS:
            first, _, count = out[-1]
            out[-1] = (first, end, count + 1)
        else:
            out.append((start, end, 1))
    return out


def clock(epoch, tz_name):
    return datetime.fromtimestamp(epoch, timezone.utc).astimezone(ZoneInfo(tz_name)).strftime("%H:%M")


def longest_text(starts, labels, tz_name):
    """"longest 10:40–11:04", or "" when no run holds two windows or more."""
    found = runs(starts, labels)
    if not found:
        return ""
    first, end, count = max(found, key=lambda run: (run[2], -run[0]))
    return "longest {}–{}".format(clock(first, tz_name), clock(end, tz_name)) if count >= 2 else ""


def tile(label, value, note, number=True, caution=False, unit=""):
    """One tile: a small label, one big value (a number, or a word), one grey line."""
    return {"label": label, "value": value, "note": note, "number": number, "caution": caution,
            "unit": unit}


def rule_tile(assessment, tz_name):
    labels = assessment.flags["threshold"]
    flagged = sum(labels)
    parts = ["{} min".format(minutes(flagged)), longest_text(assessment.window_starts, labels, tz_name)]
    return tile("Simple rule", percent_text(assessment.shares["threshold"], flagged),
                " · ".join(part for part in parts if part))


def trained_tile(assessment):
    """The range across SVM, RF and MLP: "2–4%", "3%" when they agree, "<1%" when
    all three round to 0 but something was flagged, "0%" when nothing was."""
    flagged = [sum(assessment.flags[key]) for key in TRAINED]
    values = [whole_percent(assessment.shares[key]) for key in TRAINED]
    low, high = min(values), max(values)
    if not any(flagged):
        value = "0%"
    elif high == 0:
        value = "<1%"
    elif low == high:
        value = "{}%".format(high)
    else:
        zeros = [n for n, v in zip(flagged, values) if v == 0]
        bottom = ("0" if 0 in zeros else "<1") if zeros else str(low)
        value = "{}–{}%".format(bottom, high)
    mins = sorted(minutes(n) for n in flagged)
    note = "{} min".format(mins[0]) if mins[0] == mins[-1] else "{}–{} min".format(mins[0], mins[-1])
    return tile("Trained models", value, note)


def recorded_tile(assessment):
    coverage = assessment.coverage or {}
    return tile("Recorded", str(int(coverage.get("hours", 0) + 0.5)),
                "partial day" if coverage.get("partial") else "complete day", unit="h")


def ood_reason(ood_rows):
    """The worst out-of-range feature, in a few plain words."""
    worst = max(ood_rows, key=lambda row: row["share_outside"])
    below, above = OOD_WORDS.get(worst["feature"], ("heart rate looks different " + LAB,) * 2)
    return below if worst["median_shift"] < 0 else above


def reliability_tile(reasons, fine):
    """"Use with caution" (warning style) with its reasons, or "OK" with `fine`."""
    if reasons:
        return tile("Reliability", CAUTION, "; ".join(reasons), number=False, caution=True)
    return tile("Reliability", OK, fine, number=False)


def day_reliability(assessment):
    """Caution exactly when the day is partial or out of the training range."""
    reasons = []
    coverage = assessment.coverage or {}
    if coverage.get("partial"):
        reasons.append("only {} h recorded".format(int(coverage["hours"] + 0.5)))
    if assessment.out_of_distribution:
        reasons.append(ood_reason(assessment.ood_rows))
    return reliability_tile(reasons, "complete day, heart rate in the lab range")


def tiles(assessment, tz_name):
    """The four tiles at the top of a scored day, in order."""
    return [rule_tile(assessment, tz_name), trained_tile(assessment),
            recorded_tile(assessment), day_reliability(assessment)]


def model_rows(assessment):
    """[(plain name, whole-percent text)] in the frozen models' order ("<1%" when a
    model flagged something that rounds to 0%)."""
    rows = []
    for key in ["threshold"] + TRAINED:
        name = PLAIN_NAMES[key].format(assessment.threshold) if key == "threshold" else PLAIN_NAMES[key]
        rows.append((name, percent_text(assessment.shares[key], sum(assessment.flags[key]))))
    return rows


def nice_references(low, high):
    """Two or three round bpm values strictly inside (low, high) for reference lines."""
    for step in (20, 10, 40, 5):
        values = list(range((low // step + 1) * step, high, step))
        values = [v for v in values if low < v < high]
        if 2 <= len(values) <= 3:
            return values
    return values[:3]


def axis_range(minute_values, day_minutes):
    """(first, last) minute shown: the hours that hold data, rounded out to whole
    hours, at least MIN_SPAN_HOURS long, inside the day."""
    present = [i for i, v in enumerate(minute_values) if v is not None]
    if not present:
        return 0, day_minutes
    first = (present[0] // 60) * 60
    last = min(day_minutes, -(-(present[-1] + 1) // 60) * 60)
    short = MIN_SPAN_HOURS * 60 - (last - first)
    if short > 0:                                   # widen evenly, then clamp to the day
        first -= (short // 2 // 60) * 60
        last = first + MIN_SPAN_HOURS * 60
        if first < 0:
            first, last = 0, MIN_SPAN_HOURS * 60
        if last > day_minutes:
            first, last = max(0, day_minutes - MIN_SPAN_HOURS * 60), day_minutes
    return first, last


def timeline(assessment, minute_values, day_start, day_end, sessions, tz_name):
    """Shapes for the server-drawn SVG timeline. x is in minutes from the first
    shown hour (see axis_range); y of the heart-rate plot is 0..100.

    minute_values: per-minute mean bpm from local midnight (None: no reading).
    sessions: [(start epoch, end epoch, kind)] of the person's labelled sessions.
    """
    day_minutes = (day_end - day_start) // 60
    first, last = axis_range(minute_values, day_minutes)
    step = 60 if last - first <= 12 * 60 else 120     # a tick every 1 or 2 hours
    if (last - first) % step:                         # whole number of tick steps
        if last + 60 <= day_minutes:
            last += 60
        else:
            first -= 60
    origin = day_start + first * 60
    width = float(last - first)
    height = 100.0
    shown = minute_values[first:last]
    present = [v for v in shown if v is not None]
    low = (int(min(present)) // 10) * 10 if present else 40
    high = -(-int(max(present) + 1) // 10) * 10 if present else 120
    if high <= low:
        high = low + 10

    def y(v):
        return round(height - (v - low) / (high - low) * height, 2)

    path, pen_down = [], False
    for i, v in enumerate(shown):
        if v is None:
            pen_down = False
            continue
        path.append("{}{} {}".format("L" if pen_down else "M", i + 0.5, y(v)))
        pen_down = True

    def span(start, end):
        a, b = max(start, origin), min(end, origin + int(width) * 60)
        return (round((a - origin) / 60.0, 2), round((b - a) / 60.0, 2)) if b > a else None

    rows = []
    for key in ["threshold"] + TRAINED:
        bars = [span(a, b) for a, b, _ in runs(assessment.window_starts, assessment.flags[key])]
        rows.append({"name": SHORT_NAMES[key], "bars": [bar for bar in bars if bar]})
    shaded = []
    for start, end, kind in sessions:
        bar = span(start, end)
        if bar:
            label, shade = BAND.get(kind, (kind, "calm"))
            times = "{}–{}".format(clock(start, tz_name), clock(end, tz_name))
            shaded.append({"x": bar[0], "w": bar[1], "label": label, "shade": shade,
                           "code": BAND_CODE.get(kind, label[:2]), "times": times,
                           "title": "{} {}".format(label, times),
                           "left": round(bar[0] / width * 100, 3), "pct": round(bar[1] / width * 100, 3)})
    ticks = [clock(origin + m * 60, tz_name) if first + m < day_minutes else "24:00"
             for m in range(0, int(width) + 1, step)]
    references = [{"bpm": v, "y": y(v), "px": round(y(v) * 1.4, 1)} for v in nice_references(low, high)]
    return {"width": width, "height": height, "path": " ".join(path), "low": low, "high": high,
            "rows": rows, "sessions": shaded, "ticks": ticks, "references": references}
