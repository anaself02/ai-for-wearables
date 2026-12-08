"""The Sessions tab: a person's own labelled sessions and how the WESAD models
grade against them.

Same access as every other person page (the owner and staff; anyone else gets
404). A session is always looked up together with the person in the URL, so one
person's session can never be opened, edited or exported under another's name.
Nothing here logs or exports the note.
"""

import csv

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect
from django.views.decorators.http import require_POST

from health import arousal, day_summary
from health.final_models import MODEL_NAMES

from . import session_upload, sessions
from .models import Session
from .session_forms import SessionForm
from .views import person_page, render_person

#: Short column heads for the per-session table, in MODEL_NAMES order.
MODEL_COLUMNS = [("threshold", "Threshold"), ("svm", "SVM"), ("rf", "RF"), ("mlp", "MLP")]
#: Row names for the summary table and the matrices. The threshold's cut is shown
#: once, in the bullets above them, so its long display name is not repeated.
SUMMARY_NAMES = dict(zip([title for _, title in MODEL_NAMES],
                         ["Threshold", "SVM", "Random forest", "MLP"]))


def score_tiles(result):
    """The tile row over the results: labelled windows, the simple rule's macro-F1,
    the trained models' macro-F1 range, and reliability (caution exactly when the
    labelled windows are out of the training range). Presentation only."""
    counts = result.counts
    tiles = [day_summary.tile("Labelled windows", "{} / {}".format(counts["non_stress"], counts["stress"]),
                              "rest / stress" if result.enough else
                              "rest / stress · need {} each".format(sessions.MIN_WINDOWS_PER_CLASS))]
    if result.enough:
        f1 = {title: m["macro_f1"] for title, m in result.results}
        names = dict(MODEL_NAMES)
        trained = sorted("{:.2f}".format(f1[names[key]]) for key in day_summary.TRAINED)
        tiles += [day_summary.tile("Simple rule", "{:.2f}".format(f1[names["threshold"]]), "macro-F1"),
                  day_summary.tile("Trained models", trained[0] if trained[0] == trained[-1]
                                   else "{}–{}".format(trained[0], trained[-1]), "macro-F1, SVM · RF · MLP")]
    else:
        tiles += [day_summary.tile(name, "–", "too few windows to score", number=False)
                  for name in ("Simple rule", "Trained models")]
    reasons = [day_summary.ood_reason(result.ood_rows)] if result.out_of_distribution else []
    tiles.append(day_summary.reliability_tile(reasons, "labelled windows in the lab range"))
    return tiles


def _context(person, form, editing=None, upload=None):
    result = sessions.score(person)
    return {
        "upload": upload, "upload_accepted": session_upload.ACCEPTED,
        "tiles": score_tiles(result) if result.available else [],
        "form": form, "editing": editing,
        "rows": sessions.coverage_rows(person),
        "score": result,
        "score_rows": [(SUMMARY_NAMES[title], m) for title, m in result.results],
        "label_lag": sessions.LABEL_LAG_SECONDS,
        "min_per_class": sessions.MIN_WINDOWS_PER_CLASS,
        "coverage_warning": sessions.COVERAGE_WARNING,
        "window_seconds": arousal.WINDOW_SECONDS,
        "step_seconds": arousal.STEP_SECONDS,
        "min_samples": arousal.MIN_SAMPLES_PER_WINDOW,
        "model_names": MODEL_NAMES,
        "model_columns": MODEL_COLUMNS,
        "not_enough": sessions.NOT_ENOUGH,
        "no_intervals": sessions.NO_INTERVALS,
        "ood_flag": arousal.OOD_FLAG_SHARE,
    }


@person_page
def sessions_page(request, person):
    """The list, the add form (POST adds), and the grading."""
    form = SessionForm(request.POST or None, person=person)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Session added.")
        return redirect("people:sessions", person.slug)
    return render_person(request, "people/sessions.html", person, _context(person, form))


@person_page
def session_edit(request, person, pk):
    session = get_object_or_404(Session, pk=pk, person=person)
    form = SessionForm(request.POST or None, person=person, instance=session)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Session updated.")
        return redirect("people:sessions", person.slug)
    return render_person(request, "people/sessions.html", person,
                         _context(person, form, editing=session))


@person_page
@require_POST
def session_delete(request, person, pk):
    get_object_or_404(Session, pk=pk, person=person).delete()
    messages.success(request, "Session deleted.")
    return redirect("people:sessions", person.slug)


@person_page
def sessions_export(request, person):
    """Session-level results as CSV: "Session 1..N", relative minutes, no notes."""
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="sessions-{}.csv"'.format(
        person.slug)
    writer = csv.DictWriter(response, fieldnames=sessions.EXPORT_COLUMNS)
    writer.writeheader()
    writer.writerows(sessions.export_rows(sessions.score(person)))
    return response


# ---------------------------------------------------------------------------
# Upload many sessions from a CSV or Excel file (people/session_upload.py)
# ---------------------------------------------------------------------------

def _upload_page(request, person, upload):
    return render_person(request, "people/sessions.html", person,
                         _context(person, SessionForm(person=person), upload=upload))


@person_page
@require_POST
def sessions_upload(request, person):
    """Step 1, Check: read and validate the file, store nothing, show a preview."""
    upload = request.FILES.get("file")
    if upload is None:
        return _upload_page(request, person, {"error": "Choose a file."})
    try:
        rows = session_upload.check_file(person, upload.name, upload.read())
    except session_upload.UploadError as exc:
        return _upload_page(request, person, {"error": str(exc)})
    return _upload_page(request, person, {
        "rows": rows, "counts": session_upload.counts(rows), "filename": upload.name,
        "token": session_upload.sign(person, rows), "timezone": person.timezone})


@person_page
@require_POST
def sessions_upload_confirm(request, person):
    """Step 2, Confirm: save the OK rows in one transaction."""
    try:
        rows = session_upload.unsign(person, request.POST.get("token"))
    except session_upload.UploadError as exc:
        return _upload_page(request, person, {"error": str(exc)})
    result = session_upload.commit(person, request.user, rows)
    (messages.success if result.added else messages.warning)(request, result.message())
    return redirect("people:sessions", person.slug)


@person_page
def sessions_template(request, person):
    """A header and two example rows, to start a file from."""
    response = HttpResponse(session_upload.template_csv(), content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="sessions-template.csv"'
    return response
