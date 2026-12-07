"""Profile management: add and delete profiles (staff), delete a profile's data
(the owner or staff).

  * /admin/profiles/ is the staff page: every profile, the add form and the
    newest audit entries. The access middleware already answers 404 to anyone
    else under /admin; the view checks again, as the chooser does.
  * Each delete is a confirmation page (GET) listing exactly what will go, and a
    POST from that page with the person's name typed back. Nothing is deleted by
    a GET, and every POST carries Django's CSRF token. The rules themselves
    (backup, one transaction, audit line) are in people/deletion.py.
  * The data deletes live under /p/<slug>/import/ and use `person_page`, so they
    have exactly the access of the Import data page: the linked account and staff.
"""

from pathlib import PureWindowsPath

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.db.models import Sum
from django.http import Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.cache import never_cache

from . import deletion
from .models import Person
from .profile_forms import AddProfileForm
from .views import person_page, render_person


def _staff_only(request):
    if not request.user.is_staff:
        raise Http404("No such page.")


def _audit_rows():
    """The newest audit entries, with the acting account's email looked up (staff
    see emails on the admin pages already; the log itself holds only the id)."""
    entries = deletion.recent_audit()
    ids = {e.get("account_id") for e in entries}
    emails = dict(get_user_model().objects.filter(pk__in=ids).values_list("pk", "email"))
    for entry in entries:
        entry["who"] = emails.get(entry.get("account_id"),
                                  "account {} (removed)".format(entry.get("account_id")))
        entry["backup_name"] = PureWindowsPath(entry.get("backup") or "").name
        entry["when_text"] = (entry.get("when") or "")[:16].replace("T", " ")
    return entries


@never_cache
def profiles(request):
    """Every profile, the add form (POST adds), and the newest deletions."""
    _staff_only(request)
    form = AddProfileForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        person = form.save()
        messages.success(request, "Added {} ({}). It is on the home page now.".format(
            person.display_name, person.device_label))
        return redirect("profiles:list")
    people = (Person.objects.select_related("owner")
              .annotate(readings=Sum("heart_rate_days__n")))
    return render(request, "people/profiles.html", {
        "form": form, "people": people, "audit": _audit_rows(),
        "audit_shown": deletion.AUDIT_SHOWN, "audit_path": settings.AUDIT_LOG_PATH,
    })


def _count_rows(counts, include_links=False):
    rows = [("Heart-rate readings", counts.readings),
            ("Local days with readings", counts.days),
            ("Labelled sessions", counts.sessions),
            ("Import records (files loaded)", counts.imports),
            ("Cached results", counts.cached)]
    if include_links:
        rows += [("Profile claims (pending, approved or rejected)", counts.claims),
                 ("Linked account (the link only)", counts.linked)]
    return rows


def _confirm(request, person, context, do_delete, done, show):
    """Show the confirmation (GET), or run the delete (POST) and redirect. A refused
    delete (wrong name, failed backup) shows the page again with the reason."""
    error = None
    if request.method == "POST":
        try:
            counts, backup = do_delete(request.POST.get("confirm_name"))
        except deletion.DeleteError as exc:
            error = str(exc)
        else:
            return done(counts, backup)
    context.update({"error": error, "target": person,
                    "backup_dir": settings.PROFILE_BACKUP_DIR})
    return show(context)


@never_cache
def delete_profile(request, slug):
    _staff_only(request)
    person = get_object_or_404(Person, slug=slug)
    counts = deletion.counts_for_person(person, include_links=True)

    def done(counts, backup):
        messages.success(request, "Deleted the profile {} and everything that belonged to it: "
                         "{:,} readings, {} local days, {} sessions, {} import records, "
                         "{} cached results, {} claims. Accounts were kept. Backup: {}".format(
                             person.display_name, counts.readings, counts.days, counts.sessions,
                             counts.imports, counts.cached, counts.claims, backup))
        return redirect("profiles:list")

    return _confirm(request, person, {
        "heading": "Delete the profile {}".format(person.display_name),
        "intro": "This deletes the profile and everything that belongs to it.",
        "rows": _count_rows(counts, include_links=True),
        "kept": ["The accounts themselves: only their link to this profile is removed."],
        "button": "Delete this profile",
        "cancel_url": reverse("profiles:list"),
    }, lambda typed: deletion.delete_profile(person, request.user, typed), done,
        lambda context: render(request, "people/confirm_delete.html", context))


@person_page
def delete_all_data(request, person):
    counts = deletion.counts_for_person(person, include_links=False)

    def done(counts, backup):
        messages.success(request, "Deleted all data for {}: {:,} readings, {} local days, "
                         "{} sessions, {} import records, {} cached results. The profile and "
                         "its account link were kept. Backup: {}".format(
                             person.display_name, counts.readings, counts.days,
                             counts.sessions, counts.imports, counts.cached, backup))
        return redirect("people:import_data", slug=person.slug)

    return _confirm(request, person, {
        "heading": "Delete all data for {}".format(person.display_name),
        "intro": "This deletes every reading, import record, session and cached result "
                 "of this profile.",
        "rows": _count_rows(counts),
        "kept": ["The profile {} itself.".format(person.display_name),
                 "Its linked account and claims."],
        "button": "Delete all data for this profile",
        "cancel_url": reverse("people:import_data", args=[person.slug]),
    }, lambda typed: deletion.delete_all_data(person, request.user, typed), done,
        lambda context: render_person(request, "people/confirm_delete.html", person, context))


@person_page
def delete_day(request, person, day):
    counts, sessions_kept = deletion.counts_for_day(person, day)
    if not counts.readings and request.method != "POST":
        raise Http404("No readings on that day.")

    def done(counts, backup):
        messages.success(request, "Deleted {} for {}: {:,} readings and {} import records. "
                         "Backup: {}".format(day.isoformat(), person.display_name,
                                             counts.readings, counts.imports, backup))
        return redirect("people:import_data", slug=person.slug)

    kept = ["Every other day, the profile and its account link."]
    if sessions_kept:
        kept.append("{} labelled session(s) that overlap this day: sessions are typed by "
                    "hand, not imported. Delete them on the Sessions tab if they are wrong "
                    "too.".format(sessions_kept))
    rows = [("Heart-rate readings on {}".format(day.isoformat()), counts.readings),
            ("Import records (files) that overlap this day", counts.imports),
            ("Cached results (recomputed on the next visit)", counts.cached)]
    return _confirm(request, person, {
        "heading": "Delete {} for {}".format(day.isoformat(), person.display_name),
        "intro": "This deletes the readings of one local day ({}). Deleting the import "
                 "records lets the same files be imported again; their readings on other "
                 "days are kept and merge without doubling.".format(person.timezone),
        "rows": rows, "kept": kept, "day": day,
        "button": "Delete this day",
        "cancel_url": reverse("people:import_data", args=[person.slug]),
    }, lambda typed: deletion.delete_local_day(person, day, request.user, typed), done,
        lambda context: render_person(request, "people/confirm_delete.html", person, context))
