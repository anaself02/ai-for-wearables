"""The staff profile page, under /admin/profiles/ (see people/views_profiles.py).

Included in config/urls.py before Django's admin, whose catch-all would
otherwise answer these addresses. Anything under /admin is staff only
(members/access.py)."""

from django.urls import path

from . import views_profiles

app_name = "profiles"

urlpatterns = [
    path("", views_profiles.profiles, name="list"),
    path("<slug:slug>/delete/", views_profiles.delete_profile, name="delete"),
]
