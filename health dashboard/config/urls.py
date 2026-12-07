from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/profiles/", include("people.urls_profiles")),
    path("admin/", admin.site.urls),
    path("", include("members.urls")),
    path("", include("people.urls")),
]
