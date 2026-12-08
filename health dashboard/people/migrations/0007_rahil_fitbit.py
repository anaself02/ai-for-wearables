"""Rahil now collects on a Fitbit Air, like Anas.

His heart-rate CSV files have the same Google Takeout format, so his profile
uses the same Fitbit adapter and import path. Only his own row changes, and only
if it still has the original EmotiBit seed values; his (empty) data is untouched.
The EmotiBit adapter stays available for any future profile.
"""

from django.db import migrations

OLD = {"device_label": "EmotiBit", "adapter_key": "emotibit",
       "notes": "Awaiting data: the EmotiBit export is expected after the "
                "mid-project presentation."}
NEW = {"device_label": "Fitbit Air", "adapter_key": "fitbit-takeout",
       "notes": "Google Takeout heart_rate CSV files."}


def to_fitbit(apps, schema_editor):
    Person = apps.get_model("people", "Person")
    Person.objects.filter(slug="rahil", adapter_key="emotibit").update(**NEW)


def to_emotibit(apps, schema_editor):
    Person = apps.get_model("people", "Person")
    Person.objects.filter(slug="rahil", adapter_key="fitbit-takeout").update(**OLD)


class Migration(migrations.Migration):
    dependencies = [("people", "0006_sessions")]
    operations = [migrations.RunPython(to_fitbit, to_emotibit)]
