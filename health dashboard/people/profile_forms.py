"""Adding a profile, on the staff admin page.

Name, slug, device reader and device label. The slug is filled from the name by
the page as you type, and from the name here if it is left empty, and can be
edited. Names and slugs are unique (names ignoring case), because a page is
always read by whose it is. The timezone keeps its default (America/Toronto);
it can be changed on the Django admin's profile page.
"""

from django import forms
from django.utils.text import slugify

from .models import Person
from .sources import ADAPTERS

DEFAULT_ADAPTER = Person.Adapter.FITBIT_TAKEOUT


def adapter_choices():
    """The device readers that exist, labelled as on the profile model."""
    labels = dict(Person.Adapter.choices)
    return [(key, labels.get(key, key)) for key in ADAPTERS]


class AddProfileForm(forms.ModelForm):
    class Meta:
        model = Person
        fields = ["display_name", "slug", "adapter_key", "device_label"]
        labels = {"display_name": "Name", "slug": "Slug", "adapter_key": "Device reader",
                  "device_label": "Device label"}
        help_texts = {
            "slug": "In the address, /p/<slug>/. Filled from the name; letters, "
                    "digits and hyphens.",
            "device_label": "Shown on every page, e.g. Fitbit Air.",
            "adapter_key": "How this profile's files are read.",
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["slug"].required = False
        self.fields["adapter_key"].choices = adapter_choices()
        self.fields["adapter_key"].initial = DEFAULT_ADAPTER

    def clean_display_name(self):
        name = " ".join(self.cleaned_data["display_name"].split())
        if not name:
            raise forms.ValidationError("Enter a name.")
        if Person.objects.filter(display_name__iexact=name).exists():
            raise forms.ValidationError("A profile named {} already exists.".format(name))
        return name

    def clean_slug(self):
        slug = self.cleaned_data.get("slug") or ""
        if not slug:
            slug = slugify(self.data.get("display_name", ""))
        if not slug:
            raise forms.ValidationError("Enter a slug: letters, digits and hyphens.")
        if Person.objects.filter(slug=slug).exists():
            raise forms.ValidationError("The slug {} is already used.".format(slug))
        return slug
