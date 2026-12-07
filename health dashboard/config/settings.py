"""Django settings for the personal health dashboard."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def env(name, default=None, required=False):
    value = os.environ.get(name, default)
    if required and not value:
        raise RuntimeError(
            f"Missing required environment variable {name!r}. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


SECRET_KEY = env("DJANGO_SECRET_KEY", required=True)
DEBUG = env("DJANGO_DEBUG", "False").lower() in {"1", "true", "yes"}
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "health",
    "people",
    "members",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    # After authentication, because it asks whether the request is signed in.
    "members.middleware.NoStoreForSignedIn",
    "members.access.AccessControl",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"

# The API reports civil times in the device's own timezone (observed:
# startUtcOffset "-14400s", i.e. UTC-4 / America/New_York in DST). The day-window
# maths has to resolve "today" in that same zone, so this is set deliberately
# rather than left on UTC and happening to agree with the host clock.
TIME_ZONE = env("DJANGO_TIME_ZONE", "America/New_York")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ---------------------------------------------------------------------------
# The frozen WESAD models (wearable-ml PRE_DECLARED.md Amendment 8)
# ---------------------------------------------------------------------------
# Personal data are scored only with the four models frozen in a SEPARATE
# project, "wearable-ml": models/final/ holds threshold.json, svm.joblib,
# rf.joblib, mlp.joblib and model_card.json (hashes, hyperparameters and the
# WESAD evidence). health/final_models.py reads them read-only and refuses to
# score if any file's sha256 differs from the card. The Model page also reads
# the WESAD result files under eval/results/ in that project, read-only.
#
# The models are referenced in place rather than copied in here on purpose: one
# copy means a refit cannot leave the dashboard silently serving stale models.
# If the path does not exist, the scoring pages show an error instead of scores.
WEARABLE_ML_DIR = env("WEARABLE_ML_DIR", str(BASE_DIR.parent / "wearable-ml"))
FINAL_MODELS_DIR = env("FINAL_MODELS_DIR", str(Path(WEARABLE_ML_DIR) / "models" / "final"))

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": "INFO"},
    "loggers": {
        "people": {"level": "DEBUG" if DEBUG else "INFO"},
        "health": {"level": "DEBUG" if DEBUG else "INFO"},
    },
}

# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------
# Files wait here, under a random token, between the validation report and the
# confirmation. Deleted on confirm, on cancel, or when an hour old. Gitignored.
UPLOAD_SPOOL_DIR = BASE_DIR / "uploads_tmp"

# Django's default of 100 files per request would refuse the Heart Rate folder of
# a real Takeout export, which holds about a hundred daily files.
DATA_UPLOAD_MAX_NUMBER_FILES = 1000

# Total size of one upload. The Heart Rate folder is ~110 MB; the whole export is
# over a gigabyte and is refused with a message asking for only the folder.
MAX_UPLOAD_BYTES = 600 * 1024 * 1024

# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------
# Django's own auth only: email is the login (stored lowercased in username and
# email). The account system exists only to keep two people's profiles apart on
# one machine; it is not a service.
LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"

# Session and CSRF cookies: not readable by scripts, not sent on cross-site
# requests. (Both are Django's defaults; set explicitly so they cannot drift.)
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
CSRF_COOKIE_HTTPONLY = True
CSRF_COOKIE_SAMESITE = "Lax"

# No mail server exists and nothing is ever sent: sign-up does not verify the
# address. The dummy backend makes that true even if some code tried to send.
EMAIL_BACKEND = "django.core.mail.backends.dummy.EmailBackend"

# Under the test runner only: a fast password hasher, so the many synthetic accounts
# the tests create do not each spend a third of a second hashing. Real runs keep
# Django's default (PBKDF2).
import sys  # noqa: E402

if "test" in sys.argv:
    PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]


# ---------------------------------------------------------------------------
# Deleting profiles and data (people/deletion.py)
# ---------------------------------------------------------------------------
# Every delete first copies the whole database here, as
# db-pre-delete-<profile>-<timestamp>.sqlite3, next to the earlier manual backups
# and outside the repository. A delete whose backup fails does not happen.
PROFILE_BACKUP_DIR = BASE_DIR.parent / "backups"

# One JSON line per delete: when, the account id (never an email), what, counts,
# and the backup's path. The admin page shows the newest entries. Gitignored.
AUDIT_LOG_PATH = BASE_DIR / "audit.log"
