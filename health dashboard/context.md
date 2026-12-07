# Health Dashboard: project context

A handoff document. Read it before changing anything: it records the decisions
the project has already made and why. It was rewritten for the file-based,
two-person version; an older version described a Google-API dashboard that no
longer exists.

## What this is

A local Django app for a university course (COEN 6322, AI for Wearable Health
Applications). It lets two teammates look at their **own** wearable heart-rate
data from **uploaded files**, and scores a chosen day with a model trained on the
public **WESAD** dataset (15 subjects).

- **Anas**: Fitbit Air, loaded from a Google Takeout export.
- **Rahil**: Fitbit Air too (migration `people.0007`, 2026-12-05), on the same
  Takeout CSV adapter and import path as Anas. Until his files are imported his
  pages show "No data uploaded yet." and no numbers.

Nothing is live. There is no Google sign-in, API, or network access. Everything is
behind an email-and-password login whose only job is to keep the two people's
profiles apart on one machine.

## The principles that define it

1. **Never pool the two people.** The devices differ and that is a confound. Every
   page is about one named person and shows their name and device in the top bar,
   with a Switch link. `people/repository.py` functions require a `Person` and
   raise on anything else; tests assert one person's page never contains
   another's numbers, name, device or dates.
2. **The model is trained on WESAD only; uploaded data is only scored.** No code
   path fits, tunes or saves a model on uploaded data. Guard tests
   (`people/fitguard.py`) patch every fit and save to raise while the upload and
   scoring flows run, and a source scan fails if an application module fits.
3. **Refuse to overclaim.** The day result (the "Days" tab; URLs still say
   `/arousal/`) always carries a caveat in the same
   template branch as its headline (a test asserts it for every label), plus the
   out-of-distribution evidence, the device and the reading spacing. There is no
   ground truth for personal days, so no accuracy is claimed for them.
4. **Solid vs dashed.** Values exactly as in the uploaded file are solid; values
   the app computes from the uploaded rows (daily averages, per-minute means,
   spacing, class shares) carry the `derived` class and are drawn dashed.
5. **No invented data.** A day or person with no readings says so; minutes with no
   readings are chart gaps, never bridged. Rahil's pages show no numbers.

## Sessions (people/sessions.py, the Sessions tab)

- A person records their own labelled sessions (`Session`: kind rest /
  stress_task / recovery / natural_stress, start and end entered in local time
  and stored in UTC, optional 1-5 rating, optional short note). Times that do not
  exist or happen twice on a daylight-saving day are refused; overlaps are refused.
- **Labels only grade.** The pre-declared rule is in `docs/SESSIONS_PROTOCOL.md`
  (and Amendment 2 of `wearable-ml/PRE_DECLARED.md`): shared windows from
  `health.arousal.window_features` (the one windowing implementation), labelled
  only when fully inside one session and starting >= 60 s after its start;
  primary score rest vs stress_task; >= 30 windows per class for a headline.
- Nothing in the dashboard fits a model. Days and sessions are scored only with
  the four frozen binary models of wearable-ml Amendment 8 (threshold, SVM, RF,
  MLP; `wearable-ml/models/final/`), loaded read-only by `health/final_models.py`,
  which refuses to score if any file's sha256 differs from the model card
  (`FINAL_MODELS_DIR` setting). The old in-memory default SVC
  (`health/wesad_binary.py`) and the 3-class `svm_hr_only.joblib` are no longer
  used. `HR_slope` is bpm per second against the reading times (the earlier
  per-reading slope was a unit bug). Tests run the flows under `fit_guard()`.
- The score renders only inside the block that starts with its caveat (OOD
  share, device, spacing, no CIs, one person). Export: `Session 1..N`, minutes
  since the first session, no dates, no notes.

## Accounts and access (members app)

- Django's built-in auth only; email is the login, stored lowercased in `username`
  and `email`. No custom user model, no extra auth libraries.
- `Person.owner` (one-to-one, SET_NULL) is the link; `ProfileClaim` is a request
  (pending, approved, rejected). **Sign-up only ever creates a pending claim** and
  never links; `people/links.py` is the only code that sets `owner`, and it refuses
  to replace an existing link or to link an already-linked account.
- Access (`members/access.py`, also enforced where a person is resolved in
  `people.views.person_page`): anonymous -> `/login/` except `/signup/` and
  `/login/`; staff see the chooser and every profile; a linked account is sent from
  `/` to its own profile and any other slug is a 404; an account with no link (or a
  pending claim) sees only `/waiting/`. Non-staff get 404 for `/admin/`.
- Login throttle (`members/throttle.py`): 5 failures per email then a 5-minute lock,
  cached under a hash of the email. Cookies HttpOnly + SameSite=Lax, CSRF on every
  POST, signed-in responses no-store, dummy email backend. Emails are never logged
  or shown to another account.
- Admin (`/admin/`): profiles (name, device, status, readings, linked email) and
  accounts (linked profile, pending claim, active, last login, filter, approve /
  reject / unlink actions). No password hashes, no heart-rate data, accounts cannot
  be created there. The first administrator is made with `createsuperuser`.
- Profile management (`/admin/profiles/`, `people/views_profiles.py`, staff only,
  in the app's own design rather than Django's admin skin): add a profile (name,
  slug from the name, device reader, device label; unique name ignoring case and
  unique slug) and delete one. The stock admin no longer adds or deletes profiles.
  The owner or staff can delete one local day or all data (keeping the profile)
  from the Import data page. `people/deletion.py` holds the rules: confirmation
  page with counts and the name typed back, POST + CSRF only, a SQLite online
  backup to `PROFILE_BACKUP_DIR` (`..\backups`) before anything goes, one
  transaction, a JSON line in `AUDIT_LOG_PATH` (`audit.log`, account id only, no
  email) written inside it, and the person's cached values cleared. The backup
  refuses to run inside a transaction (SQLite's backup would wait forever on the
  connection's own write lock), so its tests are TransactionTestCases.
  Deleting one day re-packs the one or two UTC rows it touches; with several
  device names on a row, the per-name counts are shared out proportionally (only
  the names are ever shown).

## Stack and constraints

Django, server-rendered templates, SQLite, no npm or build step, no webfonts,
Chart.js pinned from a CDN. Windows host; use `.venv\Scripts\python.exe`. Local
only: `ALLOWED_HOSTS` is `localhost` and `127.0.0.1`. Conventional Commits; every
commit leaves the suite green; never weaken a test to make a change pass (move or
delete the assertion and say so).

## Layout

```
people/            who the data belongs to, and everything about their readings
  models.py        Person, Recording, HeartRateDay (packed per UTC day)
  sources/         device adapters: fitbit_takeout.py, emotibit.py (stub)
  ingest.py        parse -> report -> dedupe -> store (command and page share it)
  spool.py         short-lived holding area between report and confirm
  repository.py    the only way to read readings; requires a Person
  derived.py       cache of computed values (DerivedValue), keyed by readings, rules, code, models
  session_upload.py  many labelled sessions from a CSV/Excel file: check, signed rows, confirm
  deletion.py      delete a profile, all its data, or one local day: backup, transaction, audit
  views_profiles.py  /admin/profiles/ (add, delete) and the data-delete confirmations
  links.py         approve / reject / unlink claims (the only writer of Person.owner)
  views.py         chooser, person pages, arousal; views_import.py: Import data tab
  xlsx.py          first sheet of a workbook -> the same CSV text, header-checked
  management/      import_heart_rate
members/           signup, login, logout, waiting page, throttle, access rules, admin
  sessions.py      labelled sessions: local->UTC, coverage, labelling rule, grading, export
health/            arousal.py: day scoring; final_models.py: frozen-model loader; wesad_results.py: Model page data
config/            settings, urls
templates/         base.html, people/*, health/_chart_scripts.html
static/            app.css, charts.js, theme.js
docs/              ETHICS_AND_PRIVACY.md, SESSIONS_PROTOCOL.md
```

## Data model and decisions

- Readings are stored **per UTC day** as packed arrays (uint32 second offsets,
  uint16 bpm x 10), because the source files are cut on UTC and a day at ~3 s is
  ~30,000 rows. Local days are assembled at read time in the person's timezone
  (default America/Toronto) from real midnights, so a daylight-saving day is 23
  or 25 hours.
- Re-importing is a no-op (SHA-256 per file per person) and overlapping files
  merge by timestamp. **Uploaded files are not retained**: they are parsed in the
  first request, and only the parsed readings wait (deleted on confirm, cancel or
  after an hour) for the Confirm click.
- The Import data tab accepts `.csv` / `.xlsx` (first sheet) by HEADER (exactly
  `timestamp`, `beats per minute`, `data source`; any other column refuses the file
  unread) and a `.zip` whose members are named `heart_rate_YYYY-MM-DD.csv` (others
  skipped unopened, nothing extracted to disk). There are caps on file size, file
  count and total uncompressed size. `DATA_UPLOAD_MAX_NUMBER_FILES` is raised
  globally (a global setting; this is the only route that takes files).
- A Takeout holds hundreds of unrelated files, some personal. The Fitbit reader
  accepts **by name** (`heart_rate_YYYY-MM-DD.csv`); everything else is skipped
  unopened. It refuses timestamps without a timezone rather than guessing.
- The EmotiBit reader is a stub, no longer used by any seeded profile (tests use
  a synthetic EmotiBit profile): any import shows "EmotiBit import is not available
  yet: it needs a sample export from Rahil." and saves nothing. Its docstring and
  his Import data page list what is needed from his export (layout, whether
  heart rate is present or only raw PPG, sampling rate, timestamp format and
  timezone, units, markers). Deriving heart rate from raw PPG would be a separate,
  declared decision.
- **Computed values are cached** (`people/derived.py`, table `DerivedValue`): each
  local day's summary and scorable-window count, each scored day, and the session
  grade. The key is a sha256 of the packed readings and sources of every UTC day
  involved, the timezone, the upper-case constants of `health.arousal` and
  `people.sessions`, the source of the computing modules, and (for model output)
  the verified model card. Any change recomputes; nothing is ever cleared by hand.
  Values are stored as exact JSON; `people/test_derived.py` checks cached equals
  fresh. Test stand-in models are never cached. Frozen-file hashes are memoised
  per (size, mtime, ctime), and `config/wsgi.py` warms the models at start-up.

## The arousal model

`health/arousal.py` loads the pipeline from the sibling **wearable-ml** project
(`WEARABLE_ML_DIR`), reading four files and writing none, and refuses any
scikit-learn other than 1.5.2. Windows are 60 s with a 30 s step, at least 10
readings each, anchored to local midnight; a day needs at least 60 such windows
(a constant the page prints). The pre-declared display rules (out-of-distribution
flag at 25% of windows outside the training range; class-dominance flag at 60%)
are in `wearable-ml/PRE_DECLARED.md`. The model is the saved 3-class
heart-rate-only SVM; its macro-F1 on WESAD under leave-one-subject-out is 0.499,
weak but above shuffled labels (0.332). WESAD has **15** subjects.

## Known gaps

- Only Anas's data exists. Rahil's depends on a sample export.
- The Fitbit's readings are device-smoothed (~2-3 s), the training data is
  beat-level (~77 values per window): the same feature names describe different
  measurements, and Anas's days are typically flagged out of distribution.
- `wearable-ml/scripts/05_apply_to_personal_data.py` (Pass 1) imported the old
  Google client and no longer works; its Pass 2 and the demo do not depend on it.
- The charts, pages, forms and the chooser's responsive layout were checked
  through the test client, the markup and the stylesheet, not in a browser.
- The admin actions and the access rules are tested through the test client; the
  first real login and approval have not been exercised by hand.

## Working on it

```
.venv\Scripts\python.exe manage.py createsuperuser        # once, with your email
.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
.venv\Scripts\python.exe manage.py test
.venv\Scripts\python.exe manage.py import_heart_rate anas "<Heart Rate folder>" --dry-run
```

Back up `db.sqlite3` before migrating a real database. Sample data lives in
`data-samples/` (gitignored); never copy real files into tests or fixtures: tests
build synthetic files with the real column names in `people/testing.py`.

## Where things stand (handoff, 2026-10-31)

Read this first in a new session. It records state that is not visible in the code.

### This repository (`health dashboard`)

- **Branch `course-file-mode`**, 22 commits on top of `master` (`master` is the old
  Google version, untouched). Working tree clean. Not pushed anywhere; no remote.
- **Tests: 356, all passing** (`manage.py test`, about 70 s).
- **Real database (`db.sqlite3`)** is migrated to `people.0006` (sessions table, empty):
  - Anas: 100 UTC days, 2,984,769 readings loaded from the Takeout Heart Rate folder
    (2026-07-15 to 2026-10-31 local). Rahil: no data (by design).
  - **0 accounts.** The old Google-created user row was removed by migration
    `people.0004`. Nobody can log in until the owner runs `createsuperuser`
    (username = their email). No claim exists yet.
- **Backups** (outside the repo, in `Health AI Project\backups\`):
  `db-pre-course-file-mode-20261031-184811.sqlite3` (before any file-mode migration,
  still has the Google tokens: treat as sensitive) and
  `db-pre-accounts-20261031-201913.sqlite3` (before the account tables) and
  `db-pre-sessions-20261031-213816.sqlite3` (before the sessions table).
- **Never edited:** `.env` (it still holds the old Google and Fernet values, which
  nothing reads any more; the owner may remove them and revoke the app at
  myaccount.google.com/permissions).
- The venv was made with `uv` and has no pip: install with
  `uv pip install --python .venv\Scripts\python.exe <package>`.
- The commit plan's "commit 14: remove admin" was dropped on purpose: the account
  feature needs `/admin/`.

### Next steps for this repository

1. Owner: `createsuperuser`, log in, check the chooser, Anas's pages, the arousal
   page and the Import data tab in a real browser (nothing was checked in a browser).
2. Exercise one real sign-up -> approve -> owner login by hand.
3. When Rahil's EmotiBit sample arrives: replace the stub in
   `people/sources/emotibit.py` (its docstring lists what is needed). Deriving heart
   rate from raw PPG would be a separate, declared decision.

### The sibling project (`../wearable-ml`), not touched in the dashboard work

- **Stage 1 done** (uncommitted files there: `PRE_DECLARED.md`, `demo/`, plus the
  untracked `README.md`): `python demo/run_demo.py` runs leave-one-subject-out for the
  binary (primary) and 3-class (secondary) tasks and scores one Fitbit day from the
  Takeout heart-rate files with the out-of-distribution caveat. 25 demo tests pass
  (`python -m unittest discover -s demo/tests`). `--save` writes a date-masked copy to
  `demo/out/` (gitignored).
- **`PRE_DECLARED.md`** holds the pre-registered plan and Amendment 1 (binary task
  drops the 60% dominance flag; made after seeing the 2026-10-30 demo output).
- **Stage 2 not started; waiting for the owner's go:** nested LOSO tuning, small MLP
  vs SVM, model x input resolution (beat-level vs ~3 s) heatmap, 5 seeds, bootstrap
  CIs over subjects, label-to-sampling alignment check when script 02 is re-run.
  Must be memory safe: one subject at a time, cache per-window series to `.npz`.
- **LLM comparison (ACT role) is planned only:** template baseline vs LLM feedback,
  rubric that rewards abstention on out-of-distribution days; only de-identified
  summary statistics may ever be sent out.
- `scripts/05_apply_to_personal_data.py` Pass 1 is broken (it imported the
  dashboard's removed Google client). Leave it unless asked.

### Working notes

- The machine runs low on memory: background servers have been killed before.
  Never load all WESAD pickles at once.
- The owner wants a plain-language report after each stage, with what was not
  verified stated outright, and approval before each next stage.
