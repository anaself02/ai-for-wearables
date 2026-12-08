# Health Dashboard (course project viewer)

A local, file-based viewer for two people's wearable heart-rate data, built for
COEN 6322 (AI for Wearable Health Applications).

- Two participants, each collecting only on themselves, both with one Fitbit Air
  (Google Takeout export): **Anas** and **Rahil**. No EmotiBit was used; its
  adapter stays in the code only for a possible future profile.
- Data comes from **uploaded files**. There is no Google sign-in, no API and no
  network access to any health service.
- The two people's data is **never pooled**. Every page is about one named
  person and shows their name and device in the top bar, so a result is never
  mistaken for another person's.
- Four models trained on the public **WESAD** dataset (a heart-rate threshold,
  SVM, random forest and MLP) are applied to a chosen day of a person's data.
  **The models are trained on WESAD only; uploaded data is only scored**, never
  used to train, tune or fine-tune anything.

Django, server-rendered templates, SQLite, no npm and no build step. Local only:
`ALLOWED_HOSTS` is `localhost` and `127.0.0.1`.

## Run it

Windows, from this folder:

```
.venv\Scripts\python.exe manage.py migrate
.venv\Scripts\python.exe manage.py createsuperuser     # once; use your EMAIL as the username
.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

Open http://127.0.0.1:8000 and log in. The only value `.env` needs is
`DJANGO_SECRET_KEY` (see `.env.example`).

## Accounts

Everything is behind a login. The account system exists only to keep the two
people's profiles apart on one machine.

- **You (administrator):** `createsuperuser` makes the first one; use your email as
  the username, because the login form takes an email. Administrators see the
  person chooser and can open any profile.
- **A teammate:** goes to `/signup/`, gives an email and password and picks "Which
  profile are you?". That only creates a **pending claim**. No email is sent.
- **Approve a claim:** log in, open `/admin/`, go to *Users*, tick the account (the
  *pending claims* filter finds it), and choose *Approve the selected accounts'
  pending claims*. Until then they see only a waiting page. The same list can
  reject a claim or unlink an account.
- **Linked accounts** see only their own profile; any other profile is a 404.

## Add a person's data

From a Google Takeout, take the `heart_rate_YYYY-MM-DD.csv` files from
`Takeout/Google Health/Physical Activity_GoogleData/Heart Rate/`.

- **Command line:** `manage.py import_heart_rate anas "<path to that folder>"`
  (add `--dry-run` to see the report without storing anything).
- **Browser:** open the person's page and use the **Import data** tab. It takes
  a `.csv`, an `.xlsx` (first sheet) or a `.zip`, several at once.

Both use the same code: files are parsed into a plan, a validation report is
shown (what was read, what was skipped and why, row counts, UTC and local date
range, timezone assumed, device names found), and nothing is stored until it is
confirmed. Loading the same file again changes nothing (same SHA-256), and
overlapping files are merged by timestamp. Only files named
`heart_rate_YYYY-MM-DD.csv` are opened; every other file in a Takeout (profile,
location, security) is skipped without being read. Original files are not kept.

Both profiles use the same Fitbit Takeout reader. An EmotiBit reader
(`people/sources/emotibit.py`) is still a placeholder and is not used by either
profile.

## Pages

| URL | What |
|---|---|
| `/` | Choose whose data to view (administrators; others go to their own profile) |
| `/signup/`, `/login/`, `/logout/` (POST) | Accounts |
| `/admin/` | Who is linked to which profile; approve, reject, unlink |
| `/admin/profiles/` | Add a profile; delete one with everything it holds; recent deletions |
| `/p/<slug>/import/` | Import data; delete one local day, or all data but the profile |
| `/p/<slug>/` | One person's overview |
| `/p/<slug>/heart-rate/` | Daily average, minimum and maximum over 7, 30 or 90 days |
| `/p/<slug>/heart-rate/day/<date>/` | One local day as per-minute means |
| `/p/<slug>/raw/` and `/raw/<date>/` | The files loaded and the rows as loaded |
| `/p/<slug>/arousal/` | Score a chosen day with the four frozen WESAD models |
| `/p/<slug>/model/` | The frozen models' model card, their WESAD evidence and the caveats |
| `/p/<slug>/sessions/` | Labelled sessions (add, upload, export) used only to grade the models |

Values exactly as in the uploaded file are drawn solid. Values the app computes
(daily averages, per-minute means, spacing, shares) are drawn **dashed**.

## Uploading labelled sessions

The Sessions page (owner or staff) takes many labelled periods from a file, next
to the one-at-a-time "Add a session" form. **Upload labelled sessions (CSV or
Excel)** reads a `.csv` (commas or semicolons) or the first sheet of an `.xlsx`;
**Download template** gives a header and two example rows.

- Columns, in any case, extra ones ignored: `date_local`, `start_local`, `end_local`
  (HH:MM in the profile's timezone) **or** `start_utc`, `end_utc` (ISO with Z; if
  both are present UTC is used and the two must agree); `kind` (`rest`,
  `stress_task`, `recovery`, `natural_stress`; "Stress task" also works);
  optional `rating_1_5` and `note`. The synthetic week's `*_SYNTHETIC_sessions.csv`
  files are accepted as they are.
- **Check** validates every row with the add form's rules (daylight-saving times
  refused, end after start, at most 12 hours, kind, rating 1-5, no overlap with
  stored sessions or between rows) and shows one status per row: OK, an error with
  its reason, or already stored (same start, end and kind). Nothing is saved.
- **Confirm** saves only the OK rows, validated again at that moment, in one
  transaction and one bulk insert, then refreshes the cached grade once. It shows
  "N added, M skipped" with the reasons, and writes one line to `audit.log`
  (counts only, never a note). The same file twice adds nothing.
- The file is not kept: the checked rows travel in the confirm form, signed, and
  expire after an hour. POST only, CSRF protected.
- A hundred rows take about a tenth of a second to check and under a second to
  save with the grade refreshed (real models, a profile with a week of readings).

## Deleting data

Every delete (a profile on `/admin/profiles/`, all of a profile's data or one
local day on its Import data page) shows exactly what goes, needs the profile's
name typed back, and is a POST with a CSRF token. Before anything is deleted the
whole database is copied to `..\backups\db-pre-delete-<profile>-<timestamp>.sqlite3`
(the repository's `backups/` folder, git-ignored; a failed copy deletes nothing); the delete is one transaction; a line goes to
`audit.log` (when, account id, what, counts, backup). Deleting a profile keeps the
accounts. Deleting one day keeps its sessions, and removes the import records that
overlap it so the same files can be imported again.

## The model

`health/final_models.py` loads the four frozen models (HR_mean threshold, SVM,
random forest, MLP) from `wearable-ml/models/final/` (`FINAL_MODELS_DIR`, default
`<WEARABLE_ML_DIR>/models/final`, with `WEARABLE_ML_DIR` defaulting to
`../wearable-ml`), read-only. Before anything is unpickled, the sha256 of every
file is compared with `model_card.json`; a missing or altered file, a different
feature list or a different scikit-learn version (the card pins 1.5.2) raises
`FinalModelsUnavailable` and nothing is scored. `health/arousal.py` computes the
five heart-rate features (HR_mean, HR_std, HR_min, HR_max, HR_slope) per 60 s
window and calls `predict` on each model. Results always carry a caveat: the model was trained on laboratory stress, has no
"none of these" class, and a consumer device's smoothed readings are measurably
out of distribution. Each result prints the device and the spacing between its
readings, and the four models are shown side by side without naming a winner.

## Tests

```
.venv\Scripts\python.exe manage.py test
```

All readings in tests are synthetic.
