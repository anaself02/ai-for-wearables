# Ethics and privacy

Covers the dashboard in this repository, which holds the data, and the
`wearable-ml` project, which trains the model on public data only.

## 1. Who is involved, and why

Two people, both course teammates, each the subject of **their own** data only:

- **Anas** and **Rahil**, who both used one Fitbit Air. No EmotiBit was used.

Nobody's data is collected by anyone else, and nobody else's data is in the app.
Each teammate has agreed to their own data being used for this graded course
project. Data is used to look at the structure of consumer-wearable heart rate,
and to *score* it with a model trained elsewhere. It is not used for anything
else.

Profile labels are first names only. No surname, birthday or location is stored
anywhere. The one personal identifier the app does hold is an account's **email
address**, only so that person can log in; see section 9.

## 2. What is stored

For each person, the **heart-rate readings** from the uploaded files (time and
beats per minute) packed per UTC day, plus a record per file: its name, SHA-256,
row count, time range, the device name found in it, and the timezone assumed.
**The uploaded files themselves are not kept**; the owner keeps the originals.

A short-lived holding area (`uploads_tmp/`, gitignored) holds a file between the
validation report and the confirmation. It is deleted on confirm, on cancel, or
when an hour old.

The database (`db.sqlite3`) and `data-samples/` are gitignored. Neither is ever
committed.

## 3. What is not read

A Google Takeout holds hundreds of unrelated files, including a profile (name,
email, birthday), device lists, location folders and security data. The loader
accepts files **by name** (`heart_rate_YYYY-MM-DD.csv`) and every other file is
skipped without being opened, including inside a zip. Tests assert that decoy
files are never opened.

## 4. No Google connection

There is no Google sign-in, OAuth client, token storage or API access. An earlier
version signed in with Google and stored encrypted tokens; that code, its tables
and the user rows it created were removed, and a migration drops the old tables
so tokens do not linger on an existing database. The app makes no outbound
network requests.

## 5. Local only

The app runs on `localhost` / `127.0.0.1` (`ALLOWED_HOSTS` is those two names).
It is not deployed and has no remote-access features. Nothing is sent to any
external service, and no email is ever sent: there is no mail server and the
email backend is the dummy one.

## 6. Machine learning

The models are trained **only on the public WESAD dataset** (15 subjects, in a
laboratory): a heart-rate threshold, an SVM, a random forest and an MLP, frozen
in `wearable-ml/models/final/`. Before anything is loaded, the sha256 of every
file is checked against the model card, and nothing is scored if one differs.
Uploaded data is **only scored**: no code path fits, tunes or
fine-tunes on it. Tests run the upload and scoring flows with every fit and save
patched to raise, and a source scan fails if an application module fits or saves
a model.

The model is **not a medical device and not a validated stress detector**. It
was trained on laboratory-induced stress, has no "none of these" class, and a
consumer device's smoothed readings sit measurably outside its training
distribution. Every result prints a caveat and the device and spacing of the
readings; where the day is out of distribution or the predictions are degenerate
the page says the class shares are not interpretable. There is no ground truth
for anyone's real days, so no accuracy is claimed for uploaded data.

## 7. Why the two people are never combined

Both people used one Fitbit Air, but their data is still never pooled: results
from one person say nothing about the other. Every page is
scoped to one named person, shows their name and device, and the code that reads
readings refuses to run without naming the person. Tests assert that one
person's page never contains another's numbers, name, device or dates.

## 8. Importing files

Each profile has an **Import data** tab, visible only to that profile's owner and
to administrators. It accepts a `.csv`, an `.xlsx` (first sheet) or a `.zip`.
A loose file is judged by its header, which must be exactly the three Fitbit
heart-rate columns; any other column refuses the file before a data row is read,
and none of those columns is ever read, stored or shown. In a zip only members
named `heart_rate_YYYY-MM-DD.csv` are read; everything else is skipped unopened. A
zip is read in memory and never extracted to disk, and there are caps on file size,
file count and total uncompressed size. A validation report is shown first and
nothing is saved until it is confirmed. **The uploaded files are not kept**: only
the parsed readings wait for the confirmation, and they are deleted when it is
confirmed, cancelled, or an hour old. Both profiles use the same Fitbit reader.

## 9. Accounts

**The account system exists only to separate two people's profiles on one
machine.** It is not a service, has no public sign-up and no remote access.

- Django's built-in auth only; the email is the login, stored lowercased. Signing
  up asks for an email, a password and which profile you are, and creates a
  **pending claim**: it never links the account to a profile. An administrator
  must approve the link before any data is visible. No email is sent or verified.
- Until a link is approved, an account sees only a waiting page. A linked account
  can open only its own profile (any other profile returns 404); administrators can
  open any profile. Each profile has one account and each account one profile.
- Emails are personal data. They are stored only in the local database
  (`db.sqlite3`, gitignored), are never written to a log, never put in the login
  throttle's cache (which is keyed by a hash), and are never shown to another
  account. Only an administrator sees them, in the admin site.
- Passwords are hashed by Django and never shown anywhere, including the admin,
  which does not display password hashes and cannot create accounts. The first
  administrator is created by the owner with `createsuperuser`; no account or
  password is created by code, migrations, fixtures or commands.
- Login is throttled (5 failed attempts per email, then a 5-minute lock), cookies
  are HttpOnly and SameSite=Lax, every POST needs a CSRF token, and signed-in
  responses are marked no-store.
- Erasing an account is deleting it in the admin: its profile link is removed and
  the profile's readings are untouched.
- Erasing a person's data: the person (on their Import data page) or an
  administrator can delete one local day or all of the profile's data, keeping the
  profile; an administrator can delete a whole profile on `/admin/profiles/`, which
  keeps the accounts and removes only their link. Each delete lists what it removes,
  needs the profile's name typed back, first copies the whole database to
  `backups/` next to the project folders (the repository's `backups/`, git-ignored; those copies still hold the deleted data and
  must be removed by hand for the erasure to be complete), runs in one transaction,
  and appends a line to a local audit log (`audit.log`, gitignored) that names the
  account by its id, not its email.

## 10. Sessions (a person's own labels)

A person may record **their own** labelled sessions (rest, a timed arithmetic
task, recovery, or a naturally stressful moment), run only on themselves and
stopped at any time if uncomfortable (`docs/SESSIONS_PROTOCOL.md`). Sessions are
stored for that person only and are visible only to them and administrators.

- The labels are used **only to grade** the WESAD-trained models. They are never
  used to train, tune, calibrate, set a threshold or adapt anything; the four
  binary models were frozen on WESAD only (wearable-ml `PRE_DECLARED.md`
  Amendment 8) and are loaded read-only, and tests run the sessions flow with
  every fit and save patched to raise.
- The optional free-text **note stays local**: it lives only in `db.sqlite3`, is
  shown only in that person's own list, and is never logged, exported or sent to
  any external service.
- The export replaces dates with "Session 1..N" and minutes relative to the
  first session, and contains no notes. Results from one person do not
  generalise, and no confidence interval is claimed.

## 11. What this is not

- Not a commercial product, not deployed, not handling anyone else's data.
- PIPEDA and Quebec Law 25 do not bind a personal course project, but their
  principles shape it: purpose limitation (course use only), data minimisation
  (heart rate only, nothing else read), consent (between teammates), and
  erasure (delete `db.sqlite3` and `uploads_tmp/`).
