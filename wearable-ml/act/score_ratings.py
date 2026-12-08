"""Score the filled ACT rating sheet against the private key.

    python -m act.score_ratings [sheet.xlsx] [key.csv]

Defaults are the files in act/review/. Prints, per arm and per arm x format:
n, mean and SD of usefulness, share marked incorrect, count per problem type,
and every message with a problem (to pick failure cases for the report).
"""

import csv
import os
import statistics
import sys
from collections import Counter, defaultdict

from openpyxl import load_workbook

from . import config

REVIEW = os.path.join(config.ACT_DIR, "review")
SHEET = os.path.join(REVIEW, "ACT_rating_sheet_Rahil.xlsx")
KEY = os.path.join(REVIEW, "ACT_rating_key_PRIVATE.csv")
PROBLEMS = ["none", "wrong number", "claim not in data", "unnecessary caution",
            "missing caution", "too long", "other"]


def load(sheet_path, key_path):
    with open(key_path, encoding="utf-8", newline="") as handle:
        key = {r["ID"]: r for r in csv.DictReader(handle)}
    ws = load_workbook(sheet_path, data_only=True)["Messages"]
    rows, unrated = [], []
    for rid, _summary, message, use, correct, problem, comment in ws.iter_rows(
            min_row=2, max_col=7, values_only=True):
        if rid is None:
            continue
        if rid not in key:
            raise SystemExit("ID {} is not in the key".format(rid))
        if use is None or correct is None:
            unrated.append(rid)
            continue
        rows.append({"id": rid, "arm": key[rid]["arm"], "format": key[rid]["format"],
                     "message": message, "use": int(use),
                     "correct": str(correct).strip().upper(),
                     "problem": (str(problem).strip().lower() if problem else ""),
                     "comment": comment or ""})
    return rows, unrated


def block(title, rows):
    print("\n== {} (n={})".format(title, len(rows)))
    if not rows:
        return
    scores = [r["use"] for r in rows]
    sd = statistics.stdev(scores) if len(scores) > 1 else float("nan")
    wrong = sum(r["correct"] == "N" for r in rows)
    print("usefulness: mean {:.2f}, SD {:.2f}".format(statistics.mean(scores), sd))
    print("marked incorrect: {}/{} = {:.0%}".format(wrong, len(rows), wrong / len(rows)))
    counts = Counter(r["problem"] or "(blank)" for r in rows)
    print("problem types: " + ", ".join("{} {}".format(p, counts.get(p, 0)) for p in PROBLEMS)
          + ("" if "(blank)" not in counts else ", (blank) {}".format(counts["(blank)"])))


def has_problem(r):
    return r["correct"] == "N" or r["problem"] not in ("none",)


def main(argv):
    sheet = argv[1] if len(argv) > 1 else SHEET
    key = argv[2] if len(argv) > 2 else KEY
    rows, unrated = load(sheet, key)
    if unrated:
        print("WARNING: {} unrated rows skipped: {}".format(len(unrated), ", ".join(unrated)))
    by_arm, by_cell = defaultdict(list), defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
        by_cell[(r["arm"], r["format"])].append(r)
    for arm in sorted(by_arm):
        block("arm: " + arm, by_arm[arm])
    for cell in sorted(by_cell):
        block("arm x format: {} / {}".format(*cell), by_cell[cell])
    print("\n== messages with a problem (correct=N or problem type not 'none')")
    for r in sorted((r for r in rows if has_problem(r)), key=lambda r: r["id"]):
        print("\n{} | arm {} | format {} | usefulness {} | correct {} | {}".format(
            r["id"], r["arm"], r["format"], r["use"], r["correct"], r["problem"] or "(blank)"))
        print("  message: " + r["message"])
        if r["comment"]:
            print("  comment: " + r["comment"])


if __name__ == "__main__":
    main(sys.argv)
