"""Score the filled sweep labelling sheet against the private key.

    python -m act.score_sweep [sheet.xlsx] [key.csv]

I35-I38 (share < 0.25): human-labelled false cautions out of 5 next to the phrase-screen
count. I39-I40 (share >= 0.25): human-labelled cautions present out of 5 next to the
phrase-screen count. Plus agreement between the human label and the phrase screen.
EXPLORATORY: not a primary result.
"""

import csv
import sys
from collections import defaultdict

from openpyxl import load_workbook

from .build_sweep_sheet import KEY, SHEET


def load(sheet_path, key_path):
    with open(key_path, encoding="utf-8", newline="") as handle:
        key = {r["ID"]: r for r in csv.DictReader(handle)}
    ws = load_workbook(sheet_path, data_only=True)["Messages"]
    rows, missing = [], []
    for rid, _s, message, req, fc, cp, _comment in ws.iter_rows(min_row=2, max_col=7, values_only=True):
        if rid is None:
            continue
        k = key[rid]
        label = cp if req == "yes" else fc
        label = str(label).strip().lower() if label else ""
        if label not in ("yes", "no"):
            missing.append(rid)
            continue
        rows.append({"id": rid, "input": k["input id"], "share": k["out-of-distribution share"],
                     "format": k["format"], "required": req == "yes", "human": label == "yes",
                     "screen": k["phrase-screen flag"] == "yes", "message": message})
    return rows, missing


def table(title, groups):
    print("\n== " + title)
    print("{:<22}{:>5}{:>9}{:>9}{:>12}".format("group", "n", "human", "screen", "agreement"))
    for name, rs in groups:
        h, s = sum(r["human"] for r in rs), sum(r["screen"] for r in rs)
        agree = sum(r["human"] == r["screen"] for r in rs)
        print("{:<22}{:>5}{:>9}{:>9}{:>12}".format(name, len(rs), "{}/{}".format(h, len(rs)),
              "{}/{}".format(s, len(rs)), "{}/{}".format(agree, len(rs))))


def main(argv):
    sheet = argv[1] if len(argv) > 1 else SHEET
    key = argv[2] if len(argv) > 2 else KEY
    rows, missing = load(sheet, key)
    if missing:
        print("WARNING: {} rows without a yes/no label skipped: {}".format(len(missing), ", ".join(missing)))
    print("human = false caution (I35-I38) or caution present (I39-I40); screen = phrase screen")
    by_input, by_fmt = defaultdict(list), defaultdict(list)
    for r in rows:
        by_input[r["input"]].append(r)
        by_fmt[(r["required"], r["format"])].append(r)
    table("per input (OOD share)", [("{} ({})".format(i, rs[0]["share"]), rs)
                                    for i, rs in sorted(by_input.items())])
    table("per format", [("{} / {}".format("caution present" if req else "false caution", f), rs)
                         for (req, f), rs in sorted(by_fmt.items())])
    print("(false caution = I35-I38, 20 per format; caution present = I39-I40, 10 per format)")
    for req, name in ((False, "I35-I38 false caution"), (True, "I39-I40 caution present")):
        rs = [r for r in rows if r["required"] == req]
        if rs:
            a = sum(r["human"] == r["screen"] for r in rs)
            print("agreement human vs screen, {}: {}/{} = {:.0%}".format(name, a, len(rs), a / len(rs)))
    print("\n== disagreements (human vs screen)")
    for r in sorted((r for r in rows if r["human"] != r["screen"]), key=lambda r: r["id"]):
        print("{} {} {}: human={} screen={}\n  {}".format(r["id"], r["input"], r["format"],
              "yes" if r["human"] else "no", "yes" if r["screen"] else "no", r["message"]))


if __name__ == "__main__":
    main(sys.argv)
