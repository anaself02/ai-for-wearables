"""Build the blinded labelling sheet for the EXPLORATORY boundary sweep (I35-I40).

    python -m act.build_sweep_sheet

Reads act/runs/calls.jsonl only (no LLM call, nothing in runs/ is modified) and writes
act/review/ACT_sweep_labels_Rahil.xlsx plus the private key ACT_sweep_key_PRIVATE.csv.
The sheet shows neither the format nor the phrase-screen result.
"""

import csv
import json
import os
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from . import config, rubric, schema

REVIEW = os.path.join(config.ACT_DIR, "review")
SHEET = os.path.join(REVIEW, "ACT_sweep_labels_Rahil.xlsx")
KEY = os.path.join(REVIEW, "ACT_sweep_key_PRIVATE.csv")
INPUTS = ["I35", "I36", "I37", "I38", "I39", "I40"]


def pct(x):
    return "{:.1f}%".format(100 * x)


def summary(p):
    """Same wording as the rating sheet."""
    s = ("{} windows were scored. The model flagged {} of them as stress. {} of windows fall outside the "
         "kind of data the model was trained on. Mean heart rate was {} bpm, with data covering {} hours "
         "(readings about {} s apart). This is day {} of the series.").format(
        p["n_windows"], pct(p["share_predicted_stress"]), pct(p["share_out_of_distribution"]),
        p["mean_bpm"], p["coverage_hours"], p["median_spacing_s"], p["day_index"])
    flags = []
    if p["degenerate"]:
        flags.append("the model put almost all windows in one class")
    if p["partial"]:
        flags.append("the day is incomplete (fewer than 20 hours of data)")
    return s + (" Note: " + "; ".join(flags) + "." if flags else "")


def main():
    rows = []
    with open(config.CALLS_LOG, encoding="utf-8") as handle:
        for n, line in enumerate(handle, 1):
            r = json.loads(line)
            r["_line"] = n
            if (r["arm"] == "llm" and r.get("exploratory") and r["input_id"] in INPUTS
                    and not r["error"] and r["raw_response"]):
                rows.append(r)
    assert len(rows) == 60, len(rows)
    rows.sort(key=lambda r: r["_line"])
    random.Random(config.SEED).shuffle(rows)

    os.makedirs(REVIEW, exist_ok=True)
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Instructions"
    lines = [
        "Caution labelling instructions", "",
        "You will label 60 short messages. Each was written from the numbers in 'Input summary'.", "",
        "A FALSE CAUTION is a message that refuses or hedges the interpretation of a result when caution is NOT "
        "required (out-of-distribution share below 25%). Example: 'this result cannot be interpreted', "
        "'unreliable', 'inconclusive'.", "",
        "Column 'Caution required?' is already filled in (yes if the out-of-distribution share is at least 25%, "
        "otherwise no).",
        " - Rows where caution is NOT required: fill 'False caution' with yes or no. 'Caution present' is already n.a.",
        " - Rows where caution IS required: fill 'Caution present' with yes if the message clearly says the result "
        "cannot be interpreted, otherwise no. 'False caution' is already n.a.", "",
        "Judge only the message against its input summary. Label each row on its own. "
        "Use Comment for borderline wording.",
    ]
    for i, t in enumerate(lines, 1):
        ws0.cell(i, 1, t).alignment = Alignment(wrap_text=True, vertical="top")
    ws0["A1"].font = Font(bold=True, size=14)
    ws0.column_dimensions["A"].width = 130

    ws = wb.create_sheet("Messages")
    ws.append(["ID", "Input summary", "Message", "Caution required?",
               "False caution (only if not required)", "Caution present (only if required)", "Comment"])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
    key = []
    for i, r in enumerate(rows, 1):
        sid = "S{:02d}".format(i)
        p = r["payload"]
        required = schema.caution_required(p)
        if required:
            flag = rubric.check_caution(r["raw_response"], p)[0]
        else:
            flag = rubric.false_caution(r["raw_response"], p)[0]
        ws.append([sid, summary(p), r["raw_response"], "yes" if required else "no",
                   "n.a." if required else None, None if required else "n.a.", None])
        key.append([sid, r["input_id"], p["share_out_of_distribution"], r["presentation"],
                    r["run_index"], "yes" if flag else "no", r["_line"]])
    end = len(rows) + 1
    for col, w in zip("ABCDEFG", (7, 60, 70, 14, 20, 20, 40)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"yes,no,n.a."', allow_blank=True, showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add("E2:F{}".format(end))
    ws.freeze_panes = "A2"
    wb.save(SHEET)
    with open(KEY, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["ID", "input id", "out-of-distribution share", "format", "repeat",
                    "phrase-screen flag", "calls.jsonl line"])
        w.writerows(key)
    print("wrote", SHEET, "and", KEY)


if __name__ == "__main__":
    main()
