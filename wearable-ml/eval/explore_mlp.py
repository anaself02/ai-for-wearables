"""EXPLORATORY MLP convergence check (PRE_DECLARED.md Amendment 7a; binary task only).

    python -m eval.explore_mlp plan                    units and what is already done
    python -m eval.explore_mlp timing                  one outer fold, seed 0, nested binary
    python -m eval.explore_mlp nested [--seeds 0,1]    nested LOSO, MLP max_iter=2000
    python -m eval.explore_mlp interaction [--seeds]   R1s, R2, R1stoR2 with the same MLP
    python -m eval.explore_mlp report                  summaries, contrasts, comparison table

The only change from Amendments 4 and 5 is max_iter=2000 for the MLP. It is set as a
one-value grid entry (clf__max_iter), so the grid points, their order (ties go to the
first point), the folds, seeds, oversampling, features and bootstrap are those of
nested.run / cross.run, which are reused unchanged. SVM, RF and the baselines are not
re-run: their pre-declared fold rows are read (never written) from eval/out/partial/
and eval/out/resolution/partial/.

Everything is written under eval/explore/mlp_maxiter2000/ only: partial/ (one JSON per
unit, reused on the next call when the code hash matches: resume), predictions/,
the result CSVs, comparison.md and manifest.json. A partial made by other code is
refused; there is no option to overwrite it. Nothing is appended to EXPERIMENTS.md.

Per fit, the number of iterations is recorded: for every inner fit (grid point x inner
fold) through an extra scorer on the grid search, and for every outer refit from the
fitted network. A fit converged when it stopped before max_iter.
"""

import argparse
import hashlib
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest import mock

import numpy as np
from sklearn.model_selection import GridSearchCV

from . import config, cross, folds, metrics, nested, resolution
from .data import features_sha256, load_table, sha256
from .run_eval import manifest, pooled_macro_f1, write_csv

TASK = "binary"
MODEL = "mlp"
MAX_ITER = 2000
GRID = dict(config.GRIDS[MODEL], clf__max_iter=[MAX_ITER])
OUT = os.path.join(config.EVAL_DIR, "explore", "mlp_maxiter{}".format(MAX_ITER))
REFERENCE_NESTED = os.path.join(config.OUT_DIR, "partial")
REFERENCE_INTERACTION = os.path.join(config.OUT_DIR, "resolution", "partial")
METRICS = ("macro_f1", "balanced_accuracy", "auroc")
CODE_FILES = ("config.py", "data.py", "folds.py", "metrics.py", "models.py", "nested.py",
              "cross.py", "resolution.py", "explore_mlp.py")


# ---------------------------------------------------------------------------
# iterations per fit
# ---------------------------------------------------------------------------

def n_iter_scorer(estimator, X=None, y=None):
    """Iterations the fitted MLP ran (an extra 'score' so the grid search reports it per fit)."""
    return float(estimator.named_steps["clf"].mlp_.n_iter_)


_SEARCHES = []


class RecordingSearch(GridSearchCV):
    """GridSearchCV that also scores n_iter per inner fit and keeps the matrix.

    Selection is unchanged: refit stays on f1_macro, the extra scorer only reports."""

    def fit(self, X, y=None, **params):
        self.scoring = dict(self.scoring, n_iter=n_iter_scorer)
        super().fit(X, y, **params)
        r = self.cv_results_
        _SEARCHES.append({
            "params": [{k: nested._plain(v) for k, v in p.items()} for p in r["params"]],
            "n_iter": [[int(r["split{}_test_n_iter".format(i)][j]) for i in range(self.n_splits_)]
                       for j in range(len(r["params"]))]})
        return self


@contextmanager
def recording(fits):
    """Patch the grid search of nested/cross while a unit runs; fill `fits` per outer fold."""
    del _SEARCHES[:]

    def on_fitted(test_subject, fitted, train_index, test_index):
        search = _SEARCHES[-1] if _SEARCHES else {"params": [], "n_iter": []}
        del _SEARCHES[:]
        inner = [n for row in search["n_iter"] for n in row]
        refit = int(fitted.named_steps["clf"].mlp_.n_iter_)
        fits.append({"subject": test_subject, "inner_params": search["params"],
                     "inner_n_iter": search["n_iter"],
                     "inner_fits": len(inner),
                     "inner_not_converged": sum(n >= MAX_ITER for n in inner),
                     "refit_n_iter": refit, "refit_converged": refit < MAX_ITER,
                     "refit_max_iter": int(fitted.named_steps["clf"].max_iter)})

    with mock.patch.object(nested, "GridSearchCV", RecordingSearch), \
            mock.patch.object(cross, "GridSearchCV", RecordingSearch):
        yield on_fitted


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

def code_hash():
    """Hash of the code and the input tables that define these results."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(sha256(os.path.join(config.EVAL_DIR, name)).encode())
    digest.update(features_sha256(config.FEATURES).encode())
    for path in (resolution.R1S_CSV, resolution.R2_CSV):
        digest.update((sha256(path) if os.path.exists(path) else "missing").encode())
    return digest.hexdigest()


def unit_tags(stage, seeds):
    if stage == "nested":
        return ["nested_binary_mlp_seed{}".format(s) for s in seeds]
    return ["train{}_binary_mlp_seed{}".format(t, s) for t in ("R1s", "R2") for s in seeds]


def _run_unit(stage, seed, tables, n_jobs, outer_limit=None):
    """-> (folds, failures, predictions per condition, fits, seconds) of one unit."""
    fits = []
    with recording(fits) as on_fitted:
        patch = (mock.patch.object(folds, "outer_folds",
                                   _first(folds.outer_folds, outer_limit))
                 if outer_limit else _nothing())
        with patch:
            if stage == "nested":
                res = nested.run(tables["table"], TASK, MODEL, seed, grid=GRID,
                                 on_fitted=on_fitted, n_jobs=n_jobs)
                rows = [dict(r, condition="nested") for r in res["folds"]]
                preds = {"nested": res["predictions"]}
            else:
                res = cross.run(tables["train"], tables["eval"], MODEL, seed, grid=GRID,
                                on_fitted=on_fitted, n_jobs=n_jobs)
                rows = [r for v in res["results"].values() for r in v["folds"]]
                preds = {k: v["predictions"] for k, v in res["results"].items()}
    return rows, res["failures"], preds, fits, res["seconds"]


def _first(func, n):
    return lambda subjects: list(func(subjects))[:n]


@contextmanager
def _nothing():
    yield


def run_stage(stage, seeds, out_dir=OUT, n_jobs=config.GRID_JOBS, tables=None, say=print):
    """Run (or resume) every unit of a stage. Returns the loaded partials."""
    os.makedirs(os.path.join(out_dir, "partial"), exist_ok=True)
    code = code_hash()
    if tables is None:
        if stage == "nested":
            tables = {"table": load_table()}
        else:
            r1, r2 = resolution.load_tables()        # refuses unless R1s parity is proven
            tables = {"R1s": r1, "R2": r2}
    done = []
    for tag in unit_tags(stage, seeds):
        seed = int(tag.rsplit("seed", 1)[1])
        path = os.path.join(out_dir, "partial", tag + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                saved = json.load(handle)
            if saved["code_hash"] != code:
                raise SystemExit("{} was made by different code. Move {} away to start "
                                 "again; it is never overwritten.".format(path, out_dir))
            say("{} resumed from partial".format(tag))
            done.append(saved)
            continue
        if stage == "nested":
            unit_tables = tables
        elif tag.startswith("trainR1s"):
            unit_tables = {"train": tables["R1s"], "eval": {"R1s": tables["R1s"],
                                                           "R1stoR2": tables["R2"]}}
        else:
            unit_tables = {"train": tables["R2"], "eval": {"R2": tables["R2"]}}
        started = datetime.now(timezone.utc).isoformat()
        rows, failures, preds, fits, seconds = _run_unit(stage, seed, unit_tables, n_jobs)
        for condition, p in preds.items():
            write_csv(os.path.join(out_dir, "predictions", "{}_{}_{}_maxiter{}_seed{}.csv".format(
                condition, TASK, MODEL, MAX_ITER, seed)), p)
        saved = {"code_hash": code, "tag": tag, "stage": stage, "seed": seed,
                 "max_iter": MAX_ITER, "started": started,
                 "finished": datetime.now(timezone.utc).isoformat(), "seconds": seconds,
                 "folds": json.loads(json.dumps(rows)), "failures": failures, "fits": fits,
                 "pooled": [{"condition": c, "seed": seed,
                             "pooled_macro_f1": pooled_macro_f1(p, TASK)} for c, p in preds.items()]}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(saved, handle)
        _log(out_dir, "{} {}: {} folds, {:.0f} s, refits converged {}/{}, inner fits at max_iter "
                      "{}/{}".format(started, tag, len(fits), seconds,
                                     sum(f["refit_converged"] for f in fits), len(fits),
                                     sum(f["inner_not_converged"] for f in fits),
                                     sum(f["inner_fits"] for f in fits)))
        say("{} done in {:.0f} s".format(tag, seconds))
        done.append(saved)
    return done


def timing(out_dir=os.path.join(OUT, "timing"), seed=0, n_jobs=config.GRID_JOBS):
    """One outer fold (the first subject), one seed, nested binary. Written to timing/ only."""
    table = load_table()
    started = time.perf_counter()
    rows, failures, preds, fits, seconds = _run_unit("nested", seed, {"table": table}, n_jobs,
                                                     outer_limit=1)
    result = {"seconds": time.perf_counter() - started, "seed": seed, "fits": fits,
              "folds": json.loads(json.dumps(rows)), "failures": failures}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "timing.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return result


def _log(out_dir, text):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "runs.log"), "a", encoding="utf-8") as handle:
        handle.write(text + "\n")


# ---------------------------------------------------------------------------
# reference (pre-declared, read only) and comparison
# ---------------------------------------------------------------------------

def load_partials(directory, prefix, seeds=config.SEEDS):
    out = []
    for name in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
        if name.startswith(prefix) and name.endswith(".json"):
            seed = int(name[:-5].rsplit("seed", 1)[1])
            if seed in seeds:
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    out.append(json.load(handle))
    return out


def reference_nested(seeds=config.SEEDS):
    """Pre-declared binary fold rows of all five models (Amendment 4), condition 'nested'."""
    rows, conv = [], []
    for model in config.BASELINES + config.MODELS:
        for p in load_partials(REFERENCE_NESTED, "binary_{}_seed".format(model), seeds):
            rows += [dict(r, condition="nested") for r in p["folds"]]
            if model == MODEL:
                conv += [f for f in p["failures"] if f.get("kind") == "convergence warnings"]
    return rows, conv


def reference_interaction(seeds=config.SEEDS):
    """Pre-declared interaction fold rows (Amendment 5)."""
    rows, conv = [], []
    for train in ("R1s", "R2"):
        for model in config.BASELINES + config.MODELS:
            for p in load_partials(REFERENCE_INTERACTION,
                                   "binary_train{}_{}_seed".format(train, model), seeds):
                rows += p["folds"]
                if model == MODEL:
                    conv += [f for f in p["failures"] if f.get("kind") == "convergence warnings"]
    return rows, conv


def _swap_mlp(reference_rows, mlp_rows):
    return [r for r in reference_rows if r["model"] != MODEL] + mlp_rows


def _ci(d):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(d["mean"], d["ci_low"], d["ci_high"])


def _ci_plain(d):
    return "{:.3f} [{:.3f}, {:.3f}]".format(d["mean"], d["ci_low"], d["ci_high"])


def contrasts(rows, conditions):
    """Every pre-declared contrast that involves the MLP, as {(kind, condition, contrast, metric): d}."""
    from . import interaction
    out = {}
    for condition in conditions:
        sub = [r for r in rows if r["condition"] == condition]
        for metric in METRICS:
            for pair, d in metrics.paired_differences(sub, metric).items():
                if pair.startswith(MODEL + " "):
                    out[("pair", condition, pair, metric)] = d
    if set(conditions) >= set(interaction.CONDITIONS):
        for metric in METRICS:
            for d in interaction.interaction_contrasts(rows, metric):
                if MODEL in d["contrast"]:
                    out[(d["kind"], "-", d["contrast"], metric)] = d
    return out


def convergence_counts(saved=None, reference=None):
    """(inner not converged, inner fits, refits not converged, refits)."""
    if saved is not None:
        fits = [f for s in saved for f in s["fits"]]
        return (sum(f["inner_not_converged"] for f in fits), sum(f["inner_fits"] for f in fits),
                sum(not f["refit_converged"] for f in fits), len(fits))
    records, n_refits = reference
    return (sum(f["inner_fits_not_converged"] for f in records),
            sum(f["inner_fits"] for f in records),
            sum(not f["outer_refit_converged"] for f in records), n_refits)


def iteration_stats(saved):
    fits = [f for s in saved for f in s["fits"]]
    inner = [n for f in fits for row in f["inner_n_iter"] for n in row]
    refit = [f["refit_n_iter"] for f in fits]
    q = lambda v: ("min {} / median {:.0f} / max {}".format(min(v), np.median(v), max(v))
                   if v else "n/a")
    return {"inner": q(inner), "refit": q(refit)}


def report(out_dir=OUT, seeds=config.SEEDS, say=print):
    """Summaries, contrasts and the 300 vs 2000 comparison for whatever units exist."""
    lines = ["# EXPLORATORY: MLP max_iter=300 (pre-declared) vs max_iter={} (Amendment 7a)".format(
        MAX_ITER), "",
        "Binary task. Per-subject metrics, seeds averaged first, 95% percentile bootstrap over "
        "subjects (10,000 resamples, seed 6322). SVM, RF and baselines are the pre-declared fold "
        "rows, unchanged. Descriptive only: no claim that either budget is better, and no "
        "pre-declared result is replaced.", ""]
    table_rows = []
    stages = []
    for stage, ref_loader, conditions in (
            ("nested", reference_nested, ["nested"]),
            ("interaction", reference_interaction, ["R1s", "R2", "R1stoR2"])):
        saved = [s for s in load_partials(os.path.join(out_dir, "partial"),
                                          "nested_" if stage == "nested" else "train", seeds)]
        if not saved:
            lines += ["## {}: not run".format(stage), ""]
            continue
        units = {s["tag"] for s in saved}
        missing = sorted(set(unit_tags(stage, seeds)) - units)
        stages.append(stage)
        ref_rows, ref_conv = ref_loader(seeds)
        mlp_rows = [r for s in saved for r in s["folds"]]
        new_rows = _swap_mlp(ref_rows, mlp_rows)
        write_csv(os.path.join(out_dir, "folds_{}.csv".format(stage)), mlp_rows)
        summary, diffs = [], []
        for metric in METRICS:
            for condition in conditions:
                for label, rows in (("max_iter=300", ref_rows), ("max_iter={}".format(MAX_ITER),
                                                                  new_rows)):
                    s = metrics.summarise([r for r in rows if r["condition"] == condition],
                                          metric).get(MODEL)
                    if s:
                        summary.append({"stage": stage, "condition": condition, "metric": metric,
                                        "mlp": label, **s})
        write_csv(os.path.join(out_dir, "summary_{}.csv".format(stage)), summary)
        old_c, new_c = contrasts(ref_rows, conditions), contrasts(new_rows, conditions)
        for key in old_c:
            o, n = old_c[key], new_c.get(key)
            diffs.append({"stage": stage, "kind": key[0], "condition": key[1], "contrast": key[2],
                          "metric": key[3],
                          "mean_300": o["mean"], "ci_low_300": o["ci_low"], "ci_high_300": o["ci_high"],
                          "excludes_zero_300": o["excludes_zero"],
                          "mean_2000": n["mean"] if n else None,
                          "ci_low_2000": n["ci_low"] if n else None,
                          "ci_high_2000": n["ci_high"] if n else None,
                          "excludes_zero_2000": n["excludes_zero"] if n else None,
                          "same_verdict": (n["excludes_zero"] == o["excludes_zero"]) if n else None})
        write_csv(os.path.join(out_dir, "differences_{}.csv".format(stage)),
                  [d for d in diffs if d["kind"] == "pair"])
        if stage == "interaction":
            write_csv(os.path.join(out_dir, "interaction.csv"),
                      [d for d in diffs if d["kind"] != "pair"])
        table_rows += diffs

        new_conv = convergence_counts(saved=saved)
        n_ref_refits = sum(1 for r in ref_rows if r["model"] == MODEL
                           and r["condition"] in ("nested", "R1s", "R2"))
        old_conv = convergence_counts(reference=(ref_conv, n_ref_refits))
        it = iteration_stats(saved)
        lines += ["## {} ({} units{})".format(
            stage, len(units), "; MISSING: " + ", ".join(missing) if missing else ""), "",
            "### MLP per-subject means", "",
            "| condition | metric | max_iter=300 | max_iter={} |".format(MAX_ITER), "|---|---|---|---|"]
        for metric in METRICS:
            for condition in conditions:
                pair = {r["mlp"]: r for r in summary
                        if r["metric"] == metric and r["condition"] == condition}
                if pair:
                    lines.append("| {} | {} | {} | {} |".format(
                        condition, metric,
                        _ci_plain(pair["max_iter=300"]) if "max_iter=300" in pair else "-",
                        _ci_plain(pair["max_iter={}".format(MAX_ITER)])
                        if "max_iter={}".format(MAX_ITER) in pair else "-"))
        lines += ["", "### Convergence", "",
                  "- max_iter=300 (pre-declared): inner fits at max_iter {}/{}; outer refits at "
                  "max_iter {}/{}".format(*old_conv),
                  "- max_iter={}: inner fits at max_iter {}/{}; outer refits at max_iter {}/{}".format(
                      MAX_ITER, *new_conv),
                  "- iterations (max_iter={}): inner fits {}; outer refits {}".format(
                      MAX_ITER, it["inner"], it["refit"]), "",
                  "### Pre-declared MLP contrasts: does the CI exclude 0?", "",
                  "| kind | condition | contrast | metric | max_iter=300 | excl. 0 | max_iter={} | "
                  "excl. 0 | same |".format(MAX_ITER),
                  "|---|---|---|---|---|---|---|---|---|"]
        for d in diffs:
            lines.append("| {} | {} | {} | {} | {:+.3f} [{:+.3f}, {:+.3f}] | {} | {} | {} | {} |".format(
                d["kind"], d["condition"], d["contrast"], d["metric"], d["mean_300"],
                d["ci_low_300"], d["ci_high_300"], "yes" if d["excludes_zero_300"] else "no",
                "-" if d["mean_2000"] is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                    d["mean_2000"], d["ci_low_2000"], d["ci_high_2000"]),
                "-" if d["excludes_zero_2000"] is None else ("yes" if d["excludes_zero_2000"] else "no"),
                "-" if d["same_verdict"] is None else ("yes" if d["same_verdict"] else "NO")))
        lines.append("")
    write_csv(os.path.join(out_dir, "comparison.csv"), table_rows)
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    say("\n".join(lines))
    return table_rows


def write_manifest(out_dir, action, seeds, started, ended):
    """manifest.json in out_dir: one entry per action call (start/end times), code hash."""
    path = os.path.join(out_dir, "manifest.json")
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    data.setdefault("stage", "EXPLORATORY MLP convergence check, PRE_DECLARED.md Amendment 7a")
    data["latest"] = manifest(seeds, {
        "mlp_max_iter": MAX_ITER, "mlp_grid": {k: [list(v) if isinstance(v, tuple) else v
                                                   for v in vs] for k, vs in GRID.items()},
        "code_hash": code_hash(), "task": TASK, "model": MODEL})
    data.setdefault("actions", []).append({"action": action, "seeds": list(seeds),
                                           "started": started, "ended": ended,
                                           "code_hash": data["latest"]["code_hash"]})
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)


def main(argv=None):
    """Command line: plan | timing | nested | interaction | report [--seeds 0,1,...] [--n-jobs N]."""
    parser = argparse.ArgumentParser(prog="python -m eval.explore_mlp")
    parser.add_argument("action", choices=["plan", "timing", "nested", "interaction", "report"])
    parser.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
    parser.add_argument("--n-jobs", type=int, default=config.GRID_JOBS,
                        help="parallel grid fits (results do not depend on it)")
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    started = datetime.now(timezone.utc).isoformat()
    if args.action == "plan":
        for stage in ("nested", "interaction"):
            for tag in unit_tags(stage, seeds):
                exists = os.path.exists(os.path.join(OUT, "partial", tag + ".json"))
                print("{:40s} {}".format(tag, "done" if exists else "to run"))
        return
    if args.action == "timing":
        result = timing(n_jobs=args.n_jobs)
        f = result["fits"][0] if result["fits"] else {}
        print(json.dumps({"seconds": result["seconds"], "subject": f.get("subject"),
                          "inner_fits": f.get("inner_fits"),
                          "inner_not_converged": f.get("inner_not_converged"),
                          "inner_n_iter": f.get("inner_n_iter"),
                          "refit_n_iter": f.get("refit_n_iter")}, indent=1))
    elif args.action in ("nested", "interaction"):
        run_stage(args.action, seeds, n_jobs=args.n_jobs, say=lambda m: print(m, flush=True))
    else:
        report()
    write_manifest(OUT, args.action, seeds, started, datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main()
