#!/usr/bin/env python
"""Judge one code's rows from ci/run_code.sh and write its PDF.

    python ci/code_report.py ci_out/code --code 3 -o report-arepo.pdf

A row FAILs when it had no IC, its run failed (non-zero exit or no snapshot
past the IC) or its analysis failed. How close the answer is to the right one
only warns: a metric outside its ci/bounds.tsv bound, not finite or missing
is a warning (a GitHub warning annotation under Actions), since the public
codes' accuracy is not ours to fix. Page 1 is the row table (also written to
the run-page summary); then per row its metrics and every analysis figure.
Exits 1 when a row fails.
"""
import argparse
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix                                               # noqa: E402
import report                                               # noqa: E402

BOUNDS = os.path.join(HERE, "bounds.tsv")
COLUMNS = ("id", "metric", "min", "max", "codes")


def load_bounds(label, path=BOUNDS):
    """{(id, metric): (min, max)} for code `label`; a line naming the code
    overrides the line for every code."""
    general, specific = {}, {}
    header = None
    for line in open(path):
        if not line.strip() or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.rstrip("\n").split("\t")]
        if header is None:
            header = tuple(cells)
            if header != COLUMNS:
                sys.exit(f"{path}: header {header} != {COLUMNS}")
            continue
        r = dict(zip(COLUMNS, cells))
        lim = tuple(None if r[k] == "-" else float(r[k]) for k in ("min", "max"))
        key = (r["id"], r["metric"])
        if r["codes"] == "-":
            general[key] = lim
        elif label in r["codes"].split(","):
            specific[key] = lim
    general.update(specific)
    return general


def judge(rows, bounds):
    for r in rows:
        r["checks"], r["fails"], r["warns"] = [], [], []
        if r["status"] != "ok":
            r["fails"].append({"noic": "no IC", "runfail": "run failed",
                               "analysisfail": "analysis failed"}[r["status"]]
                              + (f" ({r['note']})" if r["note"] else ""))
        for (rid, metric), (lo, hi) in sorted(bounds.items()):
            if rid != r["id"] or r["status"] != "ok":
                continue
            v = r["metrics"].get(metric)
            ok = (v is not None and math.isfinite(v)
                  and (lo is None or v >= lo) and (hi is None or abs(v) <= hi))
            bound = " ".join(s for s in (f">= {lo:g}" if lo is not None else "",
                                         f"|x| <= {hi:g}" if hi is not None else "") if s)
            r["checks"].append((metric, v, bound, ok))
            if not ok:
                r["warns"].append(f"{metric} = {'missing' if v is None else f'{v:.4g}'} "
                                  f"(want {bound})")
        r["verdict"] = "FAIL" if r["fails"] else "warn" if r["warns"] else "ok"


def gather(root):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*", "result.json"))):
        d = os.path.dirname(f)
        with open(f) as fh:
            r = json.load(fh)
        m = os.path.join(d, "metrics.json")
        r["metrics"] = json.load(open(m)) if os.path.isfile(m) else {}
        r["figures"] = sorted(glob.glob(os.path.join(d, "*.png")))
        r["logs"] = {k: os.path.join(d, f"{k}.log") for k in ("runtest", "analysis")}
        rows.append(r)
    return rows


def tail(path, n=25):
    if not os.path.isfile(path):
        return []
    with open(path, errors="replace") as fh:
        return [ln.rstrip("\n") for ln in fh.readlines()[-n:]]


def row_lines(r):
    lines = [f"status   {r['status']}   ({r['seconds']} s)", f"run dir  {r['rundir']}"]
    if r["note"]:
        lines.append(f"note     {r['note']}")
    lines += ["", f"verdict  {r['verdict']}" + "".join(f"\n  {x}" for x in r["fails"] + r["warns"]), ""]
    checked = {c[0] for c in r["checks"]}
    lines.append(f"{'metric':<22s} {'value':>12s}  bound")
    for metric, v, bound, ok in r["checks"]:
        val = "missing" if v is None else f"{v:.5g}"
        lines.append(f"{metric:<22s} {val:>12s}  {bound}  {'ok' if ok else 'WARN'}")
    for metric, v in sorted(r["metrics"].items()):
        if metric not in checked:
            lines.append(f"{metric:<22s} {v:>12.5g}  (not checked)")
    if r["status"] in ("runfail", "analysisfail"):
        log = "runtest" if r["status"] == "runfail" else "analysis"
        lines += ["", f"--- tail of {log}.log"] + tail(r["logs"][log])
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--code", type=int, required=True, help="runtest.sh code number")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)

    label = matrix.code_label(a.code)
    rows = gather(a.root)
    judge(rows, load_bounds(label))
    nfail = sum(r["verdict"] == "FAIL" for r in rows)
    nwarn = sum(r["verdict"] == "warn" for r in rows)
    title = (f"{label}: {len(rows) - nfail}/{len(rows)} rows ran"
             + (f", {nwarn} with warnings" if nwarn else ""))
    header = ("row", "verdict", "s", "failures and warnings")
    table = [(r["id"], r["verdict"], r["seconds"], "; ".join(r["fails"] + r["warns"]))
             for r in rows]

    with PdfPages(a.out) as pdf:
        report.text_pages(pdf, title, [f"{i:<14s} {v:<5s} {s:>5} s  {f}" for i, v, s, f in table])
        for r in rows:
            report.text_pages(pdf, f"{label} {r['id']}: {r['verdict']}", row_lines(r))
            for png in r["figures"]:
                report.image_page(pdf, png, f"{label} {r['id']}: {os.path.basename(png)}")
    report.step_summary(f"### {title}\n\n" + report.md_table(header, table))
    print(title)
    for i, v, s, f in table:
        print(f"  {i:<14s} {v:<5s} {s:>5} s  {f}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for r in rows:
            for kind, msgs in (("error", r["fails"]), ("warning", r["warns"])):
                if msgs:
                    print(f"::{kind} title={label} {r['id']}::{'; '.join(msgs)}")
    return 0 if rows and not nfail else 1


if __name__ == "__main__":
    sys.exit(main())
