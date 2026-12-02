#!/usr/bin/env python
"""Collect the glass summaries ci/run_glass.sh gathered into one PDF.

    python ci/glass_report.py ci_out/glass -o glass-report.pdf

ci_out/glass/<id>/ holds a row's *_summary.json (one per glass; patch tests
write one per part) and the matching _denserr / _history plots. Page 1 is a
table of every glass; then one page per glass with its plots. The table also
goes to the job's run-page summary. Exits 1 when a row has no summary or a
glass did not converge.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg                            # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages        # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report                                               # noqa: E402

COLS = ("row", "glass", "N", "conv", "stop", "iter", "denserr mean/p95/max",
        "pbump")


def gather(root):
    entries = []
    for d in sorted(glob.glob(os.path.join(root, "*", ""))):
        rid = os.path.basename(os.path.dirname(d))
        sums = sorted(glob.glob(os.path.join(d, "*_summary.json")))
        if not sums:
            entries.append(dict(row=rid, summary=None, plots=[]))
        for f in sums:
            with open(f) as fh:
                s = json.load(fh)
            stem = f[:-len("_summary.json")]
            plots = [p for p in (stem + "_denserr.png", stem + "_history.png")
                     if os.path.isfile(p)]
            entries.append(dict(row=rid, summary=s, plots=plots,
                                glass=os.path.basename(stem)))
    return entries


def table_row(e):
    s = e["summary"]
    if s is None:
        return [e["row"], "(no summary: see runtest.log)", "", "FAIL", "", "",
                "", ""]
    return [e["row"], e["glass"], str(s["n"]), "yes" if s["converged"] else "NO",
            s["stop_reason"], str(s["niter"]),
            f"{s['denserr_mean']:.4f} / {s['denserr_p95']:.4f} / "
            f"{s['denserr_max']:.4f}",
            "" if s.get("pbump") is None else f"{s['pbump']:.3f}"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default="glass-report.pdf")
    a = ap.parse_args(argv)

    entries = gather(a.root)
    bad = [e for e in entries
           if e["summary"] is None or not e["summary"]["converged"]]
    rows = [table_row(e) for e in entries]
    with PdfPages(a.out) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle(f"glassgen convergence: {len(entries) - len(bad)}/"
                     f"{len(entries)} glasses converged", fontsize=14)
        ax = fig.add_axes([0.02, 0.05, 0.96, 0.85])
        ax.axis("off")
        if rows:
            t = ax.table(cellText=rows, colLabels=COLS, loc="upper center",
                         cellLoc="left")
            t.auto_set_font_size(False)
            t.set_fontsize(7)
            t.auto_set_column_width(range(len(COLS)))
            for i, r in enumerate(rows, start=1):
                if r[3] != "yes":
                    for j in range(len(COLS)):
                        t[i, j].set_facecolor("#f4c7c3")
        pdf.savefig(fig)
        plt.close(fig)

        for e, r in zip(entries, rows):
            if not e["plots"]:
                continue
            fig, axs = plt.subplots(len(e["plots"]), 1, figsize=(8.3, 11.7),
                                    squeeze=False)
            fig.suptitle(f"{r[0]}: {r[1]}\nN={r[2]}  converged={r[3]} "
                         f"({r[4]}, {r[5]} iter)  denserr {r[6]}",
                         fontsize=11)
            for ax, p in zip(axs[:, 0], e["plots"]):
                ax.imshow(mpimg.imread(p))
                ax.axis("off")
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)

    report.step_summary(f"### glassgen: {len(entries) - len(bad)}/{len(entries)} "
                        f"glasses converged\n\n" + report.md_table(COLS, rows))
    for e in bad:
        print(f"FAIL {e['row']}: "
              + ("no glass summary" if e["summary"] is None else
                 f"{e['glass']} not converged ({e['summary']['stop_reason']})"))
    print(f"wrote {a.out}: {len(entries) - len(bad)}/{len(entries)} converged")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
