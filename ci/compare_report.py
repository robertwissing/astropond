#!/usr/bin/env python
"""Cross-code slides: per test row and figure, one 16:9 page with a panel per code.

    python ci/compare_report.py DIR... -o cross-code.pdf [--title T]

Each DIR is one code's ci/run_code.sh output (DIR/<row>/result.json,
metrics.json and <row>_<figure>.png), optionally given as LABEL=DIR. The code's
name is LABEL, else the one result.json's code number has in `runtest.sh
support`, else DIR's name without a "results-" prefix. Page 1 is the row x code
table of ci/code_report.py's verdicts (also written to the run-page summary);
then per row one page per figure, every code that ran the row side by side in
the order given, and a page of the row's metrics per code.
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg                            # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import code_report                                          # noqa: E402
import matrix                                               # noqa: E402
import report                                               # noqa: E402

SLIDE = (13.333, 7.5)           # inches, 16:9
TEXT = {"ok": "#2e7d32", "warn": "#b26a00", "FAIL": "#c62828"}
FILL = {"ok": "#e8f5e9", "warn": "#fff3e0", "FAIL": "#ffebee"}


def load(specs):
    """[(label, {row id: row})], each row judged as code_report does."""
    names = matrix.code_labels()
    codes = []
    for spec in specs:
        label, _, d = spec.partition("=") if "=" in spec else ("", "", spec)
        rows = code_report.gather(d)
        num = next((r["code"] for r in rows if "code" in r), None)
        label = (label or names.get(num)
                 or os.path.basename(os.path.normpath(d)).replace("results-", "", 1))
        code_report.judge(rows, code_report.load_bounds(label))
        codes.append((label, {r["id"]: r for r in rows}))
    return codes


def new_slide(title, foot):
    fig = plt.figure(figsize=SLIDE)
    fig.text(0.5, 0.955, title, ha="center", va="center", fontsize=18, weight="bold")
    fig.text(0.99, 0.012, foot, ha="right", va="bottom", fontsize=8, color="0.4")
    return fig


def table_slide(pdf, title, foot, rows, cols, text, fill, colour, note):
    fig = new_slide(title, foot)
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.8])
    ax.axis("off")
    tab = ax.table(cellText=text, rowLabels=rows, colLabels=cols, cellColours=fill,
                   loc="upper center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(11 if len(rows) <= 16 else 8)
    tab.auto_set_column_width(list(range(-1, len(cols))))
    tab.scale(1.15, min(1.8, 26 / max(len(rows), 1)))
    for (i, j), cell in tab.get_celld().items():
        if i > 0 and j >= 0:
            cell.get_text().set_color(colour[i - 1][j])
    fig.text(0.03, 0.045, note, fontsize=9, color="0.3")
    pdf.savefig(fig)
    plt.close(fig)


def grid(n, aspect, w, h, title_h):
    """(rows, columns) giving n panels of width/height `aspect` the most room."""
    best = None
    for nr in range(1, n + 1):
        nc = math.ceil(n / nr)
        width = min(w / nc, (h / nr - title_h) * aspect)
        if best is None or width > best[0]:
            best = (width, nr, nc)
    return best[1:]


def figure_slide(pdf, title, foot, panels):
    """panels: [(label, verdict, png or None, text shown when there is no png)]"""
    fig = new_slide(title, foot)
    imgs = [mpimg.imread(p) if p else None for _, _, p, _ in panels]
    shape = next((im.shape for im in imgs if im is not None), (2, 3))
    W, H = SLIDE
    x0, y0, bw, bh, th = 0.15, 0.25, W - 0.3, H - 1.0, 0.3
    nr, nc = grid(len(panels), shape[1] / shape[0], bw, bh, th)
    cw, ch = bw / nc, bh / nr
    for k, ((label, verdict, _png, text), im) in enumerate(zip(panels, imgs)):
        r, c = divmod(k, nc)
        shift = (nc - min(nc, len(panels) - r * nc)) * cw / 2     # centre a short last row
        left, bottom = x0 + shift + c * cw, y0 + (nr - 1 - r) * ch
        ax = fig.add_axes([left / W, bottom / H, cw / W, (ch - th) / H])
        ax.axis("off")
        if im is not None:
            ax.imshow(im)
        else:
            ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, wrap=True,
                    color=TEXT.get(verdict, "0.3"), transform=ax.transAxes)
        fig.text((left + cw / 2) / W, (bottom + ch - th / 2) / H, f"{label}   {verdict}",
                 ha="center", va="center", fontsize=12, weight="bold",
                 color=TEXT.get(verdict, "k"))
    pdf.savefig(fig, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", metavar="DIR")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", default="astropond core tests")
    a = ap.parse_args(argv)

    codes = load(a.dirs)
    labels = [lb for lb, _ in codes]
    order = [r["id"] for r in matrix.load()]
    found = {i for _, rows in codes for i in rows}
    ids = [i for i in order if i in found] + sorted(found - set(order))
    verdict = [[rows[i]["verdict"] if i in rows else "" for _, rows in codes] for i in ids]

    with PdfPages(a.out) as pdf:
        table_slide(pdf, a.title, "", ids, labels, verdict,
                    [[FILL.get(v, "white") for v in vs] for vs in verdict],
                    [[TEXT.get(v, "k") for v in vs] for vs in verdict],
                    "ok: ran, metrics within their warning bounds   warn: a metric outside "
                    "its bound (ci/bounds.tsv)   FAIL: no IC, run or analysis failed   "
                    "blank: not run for this code")
        for i in ids:
            ran = [(lb, rows[i]) for lb, rows in codes if i in rows]
            kinds = sorted({os.path.basename(p)[len(i) + 1:-4]
                            for _, r in ran for p in r["figures"]})
            for kind in kinds:
                panels = []
                for lb, r in ran:
                    png = next((p for p in r["figures"]
                                if os.path.basename(p) == f"{i}_{kind}.png"), None)
                    why = "; ".join(r["fails"]) or "no such figure"
                    panels.append((lb, r["verdict"], png, why))
                figure_slide(pdf, f"{i}: {kind}", a.title, panels)
            keys = sorted({k for _, r in ran for k in r["metrics"]})
            if keys:
                warned = [{m for m, _v, _b, ok in r["checks"] if not ok} for _, r in ran]
                text = [[(f"{r['metrics'][k]:.4g}" if k in r["metrics"] else "")
                         for _, r in ran] for k in keys]
                table_slide(pdf, f"{i}: metrics", a.title, keys, [lb for lb, _ in ran], text,
                            [[FILL["warn"] if k in w else "white" for w in warned] for k in keys],
                            [[TEXT["warn"] if k in w else "k" for w in warned] for k in keys],
                            "orange: outside the code's warning bound (ci/bounds.tsv)")

    report.step_summary(f"### {a.title}: verdict per row and code\n\n"
                        + report.md_table(["row"] + labels,
                                          [[i] + vs for i, vs in zip(ids, verdict)]))
    print(f"wrote {a.out}: {len(ids)} rows x {len(codes)} codes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
