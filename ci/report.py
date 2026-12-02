#!/usr/bin/env python
"""PDF pages and run-page summaries shared by the CI check scripts.

    python ci/report.py merge -o ci-report.pdf [--title T] [--jobs JSON] a.pdf b.pdf ...

merge writes a title page (each job's result, when --jobs is the workflow's
`needs` context as JSON, and the list of sections), then every input PDF with
one bookmark per input, named by its path below the inputs' common directory.
Inputs that do not exist are skipped.
"""
import argparse
import io
import json
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg                            # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages        # noqa: E402

LINES_PER_PAGE = 64
WIDTH = 118                     # monospace characters across an A4 page


def step_summary(markdown):
    """Append Markdown to this job's summary on the run page (no-op locally)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as fh:
            fh.write(markdown.rstrip("\n") + "\n\n")


def md_table(header, rows):
    cell = lambda c: str(c).replace("|", "\\|").replace("\n", "<br>")  # noqa: E731
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(out + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows])


def text_pages(pdf, title, lines):
    """Monospace lines on A4 portrait pages, continued as needed."""
    wrapped = [w for ln in (lines or [""])
               for w in (textwrap.wrap(ln, WIDTH, subsequent_indent="    ") or [""])]
    for k in range(0, len(wrapped), LINES_PER_PAGE):
        fig = plt.figure(figsize=(8.3, 11.7))
        fig.text(0.05, 0.97, title + (" (cont.)" if k else ""), fontsize=13,
                 weight="bold", va="top")
        fig.text(0.05, 0.93, "\n".join(wrapped[k:k + LINES_PER_PAGE]),
                 family="monospace", fontsize=7.5, va="top")
        pdf.savefig(fig)
        plt.close(fig)


def image_page(pdf, png, title):
    """One page holding a PNG at its own aspect ratio, titled above it."""
    img = mpimg.imread(png)
    h, w = img.shape[:2]
    dpi = 100.0
    fig = plt.figure(figsize=(w / dpi, h / dpi + 0.5), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, h / (h + 0.5 * dpi)])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.5, 1 - 0.25 / (h / dpi + 0.5), title, ha="center", va="center",
             fontsize=12)
    pdf.savefig(fig, dpi=dpi)
    plt.close(fig)


def merge(out, pdfs, title, jobs=None):
    from pypdf import PdfWriter
    pdfs = [p for p in pdfs if os.path.isfile(p)]
    base = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in pdfs]) if pdfs else ""
    labels = [os.path.splitext(os.path.relpath(os.path.abspath(p), base))[0] for p in pdfs]
    lines = []
    if jobs:
        lines += ["job results"] + [f"  {k:<16s} {v.get('result')}"
                                    for k, v in jobs.items()] + [""]
    lines += ["sections"] + [f"  {lb}" for lb in labels]
    head = io.BytesIO()
    with PdfPages(head) as pdf:
        text_pages(pdf, title, lines)
    writer = PdfWriter()
    writer.append(head)
    for p, lb in zip(pdfs, labels):
        writer.append(p, outline_item=lb)
    with open(out, "wb") as fh:
        writer.write(fh)
    print(f"wrote {out}: {len(pdfs)} sections")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("pdfs", nargs="*")
    m.add_argument("-o", "--out", required=True)
    m.add_argument("--title", default="CI report")
    m.add_argument("--jobs", default="", help="the `needs` context as JSON")
    a = ap.parse_args(argv)
    merge(a.out, a.pdfs, a.title, json.loads(a.jobs) if a.jobs else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
