#!/usr/bin/env python3
"""Build every IC setup's lattice and random ICs through runtest.sh and check
that each puts its particles at the density the setup asks for.

    ci/check_ic_setups.py [--nres 32] [--distribs 0,3,1] [--tests a,b]
                          [--exclude c,d] [--jobs N] [--out DIR]

distribs are runtest's: 0 FCC lattice, 3 cubic lattice, 1 random. Each IC is
built with RUNTEST_IC_ONLY=1 and the test's default options, in a scratch
copy of the working tree (runtest reuses an IC file that already exists).
The check compares an SPH density estimate of the gas (Wendland C2, gather
over the k nearest neighbours) with the density the setup wrote into the IC.
It skips particles whose kernel a free surface cuts (centroid of the
kernel-weighted neighbours beyond SURF_TOL*H) or that see the IC density jump
by more than JUMP_TOL within their kernel, where smoothing is expected; the
statistics are volume-weighted (m/rho), so a sparse region counts as much as
a dense one. An IC whose nearest-neighbour distances are uniform (LATTICE_MAD)
is a lattice: its estimate keeps each particle's own kernel term. Otherwise
the term is dropped, which makes the estimate unbiased for Poisson-placed
neighbours. A setup runtest does not run is built by IC_createsetup.py
directly. A setup that raises NotImplementedError for a placement is reported
as unsupported and does not fail the check.
Writes <out>/ic_setups.json and <out>/ic_setups.pdf (the verdicts, then the
density scatter of every checked IC) and a run-page summary of the failures;
exits 1 when an IC fails to build or misses its target.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISTRIB_NAME = {"0": "fcc", "3": "cubic", "1": "random"}
NEIGHBOURS = {1: 6, 2: 24, 3: 64}
WC2_NORM = {1: 1.5, 2: 7.0 / np.pi, 3: 21.0 / (2.0 * np.pi)}
SURF_TOL = 0.1
JUMP_TOL = 1.5      # max/min IC density among a particle's neighbours
LATTICE_MAD = 0.2   # relative median absolute deviation of d_1/H (Poisson: 0.25 in 3-D)
# |median log10(rho_sph/rho_ic)| and the 90th percentile of
# |log10(rho_sph/rho_ic)| over the checked particles
TOL = {"lattice": (0.03, 0.10), "random": (0.05, 0.25)}


def scratch_copy(dest):
    """Copy the working tree's tracked files, and its untracked, non-ignored
    ones outside test_cases/ (where earlier runs leave their ICs)."""
    def ls(*opts):
        out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"] + list(opts),
                             check=True, capture_output=True).stdout
        return list(filter(None, out.decode().split("\0")))
    files = ls("--cached") + [f for f in ls("--others", "--exclude-standard")
                              if not f.startswith("test_cases/")]
    for rel in files:
        src = os.path.join(ROOT, rel)
        if not os.path.isfile(src):
            continue
        os.makedirs(os.path.join(dest, os.path.dirname(rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(dest, rel))


def read_param(path):
    par = {}
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            m = re.match(r"\s*(\w+)\s*=\s*([^#\s]+)", line)
            if m:
                par[m.group(1)] = m.group(2)
    return par


def sph_density(pos, mass, target, periodic, box):
    """SPH density with and without the self term, the normalised
    kernel-centroid offset, the IC density spread over the neighbours and the
    nearest-neighbour distance over the kernel radius."""
    from scipy.spatial import cKDTree
    span = np.ptp(pos, axis=0)
    axes = [a for a in range(3) if span[a] > 0]
    pos = pos[:, axes]
    box = np.asarray(box, dtype=float)[axes]
    ndim = len(axes)
    k = min(NEIGHBOURS[ndim], len(pos))
    if periodic:
        pos = np.mod(pos, box)
        pos[pos >= box] = 0.0   # mod can round up to the box size
        tree = cKDTree(pos, boxsize=box)
    else:
        tree = cKDTree(pos)
    d, idx = tree.query(pos, k=k)
    H = d[:, -1] * (1.0 + 1e-9)
    q = d / H[:, None]
    w = WC2_NORM[ndim] * (1.0 - q) ** 4 * (1.0 + 4.0 * q) / H[:, None] ** ndim
    mw = mass[idx] * w
    rho = mw.sum(axis=1)
    dx = pos[idx] - pos[:, None, :]
    if periodic:
        dx -= box * np.round(dx / box)
    centroid = (mw[..., None] * dx).sum(axis=1) / rho[:, None]
    # column 0 is the particle itself
    return dict(rho_self=rho, rho_noself=rho - mw[:, 0], offset=np.linalg.norm(centroid, axis=1) / H,
                jump=target[idx].max(axis=1) / target[idx].min(axis=1), nn=d[:, 1] / H, ndim=ndim)


def weighted_quantile(x, w, q):
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cw, q * cw[-1])])


def check(icfile, kind, save):
    import readtipsy
    gas, dark = readtipsy.readtipsy(icfile)[:2]
    if len(gas) == 0 and len(dark):
        ok = np.all(np.isfinite(dark))
        return {"N": int(len(dark)), "M": float(dark[:, 0].sum()),
                "verdict": "SKIP" if ok else "FAIL",
                "reason": "dark-matter IC: no density column to check" if ok else "non-finite dark particles"}
    res = {"N": int(len(gas)), "M": float(gas[:, 0].sum()) if len(gas) else 0.0}
    if not np.all(np.isfinite(gas)):
        cols = ["mass", "x", "y", "z", "vx", "vy", "vz", "rho", "temp", "eps", "metals", "phi"]
        bad = [c for c, ok in zip(cols, np.all(np.isfinite(gas), axis=0)) if not ok]
        return dict(res, verdict="FAIL", reason="non-finite " + ",".join(bad))
    if len(gas) < 2 * NEIGHBOURS[3]:
        return dict(res, verdict="FAIL", reason="only %d gas particles" % len(gas))
    pos, mass, target = gas[:, 1:4], gas[:, 0], gas[:, 7]
    if np.any(target <= 0):
        return dict(res, verdict="FAIL", reason="IC density <= 0 for %d particles" % (target <= 0).sum())
    par = read_param(icfile[:-len(".00000")] + ".param")
    periodic = par.get("bPeriodic", "0") not in ("0", "")
    box = [float(par.get(k, 0) or 0) for k in ("dxPeriod", "dyPeriod", "dzPeriod")]
    if periodic and min(box) <= 0:
        return dict(res, verdict="FAIL", reason="periodic .param without dx/dy/dzPeriod")
    est = sph_density(pos, mass, target, periodic, box)
    nn = est["nn"]
    lattice = np.median(np.abs(nn - np.median(nn))) / np.median(nn) < LATTICE_MAD
    rho = est["rho_self"] if lattice else est["rho_noself"]
    inner = (est["offset"] < SURF_TOL) & (est["jump"] < JUMP_TOL)
    dlog = np.log10(rho / target)
    res.update(ndim=est["ndim"], periodic=periodic, interior=round(float(inner.mean()), 3),
               placed="lattice" if lattice else "random")
    if lattice != (kind == "lattice"):
        res["note"] = "asked for %s, placed %s" % (kind, res["placed"])
    np.savez(save, rho=rho, target=target, inner=inner)
    if inner.sum() < 50:
        return dict(res, verdict="FAIL", reason="too few checkable particles")
    vol = (mass / target)[inner]
    med = weighted_quantile(dlog[inner], vol, 0.5)
    p90 = weighted_quantile(np.abs(dlog[inner]), vol, 0.9)
    tmed, tp90 = TOL["lattice" if lattice else "random"]
    res.update(med_dlog=round(med, 4), p90_dlog=round(p90, 4))
    if abs(med) > tmed or p90 > tp90:
        return dict(res, verdict="FAIL",
                    reason="density off target: median dlog10 %+.3f (tol %.2f), "
                           "p90 |dlog10| %.3f (tol %.2f)" % (med, tmed, p90, tp90))
    return dict(res, verdict="PASS", reason="")


def last_error(log):
    """The Python exception if there is one, else runtest's last error line."""
    lines = [l.strip() for l in open(log, errors="replace") if l.strip()]
    for pattern in (r"^[\w.]+(Error|Exception)\b", r"Error|error:"):
        for l in reversed(lines):
            if re.search(pattern, l) and "Command failed to execute" not in l:
                return l[:200]
    return lines[-1][:200] if lines else ""


def build(cmd, cwd, log, timeout):
    env = dict(os.environ, RUNTEST_IC_ONLY="1", MPLBACKEND="Agg")
    with open(log, "w") as fh:
        try:
            return subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh,
                                  stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def run_test(test, distribs, nres, root, outdir, timeout):
    """Build through runtest.sh; a setup runtest does not run is built by
    IC_createsetup.py directly, with its create() defaults."""
    results = []
    direct = False
    testdir = os.path.join(root, "test_cases", test)
    for distrib in distribs:
        tag = "%s_%s" % (test, DISTRIB_NAME[distrib])
        log = os.path.join(outdir, tag + ".log")
        res = {"test": test, "ic": DISTRIB_NAME[distrib]}
        t0 = time.time()
        if not direct:
            rc = build(["bash", "runtest.sh", test, "64", str(nres), distrib, "0"], root, log, timeout)
            text = open(log, errors="replace").read()
            direct = "Unknown test simulation" in text
        if direct:
            os.makedirs(os.path.join(testdir, "datafiles"), exist_ok=True)
            name = "%s%d_%s" % (test, nres, DISTRIB_NAME[distrib])
            rc = build([sys.executable, os.path.join(root, "setupfiles", "IC_createsetup.py"),
                        test, str(nres), "0", distrib, name], testdir, log, timeout)
            text = open(log, errors="replace").read()
            if rc == 0:
                text += "\nIC-only: datafiles/%s.00000\n" % name
            res["via"] = "IC_createsetup"
        res["build_s"] = round(time.time() - t0, 1)
        made = re.search(r"IC-only: (datafiles/\S+\.00000)", text)
        if rc != 0 or not made:
            if "NotImplementedError" in text or not ("IC_createsetup" in text or direct):
                # the setup, or runtest before calling it, refuses this placement
                results.append(dict(res, verdict="SKIP", reason="unsupported: " + last_error(log)))
                continue
            results.append(dict(res, verdict="FAIL", reason="build failed (%s): %s" % (rc, last_error(log))))
            continue
        icfile = os.path.join(testdir, made.group(1))
        try:
            res.update(check(icfile, "random" if distrib == "1" else "lattice",
                             os.path.join(outdir, tag + "_rho.npz")))
        except Exception as exc:
            res.update(verdict="FAIL", reason="check failed: %s: %s" % (type(exc).__name__, exc))
        results.append(res)
    return results


def plot(results, outdir, pdf_path, title, lines):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import report
    cases = [r for r in results if os.path.exists(
        os.path.join(outdir, "%s_%s_rho.npz" % (r["test"], r["ic"])))]
    with PdfPages(pdf_path) as pdf:
        report.text_pages(pdf, title, lines)
        for start in range(0, len(cases), 12):
            fig, axs = plt.subplots(3, 4, figsize=(16, 12))
            for ax, r in zip(axs.flat, cases[start:start + 12]):
                d = np.load(os.path.join(outdir, "%s_%s_rho.npz" % (r["test"], r["ic"])))
                lo = min(d["target"].min(), d["rho"].min())
                hi = max(d["target"].max(), d["rho"].max())
                ax.plot([lo, hi], [lo, hi], color="0.6", lw=1)
                ax.scatter(d["target"][~d["inner"]], d["rho"][~d["inner"]], s=1, color="0.75")
                ax.scatter(d["target"][d["inner"]], d["rho"][d["inner"]], s=1, color="C0")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_title("%s %s  %s  N=%d" % (r["test"], r["ic"], r["verdict"], r["N"]),
                             color="C3" if r["verdict"] != "PASS" else "k", fontsize=10)
                ax.set_xlabel("IC density (setup)")
                ax.set_ylabel("SPH density of the particles")
            for ax in axs.flat[len(cases[start:start + 12]):]:
                ax.axis("off")
            fig.suptitle("IC density check: blue = checked particles, grey = kernel cut by a free surface or a density jump")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nres", type=int, default=32)
    ap.add_argument("--distribs", default="0,3,1")
    ap.add_argument("--tests", default="", help="comma-separated (default: every IC_createsetup setup)")
    ap.add_argument("--exclude", default="", help="comma-separated setups to leave out")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", default="ci_out/ic_setups")
    args = ap.parse_args()
    sys.path[:0] = [os.path.join(ROOT, "setupfiles"), os.path.join(ROOT, "ci")]
    import report
    from IC_createsetup import SETUPS
    exclude = set(args.exclude.split(","))
    tests = [t for t in ([t for t in args.tests.split(",") if t] or SETUPS) if t not in exclude]
    distribs = [d for d in args.distribs.split(",") if d]
    outdir = os.path.abspath(args.out)
    os.makedirs(outdir, exist_ok=True)
    root = tempfile.mkdtemp(prefix="ic_setups_tree_")
    scratch_copy(root)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = [r for rs in pool.map(lambda t: run_test(t, distribs, args.nres, root, outdir,
                                                           args.timeout), tests) for r in rs]
    with open(os.path.join(outdir, "ic_setups.json"), "w") as fh:
        json.dump({"nres": args.nres, "tree": root, "results": results}, fh, indent=1)
    width = max(len(r["test"]) for r in results)
    lines = ["%-*s %-6s %-4s N=%-7s %s%s" % (width, r["test"], r["ic"], r["verdict"], r.get("N", "-"),
                                           r["reason"] or "median dlog10 %+.3f  p90 %.3f" %
                                           (r["med_dlog"], r["p90_dlog"]),
                                           "  [%s]" % r["note"] if r.get("note") else "")
             for r in results]
    count = {v: sum(r["verdict"] == v for r in results) for v in ("PASS", "FAIL", "SKIP")}
    tally = "%(PASS)d pass, %(FAIL)d fail, %(SKIP)d skipped" % count
    print("\n".join(lines + [tally]))
    title = "IC setups at Nres %d: %s" % (args.nres, tally)
    plot(results, outdir, os.path.join(outdir, "ic_setups.pdf"), title, lines)
    fails = [[r["test"], r["ic"], r.get("N", "-"), r["reason"]] for r in results if r["verdict"] == "FAIL"]
    report.step_summary("### " + title + ("\n\n" + report.md_table(("setup", "IC", "N", "reason"), fails)
                                          if fails else ""))
    return 1 if count["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
