#!/usr/bin/env python
"""End-to-end check of glassgen + glassresample on a small periodic glass.

    python ci/check_resample.py [--nside 16] [--recon-count 6000] [--out DIR]

Steps, each through the command-line tools exactly as a user runs them:
  1. glassgen relaxes a random nside^3 start in the unit box to a glass
     (--require-converged), and a uniform BField aux is attached to it;
  2. glassresample --op split, then --op merge on the split output;
  3. glassresample --op reconstruct --count N on the glass.
Every stage is measured with glassgen's own SPH density (nsmooth 64) against
the uniform target: particle count, total mass, density error, minimum pair
spacing, and the BField aux (split/merge treat it as extensive and must
conserve its sum; reconstruct transfers it as a field). Writes resample_summary.json and
resample.pdf (the stage table and a density slice + histogram per stage) into
--out and exits 1 when a check fails.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "icgenerator", "glassgen_python")
SETUP = os.path.join(ROOT, "setupfiles")
sys.path[:0] = [PKG, SETUP, os.path.dirname(os.path.abspath(__file__))]

import readtipsy as tip                                     # noqa: E402
from glassgen.kernels import W0, wzero_wc2                  # noqa: E402
from glassgen.neighbors import NeighborList                 # noqa: E402
from glassgen.sph_core import density_loop                  # noqa: E402
import report                                               # noqa: E402

NSMOOTH = 64
BOX = np.ones(3)
B0 = np.array([1.0, 0.0, 0.0])

# Ceilings per stage. denserr = mean |rho/rho0 - 1|; dmin = min pair distance
# over the mean spacing (V/N)^(1/3); dnoise = mean |rho_child/rho_parent - 1|.
# Measured at nside 16 (4 threads): glass 0.0028 / 0.89, split 0.027 / 0.85
# with dnoise 0.027, merge 0.0047 / 0.75, reconstruct 0.017 / 0.90 at -1.2%
# of the requested count, reconstructed B within 2.1% of B0.
LIMITS = {
    "glass": dict(denserr=0.01, dmin=0.6),
    "split": dict(denserr=0.04, dmin=0.6, dnoise=0.04),
    "merge": dict(denserr=0.02, dmin=0.5),
    "reconstruct": dict(denserr=0.03, dmin=0.6, count_tol=0.05, B_dev=0.05),
}
MASS_TOL = 1e-5                     # float32 tipsy masses


def run(cmd, log):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [PKG, SETUP] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    if rc != 0:
        with open(log) as fh:
            tail = fh.read()[-3000:]
        raise RuntimeError(f"{' '.join(cmd)} -> exit {rc}\n{tail}")
    return dt


def write_preic(path, n, seed=0):
    rng = np.random.default_rng(seed)
    g = np.zeros((n, 12), dtype=np.float32)
    g[:, 0] = 1.0 / n
    g[:, 1:4] = rng.uniform(-0.5, 0.5, (n, 3))
    g[:, 7] = 1.0
    g[:, 8] = 1.0
    g[:, 9] = 0.1
    hdr = np.array([n, 3, n, 0, 0, 0])
    tip.writetipsy(g, np.zeros((0, 9)), np.zeros((0, 11)), path, hdr)


def read_gas(path):
    g, _, _, _, _ = tip.readtipsy(path)
    pos = np.ascontiguousarray(g[:, 1:4], dtype=np.float64)
    mass = np.ascontiguousarray(g[:, 0], dtype=np.float64)
    B = None
    if os.path.exists(path + ".BField"):
        B, _ = tip.readtipsyVecaux(path, "BField")
        B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    return pos, mass, B


def sph_rho(pos, mass):
    nl = NeighborList(BOX, NSMOOTH, build_transpose=False)
    idx, h, _, _ = nl.update(pos)
    rho = np.empty(len(pos))
    density_loop(pos, mass, h, idx, BOX, True, rho, W0 * wzero_wc2(NSMOOTH))
    return rho


def measure(path, mtot):
    from scipy.spatial import cKDTree
    pos, mass, B = read_gas(path)
    rho = sph_rho(pos, mass)
    wrapped = np.mod(pos + 0.5 * BOX, BOX)
    dq, _ = cKDTree(wrapped, boxsize=BOX).query(wrapped, k=2)
    dx = (BOX.prod() / len(pos)) ** (1.0 / 3.0)
    err = np.abs(rho / mtot - 1.0)
    m = dict(n=len(pos), mass_rel=float(mass.sum() / mtot - 1.0),
             denserr=float(err.mean()), denserr_p95=float(np.percentile(err, 95)),
             denserr_max=float(err.max()), dmin=float(dq[:, 1].min() / dx),
             outside=int((np.abs(pos) > 0.5 * BOX + 1e-6).any(axis=1).sum()),
             B_dev=(None if B is None else float(np.abs(B - B0).max())),
             B_sum=(None if B is None else B.sum(axis=0).tolist()))
    return m, pos, rho / mtot - 1.0


def check_stage(stage, m, n_want, n_glass, fails):
    lim = LIMITS[stage]
    tol = lim.get("count_tol", 0.0)
    if abs(m["n"] - n_want) > tol * n_want:
        fails.append(f"{stage}: {m['n']} particles, want {n_want}"
                     + (f" +/- {tol:.0%}" if tol else ""))
    if abs(m["mass_rel"]) > MASS_TOL:
        fails.append(f"{stage}: total mass off by {m['mass_rel']:+.2e}")
    if m["outside"]:
        fails.append(f"{stage}: {m['outside']} particles outside the box")
    if not m["denserr"] <= lim["denserr"]:
        fails.append(f"{stage}: denserr {m['denserr']:.4f} > {lim['denserr']}")
    if not m["dmin"] >= lim["dmin"]:
        fails.append(f"{stage}: dmin/dx {m['dmin']:.3f} < {lim['dmin']}")
    if "dnoise" in m and not m["dnoise"] <= lim["dnoise"]:
        fails.append(f"{stage}: dnoise {m['dnoise']:.4f} > {lim['dnoise']}")
    if m["B_dev"] is None:
        fails.append(f"{stage}: BField aux not carried")
    elif "B_dev" in lim:
        if m["B_dev"] > lim["B_dev"]:
            fails.append(f"{stage}: BField differs from B0 by {m['B_dev']:.3f}")
    else:
        flux = np.asarray(m["B_sum"]) / n_glass - B0
        if np.abs(flux).max() > MASS_TOL:
            fails.append(f"{stage}: BField sum changed by "
                         f"{np.abs(flux).max():.2e} per glass particle")


def plot(stages, pdf):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(stages), figsize=(4 * len(stages), 7.6),
                            gridspec_kw=dict(height_ratios=[1.0, 0.6]))
    for k, (name, (m, pos, d)) in enumerate(stages.items()):
        sl = np.abs(pos[:, 2]) < 0.5 * (BOX.prod() / len(pos)) ** (1 / 3)
        ax = axs[0, k]
        sc = ax.scatter(pos[sl, 0], pos[sl, 1], c=d[sl], s=6, cmap="RdBu_r",
                        vmin=-0.05, vmax=0.05)
        ax.set_aspect("equal")
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.5, 0.5)
        ax.set_title(f"{name}  N={m['n']}\n<|drho|>={m['denserr']:.4f}  "
                     f"dmin/dx={m['dmin']:.2f}", fontsize=10)
        axs[1, k].hist(d, bins=60, range=(-0.08, 0.08), color="0.3")
        axs[1, k].set_xlabel(r"$\rho/\rho_0-1$")
    fig.colorbar(sc, ax=axs[0, :].tolist(), shrink=0.8,
                 label=r"$\rho/\rho_0-1$ (slab $|z|<dx/2$)")
    pdf.savefig(fig)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nside", type=int, default=16)
    ap.add_argument("--recon-count", type=int, default=6000)
    ap.add_argument("--out", default="resample_ci")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    d = os.path.abspath(args.out)
    n = args.nside ** 3
    py = sys.executable
    resample = [py, "-m", "glassgen.resample_cli"]
    times = {}

    write_preic(f"{d}/pre", n)
    times["glass"] = run([py, "-m", "glassgen.cli", "-I", f"{d}/pre", "-o",
                          f"{d}/glass", "-s", str(NSMOOTH), "--box", "1", "1", "1",
                          "--summary-json", f"{d}/glass_summary.json",
                          "--require-converged"], f"{d}/glass.log")
    glass = f"{d}/glass_IC"
    tip.writetipsyVecaux(np.tile(B0, (n, 1)), "BField", glass)
    times["split"] = run(resample + ["-I", glass, "--box", "1", "1", "1",
                                     "--op", "split", "-o", f"{d}/split"],
                         f"{d}/split.log")
    times["merge"] = run(resample + ["-I", f"{d}/split.00000", "--box", "1", "1",
                                     "1", "--op", "merge", "-o", f"{d}/merge"],
                         f"{d}/merge.log")
    times["reconstruct"] = run(resample + ["-I", glass, "--box", "1", "1", "1",
                                           "--op", "reconstruct", "--count",
                                           str(args.recon_count), "-o",
                                           f"{d}/recon"], f"{d}/recon.log")

    mtot = 1.0
    stages, fails = {}, []
    for name, path, n_want in (("glass", glass, n),
                               ("split", f"{d}/split.00000", 2 * n),
                               ("merge", f"{d}/merge.00000", n),
                               ("reconstruct", f"{d}/recon.00000",
                                args.recon_count)):
        m, pos, dr = measure(path, mtot)
        if name == "split":
            parent = stages["glass"][2] + 1.0
            m["dnoise"] = float(np.abs((dr + 1.0) / np.repeat(parent, 2)
                                       - 1.0).mean())
        m["seconds"] = round(times[name], 1)
        stages[name] = (m, pos, dr)
        check_stage(name, m, n_want, n, fails)

    with open(f"{d}/glass_summary.json") as fh:
        gs = json.load(fh)
    if not gs.get("converged"):
        fails.append(f"glass: not converged ({gs.get('stop_reason')})")

    lines, rows = [], []
    for name, (m, _, _) in stages.items():
        dn = f"{m['dnoise']:.4f}" if "dnoise" in m else ""
        lines.append(f"{name:<12s} N={m['n']:<6d} dM/M={m['mass_rel']:+.1e}  "
                     f"denserr mean/p95/max={m['denserr']:.4f}/{m['denserr_p95']:.4f}/"
                     f"{m['denserr_max']:.4f}  dmin/dx={m['dmin']:.3f}"
                     f"{'  dnoise=' + dn if dn else ''}  ({m['seconds']} s)")
        rows.append([name, m["n"], f"{m['mass_rel']:+.1e}",
                     f"{m['denserr']:.4f} / {m['denserr_p95']:.4f} / {m['denserr_max']:.4f}",
                     f"{m['dmin']:.3f}", dn, m["seconds"]])
    verdict = "FAIL" if fails else "ok"
    lines += [""] + [f"FAIL {f}" for f in fails] + [f"resample check: {verdict}"]
    print("\n".join(lines))
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(f"{d}/resample.pdf") as pdf:
        report.text_pages(pdf, f"glassresample: {verdict}", lines)
        plot(stages, pdf)
    report.step_summary(f"### glassresample: {verdict}\n\n" + report.md_table(
        ("stage", "N", "dM/M", "denserr mean / p95 / max", "dmin/dx", "dnoise", "s"), rows)
        + "".join(f"\n- FAIL {f}" for f in fails))
    with open(f"{d}/resample_summary.json", "w") as fh:
        json.dump(dict(nside=args.nside, recon_count=args.recon_count,
                       limits=LIMITS, glass=gs,
                       stages={k: v[0] for k, v in stages.items()},
                       failures=fails), fh, indent=1)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
