#!/usr/bin/env python
"""Check the summaries IC_interp_demo.py writes with --summary-json.

    python ci/check_interp_demo.py OUT/summary_disk.json OUT/summary_merger.json ...

Per summary:
  * conserving deposits (coarse sph-scatter, coarse petkova) hold the SPH mass;
    on an open set the Uniform/AMR grids are the synthetic box, which clips
    kernel support, so petkova there may only lose mass, and at most OPEN_LOSS;
  * every geometry's interpolated field tracks the particle field (Pearson r and
    median grid/SPH ratio, from the fidelity page);
  * every figure exists, decodes, and is not blank.
Exits 1 on any failure.
"""
import json
import math
import os
import sys

import numpy as np

# |mass/expected - 1| ceilings, as in setupfiles/_bench_interp.py
MASS_TOL = {
    ("sph-scatter", "UniformGrid"): 1e-12,
    ("sph-scatter", "AMRGrid"): 1e-12,
    ("sph-scatter", "VoronoiGrid"): 1e-12,
    ("petkova", "UniformGrid"): 1e-8,
    ("petkova", "AMRGrid"): 1e-8,
    ("petkova", "VoronoiGrid"): 1e-4,
}
OPEN_LOSS = 1e-2

# geometry -> (min r, median grid/SPH ratio range); thin-disk Uniform/AMR at
# N=20k measure r=0.77, median 0.84, the other sets r>0.96
FIDELITY = {
    "UniformGrid": (0.70, (0.80, 1.20)),
    "AMRGrid": (0.70, (0.80, 1.20)),
    "VoronoiGrid": (0.95, (0.90, 1.10)),
}

# fraction of pixels differing from the corner colour; the main panel page is
# all images (measured 0.46-0.51), the others are line plots (0.07-0.39)
MIN_INK_MAIN = 0.25
MIN_INK = 0.03


def ink_fraction(path):
    import matplotlib.image as mpimg
    a = np.asarray(mpimg.imread(path), dtype=float)
    a = a[..., :3] if a.ndim == 3 else a[..., None]
    return float((np.abs(a - a[0, 0]).sum(-1) > 0.05).mean())


def check(summary_path):
    with open(summary_path) as fh:
        s = json.load(fh)
    fails = []
    open_set = not all(s["periodic"])
    sph_mass = s["budget"]["sph_mass"]

    for label, meshes in s["budget"]["meshes"].items():
        method = next((m for m, _ in MASS_TOL if f"[{m}]" in label), None)
        if method is None:
            continue
        for mesh, v in meshes.items():
            rel = v["mass"] / sph_mass - 1.0
            tol = MASS_TOL[(method, mesh)]
            if open_set and method == "petkova" and mesh != "VoronoiGrid":
                ok = -OPEN_LOSS <= rel <= tol
                want = f"in [{-OPEN_LOSS:g}, {tol:g}]"
            else:
                ok = abs(rel) <= tol
                want = f"|.| <= {tol:g}"
            if not ok:
                fails.append(f"mass {label} {mesh}: {rel:+.3e}, want {want}")

    for mesh, (rmin, (lo, hi)) in FIDELITY.items():
        f = s["fidelity"].get(mesh)
        if f is None:
            fails.append(f"fidelity {mesh}: missing")
            continue
        r, med = f["r"], f["median_ratio"]
        if not (r >= rmin):
            fails.append(f"fidelity {mesh}: r = {r:.4f} < {rmin}")
        if not (lo <= med <= hi):
            fails.append(f"fidelity {mesh}: median grid/SPH = {med:.4f} "
                         f"outside [{lo}, {hi}]")

    if len(s["figures"]) < 4:
        fails.append(f"figures: {len(s['figures'])} written, want 4")
    for i, fig in enumerate(s["figures"]):
        if not os.path.isfile(fig):
            fails.append(f"figure {fig}: missing")
            continue
        try:
            ink = ink_fraction(fig)
        except Exception as exc:
            fails.append(f"figure {fig}: unreadable ({exc})")
            continue
        need = MIN_INK_MAIN if i == 0 else MIN_INK
        if ink < need:
            fails.append(f"figure {fig}: ink {ink:.3f} < {need} (blank?)")

    name = s["source"]
    worst = max((abs(v["mass"] / sph_mass - 1.0)
                 for lab, m in s["budget"]["meshes"].items() if "[" in lab
                 and "gather" not in lab for v in m.values()), default=math.nan)
    rs = ", ".join(f"{k} {v['r']:.3f}" for k, v in s["fidelity"].items()
                   if k in FIDELITY)
    print(f"{name}: n={s['n']}  worst conserving |dM/M|={worst:.2e}  r: {rs}  "
          f"-> {'FAIL' if fails else 'ok'}")
    for f in fails:
        print(f"    {f}")
    return not fails


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    ok = [check(p) for p in argv]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
