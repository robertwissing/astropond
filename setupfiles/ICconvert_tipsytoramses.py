#!/usr/bin/env python
"""Convert a gasoline/tipsy IC into a RAMSES GridIC + namelist (code=4).

RAMSES has no file-based hydro IC, so we deposit the SPH field onto a fine uniform
grid with our petkova interpolation (sph_interp.gridic.write_grid_ic), write the
portable GridIC binary `ic_gridic.bin` into the RAMSES run dir, and generate a
namelist whose `&INIT_PARAMS condinit_kind='gridic'` makes the testsuite condinit
patch read it. The SAME file drives a uniform run (levelmin=levelmax) or an AMR run
(levelmin<levelmax; coarse cells volume-average the fine GridIC cells).

    ICconvert_tipsytoramses.py <input> <rundir> --levelmax L [--levelmin l]
                               [--grid uniform|amr] [--method petkova|sph]
                               [--boxsize Lx]

  input    tipsy snapshot (datafiles/run.00000).
  rundir   RAMSES run dir; writes <rundir>/ic_gridic.bin and <rundir>/run.nml.

Run times/gamma come from the gasoline .param beside the input. RAMSES's periodic
domain is a cube of side dxPeriod (x must be the longest axis); a shorter axis is
run as whole periods of it when that period is a whole number of cells dividing
the cube side, else it must be uniform and the GridIC keeps its average only
(see cube_axes). ICconvert_ramsestotipsy.py crops the output back to the box.
An isolated IC (bPeriodic=0) runs in a cube of twice its extent with
reflecting walls (no mass or energy leaves; gravity stays isolated), one level
finer so the IC keeps 2**levelmin cells across, its empty cells filled with a
thin background (fill_vacuum); bDoGravity turns on RAMSES's Poisson solver
(isolated: monopole boundary potential).
MHD: a genuinely NONZERO BField aux switches to the MHD GridIC
(6 div-free face-B components) + an hlld MHD namelist for ramses3d_mhd (built
with the suite_mhd condinit patch); an all-zero BField aux (e.g. sedov) stays
on the hydro path.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from sph_interp.gridic import (write_grid_ic, read_grid_ic, save_grid_ic, FACES,
                               isolated_cube, fill_vacuum)
from ICconvert_common import find_sibling_param, read_gasoline_param, has_nonzero_b as _has_nonzero_b




def _param(path):
    """Thin delegate to the shared parser.
    Kept as a module-level name because other modules import it."""
    return read_gasoline_param(path)


def _f(vals, key, default=None):
    try:
        return float(vals[key])
    except (KeyError, ValueError):
        return default


def cube_axes(box, npx):
    """(per-axis deposit cell counts, axes to average) for running `box` in
    RAMSES's cubic domain of side box[0] with npx cells per side.

    condinit reads the GridIC with cubic cells of side box[0]/npx and wraps
    each axis by its own count, so an axis whose period is a whole number of
    those cells and divides the cube side is repeated exactly; any other axis
    is deposited at about that resolution and averaged to one cell, which
    condinit repeats across the cube (right only for a field uniform along it).
    """
    L = box[0]
    if max(box) > L * (1 + 1e-12):
        sys.exit(f"ERROR: box {tuple(box)}: RAMSES runs a cube of side dxPeriod, "
                 f"so x must be the longest axis.")
    counts, flat = [], []
    for ax, l in enumerate(box):
        n, k = npx * l / L, L / l
        if abs(n - round(n)) < 1e-9 and abs(k - round(k)) < 1e-9:
            counts.append(int(round(n)))
        else:
            counts.append(max(4, int(round(n))))
            flat.append(ax)
    return counts, flat


def average_axes(g, axes):
    """Average a GridIC dict over `axes`, conserving mass, momentum and total
    energy; returns the largest deviation from the average along them, relative
    to each field's largest magnitude (density, speed, pressure, B)."""
    ax = tuple(axes)
    rho = g["rho"]
    v = [g[k] for k in ("vx", "vy", "vz")]
    e = g["P"] / (g["gamma"] - 1.0) + 0.5 * rho * sum(c * c for c in v)
    groups = [[rho], v, [g["P"]]] + ([[g[k] for k in FACES]] if g["mhd"] else [])
    dev = 0.0
    for fs in groups:
        scale = max(float(np.abs(f).max()) for f in fs)
        if scale > 0:
            dev = max(dev, max(float(np.abs(f - f.mean(axis=ax, keepdims=True)).max())
                               for f in fs) / scale)
    m = rho.mean(axis=ax, keepdims=True)
    mv = [(rho * c).mean(axis=ax, keepdims=True) / m for c in v]
    ekin = 0.5 * m * sum(c * c for c in mv)
    g["P"] = (g["gamma"] - 1.0) * (e.mean(axis=ax, keepdims=True) - ekin)
    g["rho"] = m
    g["vx"], g["vy"], g["vz"] = mv
    if g["mhd"]:
        for k in FACES:
            g[k] = g[k].mean(axis=ax, keepdims=True)
    return dev


def write_namelist(path, gas, boxlen, levelmin, levelmax, gamma, amr,
                   mass_sph=None, m_refine=8.0, mhd=False, np_ranks=1,
                   poisson=False, walls=False):
    """Write a RAMSES namelist for a condinit='gridic' hydro run.

    AMR refinement is QUASI-LAGRANGIAN (mass-based, RAMSES's standard
    strategy): a cell refines when it holds more than `m_refine * mass_sph`
    of gas, so the grid resolution follows the mass exactly like SPH's does
    -- the SPH-comparable mode. `mass_sph` should be the mean BASE-cell mass
    (Mtot / 2**(3*levelmin)); with m_refine=8 a cell splits when its children
    would each carry ~the base-cell mean."""
    dDelta = _f(gas, "dDelta", 0.01)
    nSteps = int(_f(gas, "nSteps", 0) or 0)
    iOut = int(_f(gas, "iOutInterval", 1) or 1)
    tend = (nSteps or 1) * dDelta
    dtout = iOut * dDelta
    # explicit output times 0, dtout, 2*dtout, ... tend
    nout = max(1, int(round(tend / dtout))) if dtout > 0 else 1
    touts = [min(i * dtout, tend) for i in range(1, nout + 1)]
    tout_str = ",".join("%.8g" % t for t in touts)

    # hlld (riemann2d for the 2D corner fluxes of the CT induction update) is
    # the accurate MHD choice; the hydro solver only knows the string 'hllc'.
    riemann = "riemann='hlld'\nriemann2d='hlld'" if mhd else "riemann='hllc'"

    # ngridmax is a PER-RANK allocation (uold etc. scale with it): keep the
    # serial-validated 2M total but split it across MPI ranks, with a floor
    # generous enough for boundary/load imbalance on small test grids.
    ngridmax = max(200000, -(-2000000 // max(1, np_ranks)))

    refine = ""
    if amr:
        nlev = max(levelmax, 1)
        mref_str = ",".join("%.8g" % m_refine for _ in range(nlev))
        refine = (
            "&REFINE_PARAMS\n"
            "interpol_var=1\n"
            "interpol_type=0\n"
            f"mass_sph={mass_sph:.10g}\n"
            f"m_refine={mref_str}\n"
            "/\n")
    # reflecting walls on all six faces (bound_type 1), so the budget of an
    # isolated collapse stays closed; the boundary regions are coarse cells
    # outside the [0, boxlen]^3 domain
    bounds = """&BOUNDARY_PARAMS
nboundary=6
ibound_min=-1,+1,-1,-1,-1,-1
ibound_max=-1,+1,+1,+1,+1,+1
jbound_min= 0, 0,-1,+1,-1,-1
jbound_max= 0, 0,-1,+1,+1,+1
kbound_min= 0, 0, 0, 0,-1,+1
kbound_max= 0, 0, 0, 0,-1,+1
bound_type= 1, 1, 1, 1, 1, 1
/
""" if walls else ""
    # nremap: load-balance every 10 coarse steps — a no-op in serial (ncpu=1)
    # but required for MPI AMR runs (RAMSESNP>1), where refinement would
    # otherwise pile new grids onto the initial decomposition forever.
    nml = f"""&RUN_PARAMS
hydro=.true.
poisson={'.true.' if poisson else '.false.'}
nrestart=0
nremap=10
ncontrol=1
verbose=.false.
/

&AMR_PARAMS
levelmin={levelmin}
levelmax={levelmax}
ngridmax={ngridmax}
nexpand=1
boxlen={boxlen:.8g}
/

&INIT_PARAMS
condinit_kind='gridic'
nregion=1
region_type='square'
/

&OUTPUT_PARAMS
noutput={len(touts)}
tout={tout_str}
/

&HYDRO_PARAMS
gamma={gamma:.10g}
courant_factor=0.8
scheme='muscl'
slope_type=1
{riemann}
/

{refine}
{bounds}"""
    with open(path, "w") as f:
        f.write(nml)


def main(argv=None):
    pa = argparse.ArgumentParser(prog="ICconvert_tipsytoramses")
    pa.add_argument("input")
    pa.add_argument("rundir")
    pa.add_argument("--levelmax", type=int, required=True,
                    help="finest level RAMSES may refine to")
    pa.add_argument("--levelmin", type=int, default=None,
                    help="base level; the GridIC is deposited at npx=2**levelmin "
                         "(= the SPH per-axis resolution for a matched "
                         "comparison). Default = levelmax (uniform run); "
                         "levelmax-2 for --grid amr")
    pa.add_argument("--grid", choices=["uniform", "amr"], default="uniform")
    pa.add_argument("--method", choices=["petkova", "sph"], default="petkova")
    pa.add_argument("--m-refine", type=float, default=8.0,
                    help="quasi-Lagrangian refinement: refine a cell holding "
                         "more than m_refine * (mean base-cell mass) of gas")
    pa.add_argument("--boxsize", type=float, default=None,
                    help="force a cubic box of this side (default: the .param "
                         "dx/dy/dzPeriod)")
    pa.add_argument("--np", type=int, default=1, dest="np_ranks",
                    help="MPI ranks the run will use; scales the per-rank "
                         "ngridmax in the namelist")
    args = pa.parse_args(argv)

    gas = _param(find_sibling_param(args.input))
    gamma = _f(gas, "dConstGamma", 5.0 / 3.0)
    if args.boxsize is not None:
        box = [args.boxsize] * 3
    else:
        lx = _f(gas, "dxPeriod", 1.0)
        box = [lx, _f(gas, "dyPeriod", lx), _f(gas, "dzPeriod", lx)]
    isolated = int(_f(gas, "bPeriodic", 1)) == 0
    grav = int(_f(gas, "bDoGravity", 0)) == 1
    levelmax = args.levelmax
    levelmin = args.levelmin
    if levelmin is None:
        levelmin = levelmax if args.grid == "uniform" else max(1, levelmax - 2)
    amr = (args.grid == "amr") and (levelmin < levelmax)
    if isolated:
        side, m_part = isolated_cube(args.input)
        box = [side] * 3
        levelmin, levelmax = levelmin + 1, levelmax + 1
    boxlen = box[0]

    # The GridIC is deposited at the BASE resolution (npx = 2**levelmin): for a
    # matched SPH-vs-grid comparison levelmin is set so 2**levelmin = the SPH
    # per-axis resolution -- the coarse regions have the same element count in
    # both codes, and AMR refinement (quasi-Lagrangian, mass-based) adds dynamic
    # range ABOVE the SPH IC resolution during the run, like SPH's Lagrangian
    # adaptivity. Finer-than-base cells at t=0 subsample the GridIC piecewise-
    # constant (the condinit volume-average degenerates to a single-cell lookup),
    # which adds no information but stays conservative.
    npx = 2 ** levelmin
    counts, flat = cube_axes(box, npx)
    mhd = _has_nonzero_b(args.input)
    os.makedirs(args.rundir, exist_ok=True)

    ic_path = os.path.join(args.rundir, "ic_gridic.bin")
    write_grid_ic(args.input, ic_path, npx=tuple(counts), method=args.method, mhd=mhd,
                  box=np.array(box), gamma=gamma)
    if flat:
        gic = read_grid_ic(ic_path)
        dev = average_axes(gic, flat)
        save_grid_ic(ic_path, gic)
        names = ",".join("xyz"[a] for a in flat)
        print(f"  box {box[0]:g} x {box[1]:g} x {box[2]:g} in a cube of side {boxlen:g}: "
              f"averaged over {names} (largest relative deviation {dev:.2g})")
        if dev > 0.25:
            sys.exit(f"ERROR: the IC varies along {names} (deviation {dev:.2g}), "
                     f"which RAMSES's cube cannot repeat.")
    if isolated:
        gic = read_grid_ic(ic_path)
        rho_bg = fill_vacuum(gic)
        save_grid_ic(ic_path, gic)
        print(f"  isolated IC: cube of side {boxlen:g}, reflecting walls, "
              f"background density {rho_bg:.3g}" + (", self-gravity" if grav else ""))
    if mhd:
        print("  MHD IC (nonzero B): GridIC carries the 6 div-free face-B "
              "components; hlld MHD namelist written — run with ramses3d_mhd.")

    # quasi-Lagrangian refinement scale: the mean base-cell mass, from the
    # GridIC just written (exact -- petkova conserves the SPH total mass); an
    # isolated box is mostly background, so there the SPH particle mass
    mass_sph = None
    if amr:
        mass_sph = (m_part if isolated else
                    float(read_grid_ic(ic_path)["rho"].mean()) * (boxlen / npx) ** 3)

    nml_path = os.path.join(args.rundir, "run.nml")
    write_namelist(nml_path, gas, boxlen, levelmin, levelmax, gamma, amr,
                   mass_sph=mass_sph, m_refine=args.m_refine, mhd=mhd,
                   np_ranks=args.np_ranks, poisson=grav, walls=isolated)
    print("Wrote %s (levelmin=%d levelmax=%d %s%s) and %s"
          % (ic_path, levelmin, levelmax,
             "AMR" if amr else "uniform", " MHD" if mhd else "", nml_path))


if __name__ == "__main__":
    main()
