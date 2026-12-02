"""Generate a PKDGRAV3 `.par` parameterfile from a gasoline/tipsy `.param`.

PKDGRAV3 reads tipsy ICs natively (achInFile) and writes tipsy snapshots
(`{name}.{step:05d}`), so this is the ONLY pkdgrav3-specific artefact: the run
parameterfile. The `.par` is Python syntax (key = value), optionally importing
helpers; for the SPH hydro model it needs `from PKDGRAV import HYDRO_MODEL`.

Mapping gasoline `.param` -> pkdgrav3 `.par`:
  (tipsy IC path)         -> achInFile
  <runname>               -> achOutName  (+ achOutPath '<dir>/{name}.{step:05d}{type}')
  dDelta                  -> dDelta
  nSteps                  -> nSteps
  iOutInterval            -> iOutInterval
  nSmooth                 -> nSmooth (SPH target neighbour number)
  bPeriodic               -> bPeriodic
  dxPeriod                -> dPeriod (periodic box side)
  bDoGravity              -> bDoGravity (pkdgrav3 defaults to gravity on)
  (tipsy IC gas eps)      -> dSoft (hydro only; see below)
  dEta                    -> dEta (hydro + gravity: eps/a timestep)

HYDRO_MODEL.SPH needs two settings pkdgrav3 does not default:
  bNewKDK = True  -- only the new KDK loop integrates SPH; the default loop
                     computes SPH forces once at start-up and then kicks with
                     gravity alone, so the gas never moves.
  dSoft           -- for SPH particles the tipsy eps column is read as the
                     smoothing length and the softening set to 1.0, which makes
                     the tree walk open every cell (O(N^2) over all replicas).
With gravity on, pkdgrav3 falls back to bGravStep when no timestep criterion is
set, and bGravStep only runs in the old KDK loop (assert). SPH + gravity therefore
uses gasoline's default eps/a criterion, dt = dEta*sqrt(eps/|a|):
bAccelStep = bEpsAccStep = True.

Units: dKpcUnit, dMsolUnit and dMeanMolWeight are copied from the gasoline
.param. pkdgrav3 then converts the tipsy temperature column with
u = dGasConst/((gamma-1)*mu) * T from the same cgs constants as the suite's
IC writer, so the temperature round-trips exactly.
"""
import os

from sph_interp._arepo.arepo_param import read_gasoline_param, _f, _i


def build_par_lines(gas, infile, outname, outpath, boxsize=None,
                    hydro=True, soft=None, extra=None):
    """Ordered list of '.par' lines (str) from a parsed gasoline dict.

    infile   : tipsy IC path (read natively; no conversion).
    outname  : achOutName (base name for snapshots/log).
    outpath  : achOutPath template, e.g. '<rundir>/{name}.{step:05d}{type}'.
    boxsize  : periodic box side (else dxPeriod).
    hydro    : True -> SPH hydro model (HYDRO_MODEL.SPH) + builtin ideal gas.
    soft     : global gravitational softening (dSoft) for the hydro model.
    """
    dDelta = _f(gas, "dDelta")
    if dDelta is None or dDelta <= 0:
        raise ValueError("gasoline .param has no usable dDelta (base timestep)")
    nSteps = _i(gas, "nSteps", 0)
    iOut = _i(gas, "iOutInterval", nSteps or 1)
    nSmooth = _i(gas, "nSmooth", 64)
    if boxsize is None:
        boxsize = _f(gas, "dxPeriod", 1.0)

    L = []
    L.append("# PKDGRAV3 parameter file generated from a gasoline .param by")
    L.append("#   sph_interp/_pkdgrav3/pkdgrav3_param.py  (do not hand-edit)")
    if hydro:
        L.append("from PKDGRAV import HYDRO_MODEL")
    L.append("")
    L.append('achInFile       = "%s"' % infile)
    L.append('achOutName      = "%s"' % outname)
    L.append('achOutPath      = "%s"' % outpath)
    L.append("")
    L.append("# Non-cosmological, code units.")
    L.append("bComove         = False")
    L.append("bPeriodic       = %s" % bool(_i(gas, "bPeriodic", 1)))
    L.append("bEwald          = False")
    L.append("dPeriod         = %.12g" % boxsize)
    L.append("")
    L.append("iStartStep      = 0")
    L.append("nSteps          = %d" % nSteps)
    L.append("dDelta          = %.12g" % dDelta)
    L.append("iOutInterval    = %d" % iOut)
    gravity = bool(_i(gas, "bDoGravity", 1))
    L.append("bDoGravity      = %s" % gravity)
    L.append("")
    if hydro:
        L.append("# SPH hydro, builtin ideal-gas EOS, gasoline units.")
        L.append("hydro_model       = HYDRO_MODEL.SPH")
        L.append("bNewKDK           = True")
        if soft is not None:
            L.append("dSoft             = %.12g" % soft)
        if gravity:
            L.append("bAccelStep        = True")
            L.append("bEpsAccStep       = True")
            L.append("dEta              = %.12g" % _f(gas, "dEta", 0.2))
        L.append("nSmooth           = %d" % nSmooth)
        L.append("bGasBuiltinIdeal  = True")
        L.append("dConstGamma       = %.12g" % (_f(gas, "dConstGamma", 5.0 / 3.0)))
        L.append("dMsolUnit         = %.12g" % _f(gas, "dMsolUnit", 1.0))
        L.append("dKpcUnit          = %.12g" % _f(gas, "dKpcUnit", 1.0))
        L.append("dMeanMolWeight    = %.12g" % _f(gas, "dMeanMolWeight", 1.0))
        L.append("")
    L.append("# I/O / performance")
    L.append("bOverwrite      = True")
    # unordered memory leaves the snapshot fields of a particle mismatched
    L.append("bMemUnordered   = False")
    L.append("bDoDensity      = False")
    L.append("bVDetails       = True")

    if extra:
        for k, v in extra.items():
            L.append("%-15s = %s" % (k, v))
    return L


def write_run_param(gas_param_path, out_path, infile, outname, outpath,
                    boxsize=None, hydro=True, soft=None, extra=None):
    """Write a pkdgrav3 `.par` at `out_path` from the gasoline `.param`. Returns
    the parsed gasoline dict."""
    gas = read_gasoline_param(gas_param_path)
    lines = build_par_lines(gas, infile, outname, outpath, boxsize=boxsize,
                            hydro=hydro, soft=soft, extra=extra)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return gas
