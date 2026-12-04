# GIZMO self-gravity (MFM) config for the testsuite (code=5, binary GIZMO_grav).
# Isolated self-gravitating collapse problems (evrard, ...): NON-periodic (open,
# infinite box -> isolated gravity BCs, phi->0 at infinity) + tree self-gravity
# with adaptive gas softening. No PMGRID/FFTW is needed: gravity is isolated
# (tree-only, no periodic Ewald/PM mesh). Adiabatic ideal-gas EOS defaults to 5/3.
#
# Differs from Config_hydro.sh by: no BOX_PERIODIC (open box), no SELFGRAVITY_OFF
# (tree gravity ON), + ADAPTIVE_GRAVSOFT_FORGAS. The test's G=1 code-unit value is
# set via GravityConstantInternal=1.0 in the generated parameterfile (gizmo_param.py
# keys off bDoGravity in the gasoline .param), NOT physical G.
HYDRO_MESHLESS_FINITE_MASS     # mesh-free Lagrangian finite-mass (MFM) Godunov hydro
# (no BOX_PERIODIC)            # open/infinite box -> isolated gravity boundary conditions
# (no SELFGRAVITY_OFF)         # tree self-gravity ON (isolated, so no PMGRID/FFTW)
ADAPTIVE_GRAVSOFT_FORGAS       # gas gravitational softening tracks the SPH kernel h (gravity sees the hydro density field)
MULTIPLEDOMAINS=16             # domain decomposition for load balancing
INPUT_IN_DOUBLEPRECISION       # the shared AREPO/GADGET IC writer emits double precision
OUTPUT_IN_DOUBLEPRECISION      # snapshots in double precision (clean round-trip via the AREPO reader)
OUTPUT_ADDITIONAL_RUNINFO      # write energy.txt/info.txt/timings.txt
OUTPUT_POTENTIAL               # potential in every snapshot (E_pot of the per-snapshot energy budget)
