# GIZMO hydro (MFM) config for the testsuite (code=5, binary GIZMO).
# Periodic-box hydro test problems (sedov, kh, gresho, ...) with NO self-gravity,
# so no PMGRID/FFTW is required. Adiabatic ideal-gas EOS defaults to gamma=5/3.
# Non-cubic-box tests get BOX_LONG_Y/BOX_LONG_Z appended per aspect by adapter.sh.
HYDRO_MESHLESS_FINITE_MASS     # mesh-free Lagrangian finite-mass (MFM) Godunov hydro
BOX_PERIODIC                   # periodic finite box
SELFGRAVITY_OFF                # pure hydro test problems: gravity off (no FFTW/PMGRID)
MULTIPLEDOMAINS=16             # domain decomposition for load balancing
INPUT_IN_DOUBLEPRECISION       # the shared AREPO/GADGET IC writer emits double precision
OUTPUT_IN_DOUBLEPRECISION      # snapshots in double precision (clean round-trip via the AREPO reader)
OUTPUT_ADDITIONAL_RUNINFO      # write energy.txt/info.txt/timings.txt (else GIZMO auto-enables IO_REDUCED_MODE -> only cpu.txt)
