# GIZMO MHD (MFM + MAGNETIC) config for the testsuite (code=5, binary GIZMO_mhd).
# Same as Config_hydro.sh + MHD. div(B) control via GIZMO's default Dedner+Powell
# cleaning. Used for orzag, currentsheet, abcflow, ponomarenko, mhd* tests.
# Non-cubic-box tests get BOX_LONG_Y/BOX_LONG_Z appended per aspect by adapter.sh.
HYDRO_MESHLESS_FINITE_MASS     # mesh-free Lagrangian finite-mass (MFM) Godunov hydro
MAGNETIC                       # top-level MHD switch (Dedner+Powell div-B cleaning by default)
MHD_CONSTRAINED_GRADIENT=1     # Hopkins constrained-gradient method on top of cleaning for lower div(B)
BOX_PERIODIC                   # periodic finite box
SELFGRAVITY_OFF                # pure (M)HD test problems: gravity off (no FFTW/PMGRID)
MULTIPLEDOMAINS=16             # domain decomposition for load balancing
INPUT_IN_DOUBLEPRECISION       # the shared AREPO/GADGET IC writer emits double precision
OUTPUT_IN_DOUBLEPRECISION      # snapshots in double precision (clean round-trip via the AREPO reader)
OUTPUT_ADDITIONAL_RUNINFO      # write energy.txt/info.txt/timings.txt (else GIZMO auto-enables IO_REDUCED_MODE -> only cpu.txt)
OUTPUT_BFIELD_DIVCLEAN_INFO    # write per-particle div(B) ("DivergenceOfMagneticField") so the analysis can report the h|divB|/|B| cleaning metric (matches AREPO/gasoline)
