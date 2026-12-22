#!/usr/bin/env bash
# Reference Gasoline build capabilities for this testsuite.
# A private/site fork may provide an alternate file through
# GASOLINE_BUILD_CONFIG without changing runtest.sh or build_gasoline.sh.

GASOLINE_REFERENCE_SRC="/mn/stornext/d17/extragalactic/personal/robertwi/Projects/ICGEN/sims/OPTKERNELSIMS/newtests/gasoline_claude/gasoline_claude/"
GASOLINE_DEFAULT_TARGET="spx"
GASOLINE_DEFAULT_COMPILER="mpicc"
# Compiler CPU target (-march/-mtune): "native" = the build host's CPU, "" = generic x86-64.
GASOLINE_CPU_TARGET="${GASOLINE_CPU_TARGET-native}"
GASOLINE_DEFAULT_KERNEL="KERNELOPTIMIZED"

# Paths are relative to GASOLINE_SRC unless absolute. The reference spx target
# compiles both the Gasoline tree and its sibling MPI MDL implementation.
GASOLINE_SOURCE_INPUTS=(
    .
    ../mdl/mpi
)

GASOLINE_COMMON_DEFINES=(
    GASOLINE
    DTADJUST
    DODVDS
    DIFFUSION
    VSIGVISC
    GDFORCE
    ISPH
)

# The builds `all` produces. Each entry is a full RUNPHYSICS set -- the same
# thing a test declares -- not a profile name.
GASOLINE_BUILD_SETS=(
    "hydro"
    "mhd"
    "mhd eos=barotropic"
    "hydro eos=isor"
)

# Cooling-module axis.  Orthogonal to physics and EOS: the module is selected by
# make variables (COOLING_OBJ/COOLING_DEF, and COOLING_LIB for modules that need
# one) that live OUTSIDE CODE_DEF, in a Makefile this repo gitignores -- so they
# are invisible to the build fingerprint unless the adapter passes them itself.
# It does, which also makes the Makefile's own cooling lines dead for managed
# builds, exactly as its CODE_DEF lines already are.
#
# The default reproduces the historical build (cooling_metal linked, inert
# unless bGasCooling=1).  Do not change it without rebaselining every test:
# `#ifndef NOCOOLING` branches reach the hydro path (uDot handling), so the
# choice is not purely cosmetic for a run that never cools.
GASOLINE_DEFAULT_COOLING="metal"
GASOLINE_COOLING_OPTIONS=(
    none
    metal
)

# Emit one NAME=VALUE make variable per line for a cooling selection.  Emitting
# LINES rather than a fixed pair is what lets a module contribute its own
# COOLING_LIB (grackle) without changing the adapter.
gasoline_cooling_make_vars() {
    case "$1" in
        none)
            printf '%s\n' 'COOLING_OBJ=' 'COOLING_DEF=-DNOCOOLING'
            ;;
        metal)
            printf '%s\n' 'COOLING_OBJ=cooling_metal.o' 'COOLING_DEF=-DCOOLING_METAL'
            ;;
        *)
            return 1
            ;;
    esac
}

# Physics is ADDITIVE: every token of the RUNPHYSICS set contributes its own
# defines and the build is their union. There is no table of combinations, so a
# new axis value is ONE line here instead of a row per combination it can occur
# in. Gravity is a RUNTIME parameter in Gasoline, so it contributes nothing.
gasoline_physics_defines() {  # $1 = one set token -> the defines it contributes
    case "$1" in
        hydro|grav|eos=adiabatic)
            ;;
        mhd)
            printf '%s\n' MHD
            ;;
        eos=barotropic)
            printf '%s\n' BAROTROPIC
            ;;
        eos=isor)
            printf '%s\n' ISOR
            ;;
        *)
            return 1
            ;;
    esac
}

# The additive map IS the capability statement, so the name is only composed
# once every physics token in the set is one this config knows. That keeps
# `supports`/`resolve` refusing an unbuildable token, not just the build step.
gasoline_profile_for() {
    local token
    for token in $(build_set_physics "$1"); do
        gasoline_physics_defines "$token" >/dev/null || return 1
    done
    for token in $(build_set_modules "$1"); do
        gasoline_module_defines "$token" >/dev/null || return 1
    done
    build_set_profile_name "$1"
}

# Physics MODULES carried by the RUNPHYSICS set (runtest.sh passes them with
# in the set).  A module is a capability that is orthogonal to the profile above:
# it adds defines rather than selecting one.  A module may carry a VARIANT after
# `=`, which is how one module offers more than one build without inventing a
# second token:
#   starform          plain star formation.
#   starform=divvoff  the same module with gasoline's convergent-flow criterion
#                     compiled out.  starform.c refuses divv >= 0 and a box at
#                     rest gives exactly zero, so the analytic rate arm cannot
#                     form a single star without it; the case that TESTS the
#                     criterion (vmode=1) asks for plain `starform` instead.
#   turbdriving       an Ornstein-Uhlenbeck turbulent forcing term in the
#                     momentum equation, driven from the StXxx parameters the
#                     setup writes into the .param.  A test that stirs its own
#                     box cannot run at all without it, so it is a capability of
#                     the TEST and belongs in its set -- not a campaign flag.
#                     The SCHEME a driven run uses (reconstruction, its limiter,
#                     the resistivity operator) is NOT part of this: those are
#                     numerical choices that belong in extra_build_flags.sh, and
#                     a build that differs only in them is still the same
#                     capability.
#   shearingbox       the sliding patch: Hill's equations (Coriolis and tidal
#                     terms, q = dShearQ) and shear-periodic x boundaries, set at
#                     run time by bPatch, dCentMass, dOrbDist and
#                     bPatchVerticalGravity in the .param.
gasoline_module_defines() {
    case "$1" in
        starform)
            printf '%s\n' STARFORM
            ;;
        starform=divvoff)
            printf '%s\n' STARFORM DIVVOFF
            ;;
        turbdriving)
            printf '%s\n' OUTURBDRIVER
            ;;
        shearingbox)
            printf '%s\n' SLIDING_PATCH
            ;;
        *)
            return 1
            ;;
    esac
}

gasoline_print_capabilities() {
    cat <<'EOF'
Gasoline physics tokens (additive -- a build is the union of its tokens;
grav is a runtime parameter and contributes no define):
  hydro                  -> (none)
  grav                   -> (none)
  mhd                    -> -DMHD
  eos=adiabatic          -> (none, the default)
  eos=barotropic         -> -DBAROTROPIC
  eos=isor               -> -DISOR (locally isothermal disk: cs = dDiskHr R^-dDiskq)
The build is named <hydro|mhd>[_<eos>]: hydro, mhd, hydro_barotropic,
mhd_barotropic, hydro_isor.

Cooling module (cooling= in the set, or --cooling; orthogonal to the profile):
  none                   -> -DNOCOOLING, no cooling object
  metal                  -> -DCOOLING_METAL, cooling_metal.o   (default)

Physics modules (bare tokens in the set, or --modules; orthogonal to both):
  starform               -> -DSTARFORM
  starform=divvoff       -> -DSTARFORM -DDIVVOFF
  turbdriving            -> -DOUTURBDRIVER
  shearingbox            -> -DSLIDING_PATCH
EOF
}
