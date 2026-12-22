#!/usr/bin/env bash
# Private MHD-TP ChaNGa profile currently used for development and validation.
# This is opt-in; codes/changa/build_config.sh remains the public default.

CHANGA_REFERENCE_SRC="/mn/stornext/d17/extragalactic/personal/robertwi/Projects/ICGEN/sims/OPTKERNELSIMS/newtests/ChaNGA_claude/hpc_setup/CHANGA/changaMHDTP"
CHANGA_DEFAULT_CHARM_SOURCE="../charm"
CHANGA_DEFAULT_UTILITY_SOURCE="../utility"
CHANGA_CHARM_COMPONENTS=(bin include lib tmp)

# Reproduce the established private-tree baseline.  Physics/EOS switches are
# profile-owned below so semantic resolution cannot accidentally contradict
# user-provided flags.
CHANGA_COMMON_CONFIGURE_FLAGS=(
    --enable-isph
    --enable-onesidekernel
    --enable-gdforce
    --enable-checkquality
    --enable-arch=avx
)
# Compiler CPU target (-march/-mtune): "native" = the build host's CPU, "" = generic x86-64.
CHANGA_CPU_TARGET="${CHANGA_CPU_TARGET-native}"

# The builds `all` produces: each entry is a full RUNPHYSICS set.
CHANGA_BUILD_SETS=(
    "hydro"
    "mhd"
    "mhd eos=barotropic"
    "hydro eos=isor"
)

# Physics is ADDITIVE: each token contributes its own configure flags and a
# build is their union, so a new axis value is one line rather than a row per
# combination. Gravity is a RUNTIME parameter and contributes nothing.
changa_physics_configure_flags() {  # $1 = one set token
    case "$1" in
        hydro|grav|eos=adiabatic)
            ;;
        mhd)
            printf '%s\n' --enable-mhd
            ;;
        eos=barotropic)
            printf '%s\n' --enable-barotropic
            ;;
        eos=isor)
            printf '%s\n' --enable-isor
            ;;
        fdm)
            printf '%s\n' --enable-fdm --enable-fdmdebug
            ;;
        *)
            return 1
            ;;
    esac
}

# Physics modules (bare tokens that are neither physics nor an axis), as
# Gasoline's: each adds its configure flags.
#   shearingbox  the sliding patch (Hill's equations, any shear rate dShearQ,
#                shear-periodic x boundaries), set at run time by bPatch and
#                the patch parameters in the .param
changa_module_configure_flags() {  # $1 = one module token
    case "$1" in
        shearingbox)
            printf '%s\n' --enable-slidingpatch
            ;;
        *)
            return 1
            ;;
    esac
}

# The additive map IS the capability statement, so the name is only composed
# once every physics token in the set is one this config knows. That keeps
# `supports`/`resolve` refusing an unbuildable token, not just the build step.
# A module joins the name as in Gasoline's profile label.
changa_profile_for() {
    local token name
    for token in $(build_set_physics "$1"); do
        changa_physics_configure_flags "$token" >/dev/null || return 1
    done
    name="$(build_set_profile_name "$1")"
    for token in $(build_set_modules "$1"); do
        changa_module_configure_flags "$token" >/dev/null || return 1
        name="$name-${token//[!A-Za-z0-9]/-}"
    done
    printf '%s\n' "$name"
}

changa_print_capabilities() {
    cat <<'EOF'
ChaNGa private MHD-TP physics tokens (additive -- a build is the union of its
tokens; grav is a runtime parameter and contributes no flag):
  hydro                  -> (none)
  grav                   -> (none)
  mhd                    -> --enable-mhd
  eos=adiabatic          -> (none, the default)
  eos=barotropic         -> --enable-barotropic
  eos=isor               -> --enable-isor (locally isothermal disk: cs = dDiskHr R^-dDiskq)
  fdm                    -> --enable-fdm --enable-fdmdebug (fuzzy-DM quantum pressure on dark particles;
                            fdmdebug adds the test output .aqp)
Physics modules (bare tokens in the set):
  shearingbox            -> --enable-slidingpatch (shearbox branch)
The build is named <hydro|mhd>[_<eos>][_fdm][-<module>].
EOF
}
