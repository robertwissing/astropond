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

# The additive map IS the capability statement, so the name is only composed
# once every physics token in the set is one this config knows. That keeps
# `supports`/`resolve` refusing an unbuildable token, not just the build step.
changa_profile_for() {
    local token
    for token in $(build_set_physics "$1"); do
        changa_physics_configure_flags "$token" >/dev/null || return 1
    done
    # ChaNGa has no module axis, so any leftover token is one nothing understands.
    [ -z "$(build_set_modules "$1")" ] || return 1
    build_set_profile_name "$1"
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
The build is named <hydro|mhd>[_<eos>][_fdm].
EOF
}
