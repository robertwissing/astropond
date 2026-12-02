#!/bin/bash
# PKDGRAV3 run adapter. PKDGRAV3 reads the tipsy IC natively and writes tipsy
# snapshots, so there is no IC conversion: preparing a run means generating its
# .par from the gasoline .param, and collecting one means writing the
# gasoline-style .log the analysis framework expects beside the snapshots.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../adapter_common.sh"

adapter_parse_args "$@"

case "$ADAPTER_COMMAND" in
prepare)
    adapter_require build_dir binary icfile runname paramfile analysisdir ncores
    iout="$(adapter_param iOutInterval)"
    if [ -z "$iout" ]; then
        adapter_die "Error: missing iOutInterval in $RD_paramfile"
    fi
    # the box (bPeriodic, dxPeriod) comes from the .param beside the IC
    pkdpar="$RD_runname/run.par"
    echo "python ${RD_analysisdir}/IC_pkdgrav3_param.py datafiles/$RD_icfile.00000 $RD_runname $pkdpar" >&2
    python "${RD_analysisdir}/IC_pkdgrav3_param.py" \
        "datafiles/$RD_icfile.00000" "$RD_runname" "$pkdpar" >&2 ||
        adapter_die "Error: PKDGRAV3 .par generation failed."
    # One rank with one MDL thread per physical core (-sz). Without -sz MDL
    # starts a thread per configured CPU, SMT siblings included, in every rank;
    # several single-thread ranks trip MDL's cache-request assertion. Open MPI
    # binds a single rank to one core, which would stack every thread on it.
    printf '%s\n' env OMPI_MCA_hwloc_base_binding_policy=none mpirun -np 1 \
        "$RD_build_dir/$RD_binary" -sz "$RD_ncores" "$pkdpar"
    ;;
collect)
    adapter_require runname icfile paramfile current_dir
    iout="$(adapter_param iOutInterval)"
    # PKDGRAV3 snapshots are already tipsy (<runname>/<runname>.<NNNNN>); just
    # write the gasoline-style .log (box params) the analysis framework needs.
    python "$RD_current_dir/setupfiles/ICconvert_pkdgrav3totipsy.py" \
        "$RD_runname" "$RD_runname" "$iout" "datafiles/$RD_icfile.param"
    ;;
*)
    adapter_die "unknown command: $ADAPTER_COMMAND (prepare|collect)"
    ;;
esac
