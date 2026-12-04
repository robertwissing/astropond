#!/usr/bin/env bash
# Run every core row the gate admits for one code from the glass jobs' ICs,
# then the row's analysis. Per row, OUT/ID/ holds runtest.log, analysis.log,
# the analysis figures (labelled with the code's name, plus render maps at the
# row's render time), metrics.json and result.json; ci/code_report.py judges
# them.
#
#   ci/run_code.sh CODE IC_DIR [OUT]   CODE = runtest.sh code number
#                                      IC_DIR/ic-<id>/ = a row's glass-job artifact
#                                      (its datafiles/ and initruns/)
#                                      OUT defaults to ci_out/code
#
# Exits 0 once every row was tried; the verdict is code_report.py's.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
code=$1
icdir=$(cd "$2" && pwd)
out=${3:-ci_out/code}
mkdir -p "$out"
out=$(cd "$out" && pwd)
label=$(python ci/matrix.py label "$code")

result() {  # id test status seconds rundir note
    python - "$out/$1/result.json" "$code" "$@" <<'EOF'
import json, sys
path, code, rid, test, status, secs, rundir, note = sys.argv[1:9]
json.dump(dict(id=rid, code=int(code), test=test, status=status,
               seconds=int(secs), rundir=rundir, note=note), open(path, "w"), indent=1)
EOF
}

for id in $(python ci/matrix.py rows --code "$code"); do
    d="$out/$id"
    mkdir -p "$d"
    test=$(python ci/matrix.py get "$id" test)
    if [ ! -d "$icdir/ic-$id" ]; then
        result "$id" "$test" noic 0 "" "the glass job left no IC"
        continue
    fi
    cp -a "$icdir/ic-$id/." "test_cases/$test/"

    eval "set -- $(python ci/matrix.py args "$id" "$code")"
    t0=$(date +%s)
    bash runtest.sh "$@" > "$d/runtest.log" 2>&1
    rc=$?
    secs=$(( $(date +%s) - t0 ))
    rundir=""
    for desc in "test_cases/$test"/*/run-description.txt; do
        [ -f "$desc" ] && [ "$(stat -c %Y "$desc")" -ge "$t0" ] && rundir=$(dirname "$desc")
    done
    if [ -n "$rundir" ]; then
        mkdir -p "$d/run"
        cp "$rundir"/*.log "$rundir"/*.txt "$rundir"/*.in "$rundir"/output/*.log "$d/run/" 2>/dev/null
    fi
    note=""
    grep -q "IC_createsetup.py\|glassgen.cli" "$d/runtest.log" && note="IC rebuilt (the glass job's IC was not reused)"
    if [ "$rc" -ne 0 ] || [ -z "$rundir" ]; then
        tail -30 "$d/runtest.log"
        result "$id" "$test" runfail "$secs" "$rundir" "runtest exit $rc${note:+; $note}"
        continue
    fi

    eval "set -- $(python ci/matrix.py get "$id" flags)"
    t=$(python ci/matrix.py get "$id" render)
    [ -z "$t" ] || set -- "$@" --render --render-times "$t" --render-res 256
    ANALYSIS_METRICS_JSON="$d/metrics.json" MPLBACKEND=Agg \
        python "setupfiles/IC_analysis_$test.py" "$rundir" "$@" --labels "$label" --save "$d/$id" > "$d/analysis.log" 2>&1
    arc=$?
    if [ "$arc" -ne 0 ]; then
        tail -30 "$d/analysis.log"
        result "$id" "$test" analysisfail "$secs" "$rundir" "analysis exit $arc${note:+; $note}"
        continue
    fi
    result "$id" "$test" ok "$secs" "$rundir" "$note"
    echo "$id: ok in $secs s"
done
exit 0
