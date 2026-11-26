#!/usr/bin/env bash
# Build one matrix row's pre-IC, glass and final IC without any code build,
# requiring the glass to converge, and collect the glass summaries and plots
# written by this run into OUT/ID.
#
#   ci/run_glass.sh ID [OUT]        OUT defaults to ci_out/glass
#
# Exit status is runtest's: 0 when every glass converged and the IC exists.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
id=$1
out=${2:-ci_out/glass}
mkdir -p "$out/$id"

test=$(python ci/matrix.py get "$id" test) || exit 1
eval "set -- $(python ci/matrix.py args "$id" 0)"

t0=$(date +%s)
RUNTEST_IC_ONLY=1 GLASS_REQUIRE_CONVERGED=1 bash runtest.sh "$@" > "$out/$id/runtest.log" 2>&1
status=$?
echo "$id: runtest exit $status in $(( $(date +%s) - t0 )) s"

for f in "test_cases/$test/initruns/"*_summary.json \
         "test_cases/$test/initruns/"*_denserr.png \
         "test_cases/$test/initruns/"*_history.png; do
    [ -f "$f" ] && [ "$(stat -c %Y "$f")" -ge "$t0" ] && cp "$f" "$out/$id/"
done
[ "$status" -ne 0 ] && tail -20 "$out/$id/runtest.log"
exit "$status"
