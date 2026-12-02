#!/usr/bin/env bash
# Run a test command; when it fails under GitHub Actions, print every failing
# test (pytest -rfE summary lines, unittest FAIL/ERROR blocks with their last
# exception line) as an error annotation. Exits with the command's status.
#
#   ci/annotate.sh python -m pytest -q -rfE tests/
set -uo pipefail
log=$(mktemp)
"$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ] && [ -n "${GITHUB_ACTIONS:-}" ]; then
    python - "$log" <<'EOF'
import re
import sys

lines = open(sys.argv[1], errors="replace").read().splitlines()
found = []
for i, ln in enumerate(lines):
    m = re.match(r"(FAILED|ERROR) (\S+\.py\S*.*)$", ln)          # pytest -rfE
    if m:
        found.append((m.group(1), m.group(2)))
        continue
    m = re.match(r"(FAIL|ERROR): (.+)$", ln)                     # unittest
    if m and i > 0 and lines[i - 1].startswith("====="):
        last = ""
        for nxt in lines[i + 2:]:
            if nxt.startswith(("=====", "-----")) or nxt.startswith("Ran "):
                break
            if nxt.strip():
                last = nxt.strip()
        found.append((m.group(1), f"{m.group(2)}: {last}"))
enc = lambda s: s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")  # noqa: E731
for kind, msg in found[:10]:
    print(f"::error title={kind}::{enc(msg[:900])}")
if len(found) > 10:
    print(f"::error title=more failures::{len(found) - 10} more, see the log")
EOF
fi
rm -f "$log"
exit "$rc"
