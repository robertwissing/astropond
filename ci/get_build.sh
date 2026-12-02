#!/usr/bin/env bash
# Fetch a code's sources at the commits pinned in ci/upstreams.tsv, then build
# it with codes/<code>/build_<code>.sh.
#
#   ci/get_build.sh <code> [--fetch-only]
#
# <code> is a codes/<dir> name (runtest.sh CODE_SLUG). A source directory that
# already exists is left alone; a commit other than the pinned one is
# reported. UPSTREAM=head checks out each row's branch head instead (the drift
# check). A private row ("secret:NAME") is fetched only when the environment
# variable NAME holds its clone URL.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
code=${1:?usage: ci/get_build.sh <code> [--fetch-only]}
[ -d "codes/$code" ] || { echo "no codes/$code"; exit 1; }

found=0
while IFS=$'\t' read -r name dir url commit branch; do
    case "$name" in ''|'#'*|name) continue ;; esac
    case "$dir" in "codes/$code/"*) ;; *) continue ;; esac
    found=1
    if [ -e "$dir/.git" ]; then
        have=$(git -C "$dir" rev-parse HEAD)
        [ "$have" = "$commit" ] || echo "$name: $dir is at ${have:0:12}, pinned ${commit:0:12} (left as is)"
        continue
    fi
    private=0
    if [[ $url == secret:* ]]; then
        var=${url#secret:}
        url=${!var:-}
        [ -n "$url" ] || { echo "$name: \$$var not set, private source skipped"; continue; }
        private=1
    fi
    ref=$commit
    [ "${UPSTREAM:-pinned}" = head ] && ref=$branch
    echo "$name: fetching $ref into $dir"
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    # One commit deep when the server serves a bare SHA; full history otherwise.
    if git -C "$dir" fetch -q --depth 1 origin "$ref"; then
        git -C "$dir" checkout -q FETCH_HEAD
    else
        git -C "$dir" fetch -q origin
        git -C "$dir" checkout -q "$ref" 2>/dev/null || git -C "$dir" checkout -q "origin/$ref"
    fi
    if [ -f "$dir/.gitmodules" ]; then
        git -C "$dir" submodule update -q --init --recursive --depth 1
    fi
    # the clone URL of a private source may carry a token
    if [ "$private" = 1 ]; then
        git -C "$dir" remote remove origin
    fi
done < ci/upstreams.tsv
[ "$found" = 1 ] || { echo "no ci/upstreams.tsv rows under codes/$code/"; exit 1; }
[ "${2:-}" = --fetch-only ] && exit 0

build="codes/$code/build_${code%++}.sh"
args=()
case $code in
    gasoline|changa)
        # Managed adapters build every configured set. A fetched private tree
        # is built with its own config; runtest.sh picks the same pair when
        # <CODE>_DIR names that tree.
        args=(all)
        var=$(echo "$code" | tr '[:lower:]' '[:upper:]')
        if [ -d "codes/$code/$code-private" ]; then
            export "${var}_SRC=$root/codes/$code/$code-private"
            export "${var}_BUILD_CONFIG=$root/codes/$code/build_config_private.sh"
            # a private tree that tracks no Makefile gets codes/<code>/Makefile.private
            if [ -f "codes/$code/Makefile.private" ] && [ ! -f "codes/$code/$code-private/Makefile" ]; then
                cp "codes/$code/Makefile.private" "codes/$code/$code-private/Makefile"
            fi
        fi
        ;;
esac
if [ "$code" = changa ] && [ ! -x codes/changa/charm/bin/charmc ]; then
    echo "building: Charm++ multicore-linux-x86_64"
    ( cd codes/changa/charm && ./build ChaNGa multicore-linux-x86_64 --with-production -j"${JOBS:-4}" )
fi
echo "building: $build ${args[*]}"
bash "$build" "${args[@]}"
