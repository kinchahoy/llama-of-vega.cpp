#!/usr/bin/env bash
# Lists upstream changes to the files that gfx906 replaces with its own copy. Such a change merges without a conflict but has no effect on HIP.
# Port what is useful, then set the commit below to the merged upstream commit. Usage: check_copies.sh [upstream-commit] [-p]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)/ggml/src/ggml-cuda"

PORTED=927f2a29ac # upstream commit up to which the copies are current
declare -A COPIES=(
    [fattn-tile.cuh]=gfx906/attention/fattn-tile-gfx906.cuh
    [gated_delta_net.cu]=gfx906/gdn/gated_delta_net-gfx906.cuh
    [top-k.cu]=gfx906/ops/top-k-gfx906.cuh
)

to=${1:-upstream/master}
rc=0
for f in "${!COPIES[@]}"; do
    git diff --quiet "$PORTED" "$to" -- "$f" && continue
    rc=1
    echo "== $f changed upstream, review ${COPIES[$f]}"
    git --no-pager log --oneline "$PORTED..$to" -- "$f"
    [ "${2:-}" = -p ] && git --no-pager diff "$PORTED" "$to" -- "$f"
done
[ $rc = 0 ] && echo "copies are current with $to"
exit $rc
