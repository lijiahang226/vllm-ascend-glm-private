#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Combine PRs 198, 206, 214 and 220 with the profiling ABI for bound MLA launches.
# Usage: bash tools/prepare_glm54_flashinfer.sh /path/to/local/flashinfer-ascend output.tar.gz
set -euo pipefail
repo=${1:?Specify a local flashinfer-ascend Git repository}
output=${2:?Specify an output .tar.gz file}
base=c2f80e406bc8f745b0c39fdd666b0d7f5babfe97
# Pin the PR bases too, so shallow clones do not need a common history.
qli_base=0414136448699417fa23f497fda24433120b85a5
prof_base=401025aaafb80a734dff8eb5ce61d9aba5d88690
qli=c1a996d8c95d740b44d272f3324eeeaad853136f
prof=1c4b5a4df3d0fa677df8f33cd67c3c706eaa01f9
prolog=d2218639701cefa24de1b2b5476f6bef1d70b2ca
graph_base=f5a0aaa45670b84197bbb68a77df8b395a251a48
graph=433a0d291d8dc2ca645765c90f46ea51b83519ab
expected=0d7af10d5ed96eeeb8e1f3672186f38d9bf65e5c
for rev in "$base" "$qli" "$prof" "$prolog" "$qli_base" "$prof_base" "$graph_base" "$graph"; do
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --no-tags --depth=8 https://gitcode.com/Ascend/flashinfer-ascend.git "$rev"
    fi
done
first=$(git -C "$repo" merge-tree --write-tree --merge-base="$qli_base" "$base" "$qli")
profiled=$(git -C "$repo" merge-tree --write-tree --merge-base="$prof_base" "$first" "$prof")
prolog_tree=$(git -C "$repo" merge-tree --write-tree --merge-base="$base" "$profiled" "$prolog")
upstream=$(git -C "$repo" merge-tree --write-tree --merge-base="$graph_base" "$prolog_tree" "$graph")
# PR 198 adds two profiling arguments to the queued launcher. Adapt only
# PR 220's fixed eager plan in an isolated index, leaving the checkout intact.
tmp=$(mktemp -d)
trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
export GIT_INDEX_FILE="$tmp/index"
git -C "$repo" read-tree "$upstream"
git -C "$repo" apply --cached --unidiff-zero --whitespace=error < "$(dirname "$0")/glm54_mla_launch_compat.patch"
tree=$(git -C "$repo" write-tree)
[[ "$tree" == "$expected" ]] || { echo "Unexpected FlashInfer source tree $tree" >&2; exit 1; }
git -C "$repo" archive --format=tar.gz "$tree" > "$output"
