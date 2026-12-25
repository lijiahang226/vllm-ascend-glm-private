#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use PR 222's complete runtime and keep the profiling ABI for bound MLA launches.
# Usage: bash tools/prepare_glm54_flashinfer.sh /path/to/local/flashinfer-ascend output.tar.gz
set -euo pipefail
repo=${1:?Specify a local flashinfer-ascend Git repository}
output=${2:?Specify an output .tar.gz file}
# This head already contains the QLI, D192 and graph kernels from PRs 206, 214 and 220.
attention=9e0361c4bcd64e732b4d88912bad03c52b5b769a
prof_base=401025aaafb80a734dff8eb5ce61d9aba5d88690
prof=1c4b5a4df3d0fa677df8f33cd67c3c706eaa01f9
expected=db09a308e6b6d31f8a0de28326db82171b821a59
for rev in "$attention" "$prof_base" "$prof"; do
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --no-tags --depth=8 https://gitcode.com/Ascend/flashinfer-ascend.git "$rev"
    fi
done
upstream=$(git -C "$repo" merge-tree --write-tree --merge-base="$prof_base" "$attention" "$prof")
# PR 198 adds two profiling arguments to the queued launcher. Adapt only
# PR 220's fixed eager plan in an isolated index, leaving the checkout intact.
tmp=$(mktemp -d)
trap 'rm -f "$tmp/index" "$tmp/index.lock"; rmdir "$tmp"' EXIT
export GIT_INDEX_FILE="$tmp/index"
git -C "$repo" read-tree "$upstream"
git -C "$repo" apply --cached --unidiff-zero --whitespace=error < "$(dirname "$0")/glm54_mla_launch_compat.patch"
tree=$(git -C "$repo" write-tree)
[[ "$tree" == "$expected" ]] || { echo "Unexpected FlashInfer source tree $tree" >&2; exit 1; }
git -C "$repo" archive --format=tar.gz --mtime="$(git -C "$repo" show -s --format=%cI "$attention")" "$tree" > "$output"
