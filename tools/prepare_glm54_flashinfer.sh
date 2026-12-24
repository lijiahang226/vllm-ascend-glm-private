#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build an unmodified FlashInfer source archive with both GLM attention and PRs 198 and 206.
# Usage: bash tools/prepare_glm54_flashinfer.sh /path/to/local/flashinfer-ascend output.tar.gz
set -euo pipefail
repo=${1:?Specify a local flashinfer-ascend Git repository}
output=${2:?Specify an output .tar.gz file}
base=c2f80e406bc8f745b0c39fdd666b0d7f5babfe97
qli=c1a996d8c95d740b44d272f3324eeeaad853136f
prof=1c4b5a4df3d0fa677df8f33cd67c3c706eaa01f9
expected=07da782d7bcbbea55deccc2d27bc836de4e42537
for rev in "$base" "$qli" "$prof"; do
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --no-tags --depth=8 https://gitcode.com/Ascend/flashinfer-ascend.git "$rev"
    fi
done
first=$(git -C "$repo" merge-tree --write-tree "$base" "$qli")
ancestor=$(git -C "$repo" merge-base "$base" "$prof")
tree=$(git -C "$repo" merge-tree --write-tree --merge-base="$ancestor" "$first" "$prof")
[[ "$tree" == "$expected" ]] || { echo "Unexpected FlashInfer source tree $tree" >&2; exit 1; }
git -C "$repo" archive --format=tar.gz "$tree" > "$output"
