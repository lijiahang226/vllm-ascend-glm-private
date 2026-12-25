#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build an unmodified FlashInfer source archive with GLM attention and PRs 198, 206 and 214.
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
expected=f22bc8a04607f136dbdbe1c811b4d983105d8dfd
for rev in "$base" "$qli" "$prof" "$prolog" "$qli_base" "$prof_base"; do
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --no-tags --depth=8 https://gitcode.com/Ascend/flashinfer-ascend.git "$rev"
    fi
done
first=$(git -C "$repo" merge-tree --write-tree --merge-base="$qli_base" "$base" "$qli")
profiled=$(git -C "$repo" merge-tree --write-tree --merge-base="$prof_base" "$first" "$prof")
tree=$(git -C "$repo" merge-tree --write-tree --merge-base="$base" "$profiled" "$prolog")
[[ "$tree" == "$expected" ]] || { echo "Unexpected FlashInfer source tree $tree" >&2; exit 1; }
git -C "$repo" archive --format=tar.gz "$tree" > "$output"
