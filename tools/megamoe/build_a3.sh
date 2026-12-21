#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build an isolated A3 MegaMoe vendor for images with a routed-only kernel.
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    echo "Usage: $0 <ops-transformer checkout or source archive> <new output directory> [CANN third-party directory]" >&2
    exit 2
fi

rev=45165b5291971d543af86bed63d4f16963a32c01
archive_sha=d69060b6ef64852bfa02179b1c3a622578ba53ab9558889c594333d61f84467d
src=$(realpath -e "$1")
extra=()
if (( $# == 3 )); then
    deps=$(realpath -e "$3")
    extra+=("--cann_3rd_lib_path=$deps")
fi
mkdir -- "$2"
out=$(realpath -e "$2")
mkdir "$out/src" "$out/opp"
if [[ -d "$src" ]]; then
    git -C "$src" archive "$rev" | tar -x -C "$out/src"
else
    echo "$archive_sha  $src" | sha256sum -c -
    tar -xzf "$src" --strip-components=1 -C "$out/src"
fi

cd "$out/src"
bash build.sh --pkg --noaicpu --soc=ascend910_93 --ops=mega_moe --vendor_name=megamoe \
    "${extra[@]}" -j8 -O3
shopt -s nullglob
packages=(build_out/*.run)
if (( ${#packages[@]} != 1 )); then
    echo "Expected exactly one MegaMoe installer in build_out" >&2
    exit 1
fi
bash "${packages[0]}" --quiet --install-path="$out/opp"

vendor="$out/opp/vendors/megamoe_transformer"
library="$vendor/op_api/lib/libcust_opapi.so"
nm -D --defined-only "$library" > "$out/symbols.txt"
for symbol in aclnnMegaMoe aclnnMegaMoeGetWorkspaceSize; do
    grep -Eq "[[:space:]]${symbol}(@@[^ ]+)?$" "$out/symbols.txt"
done
kernels="$vendor/op_impl/ai_core/tbe/kernel/ascend910_93/mega_moe"
find "$kernels" -type f -name '*.o' -size +0c -print -quit | grep -q .
test -s "$vendor/bin/set_env.bash"
printf 'Activate before starting any worker: source %q\n' "$vendor/bin/set_env.bash"
