#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ref=$1
destination=$2
unset GIT_ALTERNATE_OBJECT_DIRECTORIES
git init --quiet "$destination"
git -C "$destination" remote add origin https://github.com/vllm-project/vllm.git
git -C "$destination" fetch --no-tags --depth=1 --filter=blob:none origin "$ref"
commit=$(git -C "$destination" rev-parse --verify 'FETCH_HEAD^{commit}')

# Seed Git's object database from the compressed snapshot. Checkout still uses
# the pinned Git tree, including file modes, symlinks and export-ignored files.
snapshot=$(mktemp)
trap 'rm -f -- "$snapshot"' EXIT
curl --fail --location --silent --show-error --retry 3 --connect-timeout 10 --max-time 240 \
  "https://codeload.github.com/vllm-project/vllm/tar.gz/$commit" -o "$snapshot"
python - "$snapshot" <<'PY' | git -C "$destination" fast-import --quiet --done
import shutil
import sys
import tarfile

out = sys.stdout.buffer
with tarfile.open(sys.argv[1], "r|gz") as archive:
    for member in archive:
        if member.isfile():
            out.write(f"blob\ndata {member.size}\n".encode())
            shutil.copyfileobj(archive.extractfile(member), out)
            out.write(b"\n")
        elif member.issym():
            target = member.linkname.encode("utf-8", "surrogateescape")
            out.write(f"blob\ndata {len(target)}\n".encode() + target + b"\n")
out.write(b"done\n")
PY
git -C "$destination" checkout --quiet --detach "$commit"
