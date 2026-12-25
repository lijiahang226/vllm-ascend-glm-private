# SPDX-License-Identifier: Apache-2.0
"""Verify a single-device GLM-5.4 MTP5 decode export from torch_npu."""

import argparse
import csv
from collections import Counter
from decimal import Decimal
from pathlib import Path

_CATLASS = "_mla_prolog_kernel"
_NATIVE = "MlaPrologV3"
_TARGET = 106
_DRAFT = 5


def check_step(names):
    embeddings = [i for i, name in enumerate(names) if name.startswith("aclnnEmbedding_")]
    post = [i for i, name in enumerate(names) if name == "_post_update_kernel"]
    if len(embeddings) != _DRAFT + 1 or len(post) != 1 or not embeddings[0] < post[0] < embeddings[1]:
        raise ValueError("Expected target embedding, post-update and five draft embeddings")
    target = names[embeddings[0] : post[0]].count(_CATLASS)
    draft = tuple(
        names[start:stop].count(_CATLASS)
        for start, stop in zip(embeddings[1:], embeddings[2:] + [len(names)], strict=True)
    )
    return target, draft, names.count(_CATLASS), names.count(_NATIVE)


def validate(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        data = sorted(csv.DictReader(handle), key=lambda row: Decimal(row["Start Time(us)"]))
    if len({row["Device_id"] for row in data}) != 1:
        raise ValueError("Expected one device")
    names = [row["Name"] for row in data]
    starts = [i for i, name in enumerate(names) if name == "_expand_idx_mapping_kernel"]
    if len(starts) < 3:
        raise ValueError("Need at least three decode steps to exclude both edges")
    counts = Counter(check_step(names[a:b]) for a, b in zip(starts[1:-1], starts[2:], strict=True))
    expected = (_TARGET, (1,) * _DRAFT, _TARGET + _DRAFT, 0)
    for (target, draft, total, native), steps in counts.items():
        print(f"{steps} steady steps, target={target}, draft={draft}, CATLASS={total}, native={native}")
    if set(counts) != {expected}:
        raise ValueError(f"Expected (target, draft, total, native) = {expected} in every steady step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel_details", type=Path)
    try:
        validate(parser.parse_args().kernel_details)
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"FAIL {exc}") from exc
    print("PASS GLM-5.4 MTP5 decode MLA Prolog")
