# SPDX-License-Identifier: Apache-2.0


def grouped_short_prefill_capacity(rows: int) -> int | None:
    """Use a power-of-two output of at least 1,024 rows, discarding at most 32 rows."""
    if rows < 1:
        return None
    capacity = 1 << (rows - 1).bit_length()
    return capacity if capacity >= 1024 and capacity - rows <= 32 else None
