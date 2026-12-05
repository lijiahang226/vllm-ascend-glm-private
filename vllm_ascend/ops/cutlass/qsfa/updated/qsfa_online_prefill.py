"""Route uniform, full-TopK online Prefill from eager or ACL Graph by tensor shape."""

import torch

from .qsfa_phys64 import _MODE2_QUERY_DIM, HEAD_DIM, Q_ROWS, _zero_len
from .qsfa_uniform_partition import model_offsets


def run_prefill(q, kv, indices, table, lengths, span, scale):
    batch, pages = table.shape
    # Direct-output address calculations in the cached and tiled kernels use int32.
    rows_per_launch = 1 + (2**31 - 1) // (Q_ROWS * _MODE2_QUERY_DIM)
    chunk = max(1, rows_per_launch // span)
    workspace = None
    options = {}
    if pages <= 80:
        from .store_first_attention import _run_quant_mode2 as attention
    elif pages <= 1024:
        from .qsfa_tile_attention import _run_quant_mode2 as attention

        options["context_policy"] = True
    else:
        from .qsfa_group_wide import _run_quant_mode2 as attention

        chunk = 1 if span == 8192 else batch
        options["resident_prefill"] = True
        options["context_policy"] = batch == 20
        if span >= 4096 and batch * span >= 32768 and pages >= 2048:
            from .qsfa_dma_padding import PITCH, pack_subset

            # Four sequences share a workspace which is reused in stream order.
            chunk = min(batch, 4)
            workspace = kv.new_empty((chunk * pages, 128, 1, PITCH), dtype=torch.uint8)
            identity = torch.arange(chunk * pages, dtype=torch.int32, device=q.device)
            options["context_policy"] = 2

    result = q.new_empty((q.shape[0], Q_ROWS, HEAD_DIM))
    # At the full-TopK transition a partly occupied final page can make the
    # leading queries short. Isolate those queries to keep a single short row
    # from replaying every subsequent query on that core.
    lower = (pages - 1) * 128 + 1
    prefix = span + 2047 - lower
    if 0 < prefix <= 127 and 2 * prefix < span and pages <= 80:
        from .predecode import predecode
        from .qsfa_group_wide import _run_quant_mode2 as direct

        suffix = span - prefix
        # Gather only the short prefixes. The long suffixes stay in their original buffers.
        heads = q.view(batch, span, *q.shape[1:])[:, :prefix].contiguous().view(-1, *q.shape[1:])
        head_ids = indices.view(batch, span, *indices.shape[1:])[:, :prefix].contiguous().view(-1, *indices.shape[1:])
        head_out = result.new_empty((batch * prefix, Q_ROWS, HEAD_DIM))
        with model_offsets(batch, prefix, q.device) as offsets:
            direct(
                heads,
                kv,
                head_ids,
                table,
                offsets,
                None,
                (lengths - suffix).clamp_min(0),
                None,
                None,
                scale,
                3,
                False,
                True,
                destination=head_out,
            )
        result.view(batch, span, Q_ROWS, HEAD_DIM)[:, :prefix].copy_(head_out.view(batch, prefix, Q_ROWS, HEAD_DIM))
        # All per-sequence suffixes use the same physical KV allocation on this stream.
        prepared = predecode(kv) if kv.shape[0] <= 2048 else None
        with model_offsets(1, suffix, q.device) as offsets:
            for seq in range(batch):
                tail = slice(seq * span + prefix, (seq + 1) * span)
                attention(
                    q[tail],
                    kv,
                    indices[tail],
                    table[seq : seq + 1],
                    offsets,
                    None,
                    lengths[seq : seq + 1],
                    None,
                    None,
                    scale,
                    3,
                    False,
                    True,
                    destination=result[tail],
                    prepared_kv=prepared,
                )
        return result, _zero_len(q.device)
    for first in range(0, batch, chunk):
        last = min(batch, first + chunk)
        rows = slice(first * span, last * span)
        view = table[first:last]
        if workspace is not None:
            options["aligned"], view = pack_subset(kv, view, workspace, identity)
        with model_offsets(last - first, span, q.device) as offsets:
            attention(
                q[rows],
                kv,
                indices[rows],
                view,
                offsets,
                None,
                lengths[first:last],
                None,
                None,
                scale,
                3,
                False,
                True,
                destination=result[rows],
                **options,
            )
    return result, _zero_len(q.device)
