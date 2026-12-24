"""Adapt the public QSFA contract to the single-pool CATLASS DSL kernels."""


class Runner:
    def __init__(self, descriptor):
        self.kernel_id = descriptor.kernel_id

    def __call__(
        self,
        query,
        kv,
        sparse_indices,
        block_table,
        kv_lengths,
        cu_seqlens_q,
        topk_lengths,
        sinks,
        attention_out,
        softmax_lse,
        *,
        softmax_scale,
        sparse_mode,
        return_softmax_lse,
    ):
        import torch

        if query.device.type != "npu" or "950" not in torch.npu.get_device_name(query.device):
            raise ValueError("quant_sparse_flash_attention requires Ascend950")
        try:
            from .._paged_kv import base_kv
            from .kernels import CHUNK_ROWS, attend
            from .qsfa_empty_lse import mask_empty_spans
            from .qsfa_page_group import resolve
            from .qsfa_uniform_partition import model_offsets, query_partition
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run quant_sparse_flash_attention") from error

        batch = block_table.shape[0]
        with torch.npu.device(query.device):
            offsets, span = query_partition(cu_seqlens_q, kv_lengths, query.shape[0])
            pool = base_kv(kv).view(torch.uint8)
            for start in range(0, len(query), CHUNK_ROWS):
                part = slice(start, start + CHUNK_ROWS)
                desc = resolve(
                    sparse_indices[part],
                    block_table,
                    offsets,
                    kv_lengths,
                    span,
                    pool.shape[0],
                    sparse_mode == 3,
                    start,
                    topk_lengths,
                )
                stats = softmax_lse[0, part] if return_softmax_lse else None
                attend(query[part], pool, desc, attention_out[part], stats, softmax_scale, sinks=sinks)
            if return_softmax_lse and sinks is not None:
                if span:
                    offsets = model_offsets(batch, span, query.device)
                mask_empty_spans(softmax_lse, offsets, None, kv_lengths, block_table, sparse_mode)
