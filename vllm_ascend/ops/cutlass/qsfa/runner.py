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
            from .kernels import _run_quant_mode2
            from .qsfa_empty_lse import mask_empty_spans
            from .qsfa_uniform_partition import query_partition
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run quant_sparse_flash_attention") from error

        batch, width = block_table.shape
        packed = sparse_mode == 3 and topk_lengths is None
        uniform = cu_seqlens_q is None
        wide = uniform and packed and sinks is None and not return_softmax_lse and batch >= 12 and width >= 1536
        with torch.npu.device(query.device):
            offsets, span = query_partition(cu_seqlens_q, batch, query.shape[0], query.device)
            y, lse = _run_quant_mode2(
                query,
                base_kv(kv),
                sparse_indices,
                block_table,
                offsets,
                span,
                kv_lengths,
                topk_lengths,
                sinks,
                softmax_scale,
                sparse_mode,
                return_softmax_lse,
                packed,
                context_policy=wide and kv.is_contiguous(),
            )
            attention_out.copy_(y)
            if return_softmax_lse:
                mask_empty_spans(lse, offsets, None, kv_lengths, block_table, sparse_mode)
                softmax_lse.copy_(lse)
