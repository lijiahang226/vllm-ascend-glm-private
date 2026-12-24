"""Dispatch the GLM window and sparse banks on the current NPU stream."""


class Runner:
    def __init__(self, descriptor):
        self.kernel_id = descriptor.kernel_id

    def __call__(
        self,
        query,
        ori_kv,
        cmp_kv,
        ori_block_table,
        cmp_block_table,
        cmp_sparse_indices,
        ori_lengths,
        cmp_lengths,
        cu_seqlens_q,
        attention_out,
        softmax_lse,
        *,
        return_softmax_lse,
        softmax_scale,
    ):
        import torch
        import torch_npu

        if query.device.type != "npu" or "950" not in torch.npu.get_device_name(query.device):
            raise ValueError("mixed_quant_sparse_flash_mla requires Ascend950")
        try:
            from .._paged_kv import base_kv
            from ..qsfa.kernels import CHUNK_ROWS, attend
            from ..qsfa.qsfa_uniform_partition import query_partition
            from .kernels import resolve
        except ModuleNotFoundError as error:
            if error.name != "catlass":
                raise
            raise RuntimeError("Install the catlass-dsl extra to run mixed_quant_sparse_flash_mla") from error

        with torch.npu.device(query.device):
            for output in (attention_out, softmax_lse):
                if output.requires_grad or not output.is_contiguous() or torch_npu.get_npu_format(output) not in (0, 2):
                    raise ValueError("QSMLA requires contiguous base-format inference outputs")
            inputs = (
                query,
                ori_block_table,
                cmp_block_table,
                cmp_sparse_indices,
                ori_lengths,
                cmp_lengths,
            )
            q, ot, ct, idx, ol, cl = (
                t if torch_npu.get_npu_format(t) in (0, 2) else torch_npu.npu_format_cast(t, 2) for t in inputs
            )
            cu, span = query_partition(cu_seqlens_q, ol, len(q), max_span=8192)
            ori = base_kv(ori_kv).view(torch.uint8)
            cmp = base_kv(cmp_kv).view(torch.uint8)
            for start in range(0, len(q), CHUNK_ROWS):
                part = slice(start, start + CHUNK_ROWS)
                desc = resolve(ot, ct, idx[part], ol, cl, cu, start, span, len(ori), len(cmp))
                stats = softmax_lse[0, part] if return_softmax_lse else None
                attend(q[part], ori, desc, attention_out[part], stats, softmax_scale, history=cmp)
