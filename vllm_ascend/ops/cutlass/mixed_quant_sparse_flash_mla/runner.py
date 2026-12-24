"""Schedule the same CSA kernels for eager execution and warmed-up ACL Graph capture."""

from dataclasses import dataclass
from threading import Lock

from .._capture import launch_owners
from .._launcher import PreparedLaunch
from ..compiler import compile_with_cache_lock


@dataclass(frozen=True)
class _Schedule:
    batch: int
    span: int
    ow: int
    cw: int
    slots: int
    prefix: int
    pack: bool
    fixed: bool
    compact: bool
    mapped: bool
    kept: int
    prepare_pages: bool
    causal_bands: bool
    address_bands: bool
    narrow_window: bool
    adaptive: bool
    scales: bool
    dense: bool

    @classmethod
    def plan(cls, q, ori, cmp, ot, ct):
        # Only host-visible metadata selects a specialization. Effective lengths
        # and page tables are consumed by the resolver on every replay.
        compact_layout = ori.is_contiguous() and cmp.is_contiguous()
        batch, ow = ot.shape
        cw = ct.shape[1]
        total = q.shape[0]
        span = total // batch
        slots = min(2048, cw * 128)
        full_pool = cmp.shape[0] >= batch * cw
        large_pool = cw == 8192 and batch >= 13 and full_pool
        band_decode = span == 6 and full_pool and ((cw == 8192 and batch >= 11) or (cw == 4096 and batch >= 17))
        address_bands = band_decode or (large_pool and span == 1024)
        compact = compact_layout and large_pool and span in (4096, 8192)
        prefix = max(0, span - 128 * max(ow, cw))
        active = span - prefix
        pack = (
            not compact
            and prefix > 0
            and ((slots == active == 1024 and batch >= 2) or (batch >= 4 and batch * active >= 8192))
        )
        fixed = slots == 2048 or (slots == 1024 and (span >= 1024 or span == 6))
        causal_bands = not pack and ow == cw and cw in (8, 16) and span >= cw * 128 and (batch == 1 or not prefix)
        adaptive = span == 1024 and cw > 2 * span and ow >= 16 and full_pool
        narrow_window = adaptive or (address_bands and span == 6 and ow >= 16)

        # Keep the window plus two boundary pages. Full-pool preparation is
        # useful only when queries can amortize it and scratch stays below 512 MiB.
        tokens = (ori.shape[0] + cmp.shape[0]) * 128
        kept = min(ow, (span + 127) // 128 + 2)
        narrow_ori = not prefix and cw >= 64 and ow >= 4 * kept
        # Pitched caches go directly to the GM gather, never through a dense
        # pool copy, page remap or the packed-word scale prefetcher.
        prepare_pages = (
            compact_layout
            and not narrow_ori
            and fixed
            and not compact
            and span >= 1024
            and tokens <= total * 256
            and tokens * 672 <= 512 << 20
        )
        mapped = (
            compact_layout and not adaptive and not prepare_pages and fixed and not prefix and span >= 1024 and cw >= 64
        )
        dense = span == 6 and 6 <= batch <= 16 and cw in (8, 16)
        scales = (
            compact_layout
            and not dense
            and ((span == 6 and slots == 2048 and batch >= 6) or adaptive)
            and cmp.shape[0] <= 200000
        )
        return cls(
            batch,
            span,
            ow,
            cw,
            slots,
            prefix,
            pack,
            fixed,
            compact,
            mapped,
            kept,
            prepare_pages,
            causal_bands,
            address_bands,
            narrow_window,
            adaptive,
            scales,
            dense,
        )

    def resolver_options(self):
        return (
            self.mapped or self.compact,
            self.address_bands or self.narrow_window,
            self.narrow_window,
            self.mapped,
            self.adaptive,
            self.scales,
            self.dense,
        )

    def main_options(self, lse):
        if not self.fixed:
            return (True, lse)
        prepared = 2 if self.scales else int(self.mapped or self.prepare_pages)
        interleaved = self.span == 6 and not self.dense
        bypass = not interleaved and (self.scales or self.compact or self.narrow_window) and prepared != 1
        return (lse, False, bypass, prepared, self.dense, interleaved)


class Runner:
    def __init__(self, _descriptor):
        self._compiled = {}
        self._lock = Lock()

    def _launch(self, kernel, tensors, values, options, blocks, *, page_strides=()):
        import torch_npu
        from catlass import tla

        from .._paged_kv import bind_tensor
        from .kernels import base

        bindings = tuple(bind_tensor(t) for t in tensors)
        layouts = tuple((t.dtype, len(b.shape)) for t, b in zip(tensors, bindings))
        key = (tensors[0].device.index, id(kernel), layouts, options)
        scalars = (tla.Float32(x) if isinstance(x, float) else tla.Int32(x) for x in values)
        args = (*bindings, *scalars, *(tla.Int64(pitch) for pitch in page_strides))
        launch = self._compiled.get(key)
        if launch is None:
            if torch_npu.npu.is_current_stream_capturing():
                raise RuntimeError("Warm up mixed_quant_sparse_flash_mla with these shapes and options before capture")
            with self._lock:
                launch = self._compiled.get(key)
                if launch is None:
                    compiled = compile_with_cache_lock(kernel, *args, *options, options=base.NPU_ARCH)
                    launch = self._compiled[key] = PreparedLaunch(compiled)
        launch(args, launch_owners(tensors), block_num=blocks)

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
            from . import kernels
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
            self._execute(
                kernels,
                q,
                base_kv(ori_kv).view(torch.uint8),
                base_kv(cmp_kv).view(torch.uint8),
                ot,
                ct,
                idx.view(-1, 2048),
                ol,
                cl,
                attention_out,
                softmax_lse,
                return_softmax_lse,
                float(softmax_scale),
            )

    def _execute(self, k, q, ori, cmp, ot, ct, idx, ol, cl, out, logsum, lse, scale):
        import torch

        s = _Schedule.plan(q, ori, cmp, ot, ct)
        cores = k.base._cube_cores(q.device)
        active = s.span - s.prefix
        opages, cpages = ori.shape[0], cmp.shape[0]
        y = out
        stats = logsum.view(-1, 64) if lse else logsum.new_empty(1)

        def suffix(t):
            return t.view(s.batch, s.span, -1)[:, s.prefix :]

        if s.pack:
            q = suffix(q).reshape(-1, 64, 576).contiguous()
            idx = suffix(idx).reshape(-1, 2048).contiguous()
            y = out.new_empty((s.batch * active, 64, 512))
            out.zero_()
            if lse:
                stats = logsum.new_empty((s.batch * active, 64))
                logsum.zero_()
        elif s.prefix:
            out.view(s.batch, s.span, -1)[:, : s.prefix].zero_()
            if lse:
                stats.view(s.batch, s.span, 64)[:, : s.prefix].zero_()

        copy_indices = None
        if s.prepare_pages:
            opool = ori.new_empty((opages, 128, 1, 672))
            cpool = cmp.new_empty((cpages, 128, 1, 672))
            self._launch(k.stage_pools, (ori, cmp, opool, cpool), (opages, cpages), (), min(opages + cpages, 2 * cores))
        elif s.mapped:
            opool = ori.new_empty((s.kept, 128, 1, 672))
            cpool = cmp.new_empty((s.cw, 128, 1, 672))
        elif s.compact:
            opool = ori
            cpool = cmp.new_empty((s.cw, 128, 1, 648))
            copy_indices = ct.clamp(0, cpages - 1).long()
        else:
            opool, cpool = ori, cmp

        # A mapped pool is local to one sequence. Reuse its scratch across
        # chunks on this stream, after the previous attention launch consumes it.
        local = s.mapped or s.compact
        per_sequence = not s.pack and (s.prefix or local or s.causal_bands)
        rows = s.span if per_sequence else q.shape[0]
        begin = s.prefix if per_sequence else 0
        chunk = 512 if s.causal_bands else (32768 if s.pack and s.slots <= 1024 else 8192)
        max_rows = min(chunk, rows - begin)
        packed_span, query_base = (active, s.prefix) if s.pack else (s.span, 0)

        def width(slots):
            # The final plane carries one DMA-aligned short-row marker per query.
            return (128 + slots) * (3 if s.scales else 1) + (8 if s.dense else 0) + 8

        desc = ot.new_empty(max_rows * width(s.slots))
        if s.fixed:
            workspace = logsum.new_empty((min(max_rows, cores), 16))
        for seq in range(s.batch if per_sequence else 1):
            region = slice(seq, seq + 1) if local else slice(None)
            if s.mapped:
                self._launch(
                    k.stage_sequence,
                    (ori, cmp, opool, cpool, ot[region], ct[region], ol[region]),
                    (s.ow, s.cw, s.kept, opages, cpages),
                    (),
                    min(s.kept + s.cw, 2 * cores),
                )
            elif copy_indices is not None:
                torch.index_select(cmp, 0, copy_indices[seq], out=cpool)
            for j in range(begin, rows, chunk):
                start = seq * rows + j
                n = min(chunk, rows - j)
                part = slice(start, start + n)
                slots = s.slots
                if s.causal_bands:
                    visible = s.cw * 128 + j + n - s.span
                    slots = max(128, min(s.slots, (visible + 127) // 128 * 128))
                d = desc[: n * width(slots)]
                first = j if local else start
                self._launch(
                    k.resolve_model,
                    (ot[region], ct[region], idx[part], d, ol[region], cl[region], cpool),
                    (
                        n,
                        1 if local else s.batch,
                        first,
                        s.span,
                        packed_span,
                        query_base,
                        s.ow,
                        s.cw,
                        opages,
                        cpages,
                        slots,
                    ),
                    s.resolver_options(),
                    min(n, 2 * cores),
                )
                tensors = (q[part], opool, cpool, d, y[part], stats[part] if lse else stats)
                values = (scale, n, 1 + slots // 128)
                if s.fixed:
                    kernel = k.csa.csa_fixed_kernel
                    tensors += (workspace[: min(n, cores)],)
                else:
                    kernel = k.csa.csa_kernel
                    values += (first, packed_span, s.cw * 128 + query_base - s.span + 1)
                self._launch(
                    kernel,
                    tensors,
                    values,
                    s.main_options(lse),
                    min(n, cores),
                    page_strides=(opool.stride(0), cpool.stride(0)),
                )
                if lse:
                    ids = d[: n * (128 + slots)].view(n, 128 + slots)
                    stats[part].masked_fill_(ids.eq(-1).all(-1, True), 0.0)
        if s.pack:
            suffix(out).copy_(y.view(s.batch, active, -1))
            if lse:
                suffix(logsum).copy_(stats.view(s.batch, active, 64))
