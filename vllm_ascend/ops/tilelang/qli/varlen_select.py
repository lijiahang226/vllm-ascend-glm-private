# SPDX-License-Identifier: Apache-2.0

"""Exact global selection with a speculative threshold and guarded fallback."""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language.builtin import access_ptr
from tvm import tirx

from .fast_launch import PreparedKernel
from .varlen_kernel import _MERGE_CODE

CODE = (
    _MERGE_CODE
    + r"""
__aicore__ inline void dynamic_pivot(__ubuf__ float* s, __ubuf__ int* ids,
    __ubuf__ float* a, __ubuf__ float* b, __ubuf__ float* p, int capacity) {
    row_ids(ids,0,1024); asc_sync();
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,32); asc_sync_pipe(PIPE_V);
    row_merge(b,a,32,8,15); row_merge(a,b,128,2,15);
    row_merge(b,a,512,1,3); asc_sync();
    int rank=2621440/capacity;
    if(rank>1023) rank=1023;
    p[0]=b[2*rank]; asc_sync();
}
__aicore__ inline void dynamic_filter(__ubuf__ float* s, __ubuf__ int* ids,
    __ubuf__ uint32_t* count, __ubuf__ float* p) {
    asc_sync(); row_filter(s,ids,count,p[0]); asc_sync();
}
__simd_vf__ inline void compact_candidates(__ubuf__ float* s,__ubuf__ int* ids,int count) {
    auto all=asc_create_mask_b32(PAT_ALL);
    int bound=((count+4095)/4096)*4096;
    for(int j=0;j<bound;j+=64) {
        vector_int32_t ix,position;
        asc_loadalign(ix,ids+j); asc_arange(position,j);
        auto keep=simd_inst::vcmps_lt(position,count,all);
        auto safe=(vector_uint32_t)simd_inst::vsel(ix,simd_inst::vdup<int>(0,all,MODE_ZEROING),keep);
        auto value=simd_inst::vgather2(s,safe,all);
        value=simd_inst::vsel(value,simd_inst::vdup<float>(-__builtin_inff(),all,MODE_ZEROING),keep);
        asc_storealign(s+j,value,all);
    }
}
__simd_vf__ inline void fill_candidates(__ubuf__ float* s) {
    auto all=asc_create_mask_b32(PAT_ALL);
    auto empty=simd_inst::vdup<float>(-__builtin_inff(),all,MODE_ZEROING);
    for(int j=0;j<4096;j+=64) asc_storealign(s+j,empty,all);
}
__aicore__ inline void dynamic_candidates(__ubuf__ float* s,__ubuf__ int* ids,
    __ubuf__ float* selected,__ubuf__ float* a,__ubuf__ float* b,
    __ubuf__ float* state,__ubuf__ uint32_t* count,float pivot) {
    asc_sync(); row_filter(s,ids,count,pivot); asc_sync();
    int n=count[0]/4;
    if(n<=4096) {
        // row_gather pads only its rounded active range. Full sorting below
        // also reads the remaining lanes when overflow leaves fewer than K.
        if(n<2048) {fill_candidates(selected);asc_sync();}
        row_gather(s,ids,selected,n); asc_sync();
        if(n>=2048) sort_candidates(a,b,selected,ids,state,n);
        else {sort4096(a,b,selected,ids); row_save(state,a); asc_sync();}
    } else {
        compact_candidates(s,ids,n); asc_sync();
        for(int chunk=0;chunk<(n+4095)/4096;++chunk) {
            sort4096(a,b,s+chunk*4096,ids+chunk*4096);
            if(!chunk) {row_save(state,a);asc_sync();}
            else qli_merge_pair(state,a,b);
        }
    }
}
__aicore__ inline void dynamic_flags(__ubuf__ uint32_t* counts,
    __ubuf__ uint32_t* flags,int parts,int slots) {
    asc_sync(); unsigned total=0,overflow=0;
    for(int part=0;part<parts;++part) {
        unsigned n=counts[part]/4; total+=n; overflow|=n>slots;
    }
    flags[0]=total; flags[1]=overflow; asc_sync();
}
"""
)


@lru_cache(None)
def compile_pivot(slots):
    rows, capacity, tokens = [T.dynamic(n) for n in ("rows", "capacity", "tokens")]

    @T.prim_func
    def qli_dynamic_pivot(S: T.Tensor((rows, capacity), "float32"), P: T.Tensor((rows, 32), "float32")):
        parts = capacity // 16384
        with T.Kernel(64, prelude=CODE) as worker:
            s = T.alloc_shared((1024,), "float32")
            ids = T.alloc_shared((1024,), "int32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            p = T.alloc_shared((8,), "float32")
            for task in T.serial(worker, rows * 4, 64):
                row, sample = task // 4, task % 4
                T.copy(S[row, sample * 4096 : sample * 4096 + 1024], s)
                T.evaluate(
                    tirx.call_extern(
                        "void",
                        "dynamic_pivot",
                        access_ptr(s, "r"),
                        access_ptr(ids, "rw"),
                        access_ptr(a, "rw"),
                        access_ptr(b, "rw"),
                        access_ptr(p, "w"),
                        parts * 16384,
                    )
                )
                T.copy(p, P[row, sample * 8 : (sample + 1) * 8])

    @T.prim_func
    def qli_dynamic_filter(
        S: T.Tensor((rows, capacity), "float32"),
        P: T.Tensor((rows, 32), "float32"),
        V: T.Tensor((rows, 16384), "float32"),
        Indices: T.Tensor((rows, 16384), "int32"),
        C: T.Tensor((rows, 256), "uint32"),
    ):
        parts = capacity // 16384
        with T.Kernel(64, prelude=CODE) as worker:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            p = T.alloc_shared((32,), "float32")
            count = T.alloc_shared((8,), "uint32")
            val = T.alloc_shared((slots,), "float32")
            indices = T.alloc_shared((slots,), "int32")
            for task in T.serial(worker, rows * parts, 64):
                row, part = task // parts, task % parts
                T.copy(S[row, part * 16384 : (part + 1) * 16384], s)
                T.copy(P[row, :], p)
                p[0] = T.min(T.min(p[0], p[8]), T.min(p[16], p[24]))
                if part == 0:
                    P[row, 31] = p[0]
                T.evaluate(
                    tirx.call_extern(
                        "void",
                        "dynamic_filter",
                        access_ptr(s, "r"),
                        access_ptr(ids, "rw"),
                        access_ptr(count, "rw"),
                        access_ptr(p, "r"),
                    )
                )
                n = T.cast(count[0] // 4, "int32")
                kept = T.if_then_else(n <= slots, n, 0)
                with T.SimdVF():
                    for u in T.serial(slots // 64):
                        active = T.simd.vcmps(T.simd.vci(u * 64, "int32"), kept, op="lt")
                        ix = T.simd.vsel(T.simd.vld(ids[u * 64]), T.simd.vdup(0, "int32"), active)
                        value = T.simd.vgather2(s[0], tirx.reinterpret("uint32x64", ix))
                        T.simd.vsts(
                            val[u * 64], T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), active)
                        )
                        T.simd.vsts(indices[u * 64], T.simd.vadds(ix, part * 16384))
                T.copy(val, V[row, part * slots : (part + 1) * slots])
                T.copy(indices, Indices[row, part * slots : (part + 1) * slots])
                C[row, part] = count[0]

    @T.prim_func
    def qli_dynamic_finish(
        S: T.Tensor((rows, capacity), "float32"),
        P: T.Tensor((rows, 32), "float32"),
        V: T.Tensor((rows, 16384), "float32"),
        Indices: T.Tensor((rows, 16384), "int32"),
        C: T.Tensor((rows, 256), "uint32"),
        Tmp: T.Tensor((rows, 4096), "float32"),
        Out: T.Tensor((tokens, 1, 2048), "int32"),
        offset: T.int32,
    ):
        parts = capacity // 16384
        with T.Kernel(64, prelude=CODE) as worker:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            count = T.alloc_shared((8,), "uint32")
            counts = T.alloc_shared((256,), "uint32")
            flags = T.alloc_shared((8,), "uint32")
            bits = T.view(state, (7168,), "int32")
            mapping = T.view(s, (16384,), "int32")
            output = T.view(selected, (4096,), "int32")
            for row in T.serial(worker, rows, 64):
                T.copy(C[row, :], counts)
                T.evaluate(
                    tirx.call_extern(
                        "void", "dynamic_flags", access_ptr(counts, "r"), access_ptr(flags, "w"), parts, slots
                    )
                )
                total = flags[0]
                overflow = flags[1]
                if total >= 2048:
                    T.copy(V[row, :], s)
                    T.evaluate(
                        tirx.call_extern(
                            "void",
                            "dynamic_candidates",
                            access_ptr(s, "rw"),
                            access_ptr(ids, "rw"),
                            access_ptr(selected, "rw"),
                            access_ptr(a, "rw"),
                            access_ptr(b, "rw"),
                            access_ptr(state, "rw"),
                            access_ptr(count, "rw"),
                            P[row, 31],
                        )
                    )
                    T.copy(Indices[row, :], mapping)
                    with T.SimdVF():
                        for u in T.serial(32):
                            value, position = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                            # Sorting pads with -inf and unspecified index bits. Mask by
                            # score before gathering; signed garbage indices could
                            # otherwise pass a one-sided upper-bound check.
                            safe = T.simd.vsel(
                                position,
                                T.simd.vdup(0, "int32"),
                                T.simd.vcmps(tirx.reinterpret("float32x64", value), -T.infinity("float32"), op="gt"),
                            )
                            mapped = T.simd.vgather2(mapping[0], tirx.reinterpret("uint32x64", safe))
                            lo, hi = T.simd.vintlv(value, mapped)
                            T.simd.vsts(bits[u * 128], lo)
                            T.simd.vsts(bits[u * 128 + 64], hi)
                else:
                    with T.SimdVF():
                        for item in T.serial(64):
                            T.simd.vsts(state[item * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
                if total < 2048 or overflow != 0:
                    for part in T.serial(parts):
                        if total < 2048 or counts[part] // 4 > slots:
                            T.copy(state[:4096], Tmp[row, :])
                            T.copy(S[row, part * 16384 : (part + 1) * 16384], s)
                            T.evaluate(
                                tirx.call_extern(
                                    "void",
                                    "row_top",
                                    access_ptr(s, "rw"),
                                    access_ptr(ids, "rw"),
                                    access_ptr(selected, "rw"),
                                    access_ptr(a, "rw"),
                                    access_ptr(b, "rw"),
                                    access_ptr(state, "rw"),
                                    access_ptr(count, "rw"),
                                    4,
                                )
                            )
                            with T.SimdVF():
                                for u in T.serial(32):
                                    value, ix = T.simd.vdintlv(
                                        T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64])
                                    )
                                    lo, hi = T.simd.vintlv(value, T.simd.vadds(ix, part * 16384))
                                    T.simd.vsts(bits[u * 128], lo)
                                    T.simd.vsts(bits[u * 128 + 64], hi)
                            T.copy(Tmp[row, :], selected)
                            T.evaluate(
                                tirx.call_extern(
                                    "void",
                                    "qli_merge_pair",
                                    access_ptr(state, "rw"),
                                    access_ptr(selected, "r"),
                                    access_ptr(b, "rw"),
                                )
                            )
                with T.SimdVF():
                    for u in T.serial(32):
                        value, ix = T.simd.vdintlv(T.simd.vld(bits[u * 128]), T.simd.vld(bits[u * 128 + 64]))
                        valid = T.simd.vcmps(tirx.reinterpret("float32x64", value), -T.infinity("float32"), op="gt")
                        T.simd.vsts(output[u * 64], T.simd.vsel(ix, T.simd.vdup(-1, "int32"), valid))
                T.copy(output[:2048], Out[row + offset, 0, :])

    return tuple(
        PreparedKernel(tilelang.compile(f, target="ascend", execution_backend="cython"))
        for f in (qli_dynamic_pivot, qli_dynamic_filter, qli_dynamic_finish)
    )


class PivotSelection:
    """Exact speculative selection; all buffers are views of the caller workspace.

    Underfilled samples fall back to all partitions. Overflowed partitions are
    sorted exactly and merged; no candidate truncation can discard a Top-K key.
    """

    def __init__(self, scores, workspace):
        rows, capacity = scores.shape
        parts = capacity // 16384
        # Six bounded variants, independent of exact request/history lengths.
        target = max(64, (8192 + parts - 1) // parts)
        slots = min(2048, 1 << (target - 1).bit_length())
        assert 4 <= parts <= 256 and parts * slots <= 16384
        self.scores = scores
        flat = workspace.reshape(-1)
        allocated_rows = workspace.shape[0]
        sizes = tuple(allocated_rows * width for width in (32, 4096, 16384, 16384, 256))
        views = []
        offset = 0
        for size in sizes:
            views.append(flat[offset : offset + size].view(allocated_rows, -1)[:rows])
            offset += size
        self.p, self.tmp, self.v, indices, counts = views
        self.i = indices.view(torch.int32)
        self.c = counts.view(torch.uint32)
        # Only the unassigned fixed-width tail needs initialization. Active slots
        # are overwritten each call, including those of overflowed partitions.
        self.v[:, parts * slots :].fill_(-float("inf"))
        self.sample, self.filter, self.finish = compile_pivot(slots)

    def __call__(self, output, offset):
        self.sample(self.scores, self.p)
        self.filter(self.scores, self.p, self.v, self.i, self.c)
        self.finish(self.scores, self.p, self.v, self.i, self.c, self.tmp, output, offset)
