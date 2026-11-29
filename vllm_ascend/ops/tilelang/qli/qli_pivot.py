# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language.builtin import access_ptr
from tvm import tirx

from .row_prelude import ROW_CODE

# The estimate affects which fast path is taken. Exactness comes from verifying
# both the admitted count and the absence of truncated chunks before selection.
LENGTH = 921600
CHUNK = 12288
CHUNKS = LENGTH // CHUNK
SLOTS = 192
CAPACITY = CHUNKS * SLOTS
CODE = ROW_CODE.replace("for(int j=0;j<16384;j+=64)", "for(int j=0;j<12288;j+=64)")
CODE += r"""
__aicore__ inline void sample_threshold(__ubuf__ float* s,__ubuf__ int* ids,
                          __ubuf__ float* a,__ubuf__ float* b,__ubuf__ float* out) {
    row_ids(ids,0,4096); asc_sync();
    sort4096(a,b,s,ids);
    out[0]=a[40];
    asc_sync();
}
__aicore__ inline void shortlist(__ubuf__ float* s,__ubuf__ int* ids,__ubuf__ uint32_t* count,
                             __ubuf__ float* threshold){
    asc_sync();
    row_filter(s,ids,count,threshold[0]); asc_sync();
}
__aicore__ inline void flags(__ubuf__ uint32_t* counts,__ubuf__ uint32_t* bad){
    asc_sync();
    unsigned total=0,high=0;
    for(int i=0;i<75;i++) {unsigned n=counts[i]/4; total+=n;high=high>n?high:n;}
    bad[0]=total<2048 ? 1 : (high>192 ? 2 : 0); asc_sync();
}
__aicore__ inline void fallback_step(__ubuf__ float* s,__ubuf__ int* ids,__ubuf__ float* a,
                               __ubuf__ float* b,__ubuf__ float* state,int chunk,int seeded) {
    row_ids(ids,chunk*4096,4096); asc_sync(); sort4096(a,b,s,ids);
    if(!chunk && !seeded) row_save(state,a);
    else {
        __ubuf__ float* lists[4]={state,a,state,a};
        asc_mrgsort4(b,lists,1,2048,2048,2048,2048,false,3);
        asc_sync(); row_save(state,b);
    }
    asc_sync();
}
"""
# Keep the original 16K filter for the final 14,400-slot candidate row.
CODE = CODE.replace("inline void row_filter(", "inline void chunk_filter(", 1).replace(
    "row_filter(s,ids,count,threshold[0])", "chunk_filter(s,ids,count,threshold[0])"
)
start = ROW_CODE.index("__simd_vf__ inline void row_filter(")
stop = ROW_CODE.index("__simd_vf__ inline void row_gather", start)
pos = CODE.index("__simd_vf__ inline void row_gather")
CODE = CODE[:pos] + ROW_CODE[start:stop] + CODE[pos:]


@lru_cache(None)
def compile_select():
    rows = T.dynamic("rows")

    @T.prim_func
    def qli_sort_pivot(S: T.Tensor((rows, LENGTH), "float32"), P: T.Tensor((rows, 40), "float32")):
        with T.Kernel(rows * 4, prelude=CODE) as task:
            r = task // 4
            sample = task % 4
            s = T.alloc_shared((4096,), "float32")
            ids = T.alloc_shared((4096,), "int32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            p = T.alloc_shared((8,), "float32")
            start = sample * 56 * 4096
            T.copy(S[r, start : start + 4096], s)
            T.evaluate(
                tirx.call_extern(
                    "void",
                    "sample_threshold",
                    access_ptr(s, "r"),
                    access_ptr(ids, "rw"),
                    access_ptr(a, "rw"),
                    access_ptr(b, "rw"),
                    access_ptr(p, "w"),
                )
            )
            T.copy(p, P[r, sample * 8 : (sample + 1) * 8])

    @T.prim_func
    def qli_sort_candidates(
        S: T.Tensor((rows, LENGTH), "float32"),
        P: T.Tensor((rows, 40), "float32"),
        V: T.Tensor((rows, CAPACITY), "float32"),
        Indices: T.Tensor((rows, CAPACITY), "int32"),
        C: T.Tensor((rows, CHUNKS), "uint32"),
    ):
        with T.Kernel(rows * (CHUNKS // 3), prelude=CODE) as task:
            r = task // (CHUNKS // 3)
            first = (task % (CHUNKS // 3)) * 3
            s = T.alloc_shared((CHUNK,), "float32")
            ids = T.alloc_shared((CHUNK,), "int32")
            p = T.alloc_shared((32,), "float32")
            count = T.alloc_shared((8,), "uint32")
            val = T.alloc_shared((SLOTS,), "float32")
            indices = T.alloc_shared((SLOTS,), "int32")
            T.copy(P[r, :32], p)
            min0 = T.min(T.min(p[0], p[8]), T.min(p[16], p[24]))
            max0 = T.max(T.max(p[0], p[8]), T.max(p[16], p[24]))
            threshold = (p[0] + p[8] + p[16] + p[24] - min0 - max0) * 0.5
            p[0] = threshold
            if first == 0:
                P[r, 32] = threshold
            for j in T.serial(3):
                k = first + j
                T.copy(S[r, k * CHUNK : (k + 1) * CHUNK], s)
                T.evaluate(
                    tirx.call_extern(
                        "void",
                        "shortlist",
                        access_ptr(s, "r"),
                        access_ptr(ids, "rw"),
                        access_ptr(count, "rw"),
                        access_ptr(p, "r"),
                    )
                )
                n = T.cast(count[0] // 4, "int32")
                kept = T.if_then_else(n <= SLOTS, n, 0)
                with T.SimdVF():
                    for u in T.unroll(SLOTS // 64, explicit=True):
                        active = T.simd.vcmps(T.simd.vci(u * 64, "int32"), kept, op="lt")
                        ix = T.simd.vsel(T.simd.vld(ids[u * 64]), T.simd.vdup(0, "int32"), active)
                        scores = T.simd.vgather2(s[0], tirx.reinterpret("uint32x64", ix))
                        T.simd.vsts(
                            val[u * 64], T.simd.vsel(scores, T.simd.vdup(-T.infinity("float32"), "float32"), active)
                        )
                        T.simd.vsts(indices[u * 64], T.simd.vadds(ix, k * CHUNK))
                T.copy(val, V[r, k * SLOTS : (k + 1) * SLOTS])
                T.copy(indices, Indices[r, k * SLOTS : (k + 1) * SLOTS])
                C[r, k] = count[0]

    @T.prim_func
    def qli_sort_final(
        S: T.Tensor((rows, LENGTH), "float32"),
        V: T.Tensor((rows, CAPACITY), "float32"),
        Indices: T.Tensor((rows, CAPACITY), "int32"),
        C: T.Tensor((rows, CHUNKS), "uint32"),
        Output: T.Tensor((rows, 2048), "int32"),
        F: T.Tensor((rows,), "uint32"),
    ):
        with T.Kernel(rows, prelude=CODE) as r:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            ints = T.view(state, (7168,), "int32")
            counts = T.alloc_shared((80,), "uint32")
            flag = T.alloc_shared((8,), "uint32")
            tmp = T.alloc_shared((8,), "uint32")
            T.copy(C[r, :], counts[:CHUNKS])
            T.evaluate(tirx.call_extern("void", "flags", access_ptr(counts, "r"), access_ptr(flag, "w")))
            bad = flag[0]
            F[r] = T.cast(bad != 0, "uint32")
            if bad == 1:
                for j in T.serial(LENGTH // 4096):
                    T.copy(S[r, j * 4096 : (j + 1) * 4096], s[:4096])
                    T.evaluate(
                        tirx.call_extern(
                            "void",
                            "fallback_step",
                            access_ptr(s, "r"),
                            access_ptr(ids, "rw"),
                            access_ptr(a, "rw"),
                            access_ptr(b, "rw"),
                            access_ptr(state, "rw"),
                            j,
                            0,
                        )
                    )
            else:
                T.copy(V[r, :], s[:CAPACITY])
                with T.SimdVF():
                    for v in T.serial((16384 - CAPACITY) // 64):
                        T.simd.vsts(s[CAPACITY + v * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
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
                        access_ptr(tmp, "rw"),
                        4,
                    )
                )
            if bad == 2:
                mapped = T.view(s, (16384,), "int32")
                T.copy(Indices[r, :], mapped[:CAPACITY])
                with T.SimdVF():
                    for i in T.serial(32):
                        bits, positions = T.simd.vdintlv(T.simd.vld(ints[128 * i]), T.simd.vld(ints[128 * i + 64]))
                        safe = T.simd.vsel(
                            positions, T.simd.vdup(0, "int32"), T.simd.vcmps(positions, CAPACITY, op="lt")
                        )
                        original = T.simd.vgather2(mapped[0], tirx.reinterpret("uint32x64", safe))
                        lo, hi = T.simd.vintlv(bits, original)
                        T.simd.vsts(ints[128 * i], lo)
                        T.simd.vsts(ints[128 * i + 64], hi)
                # Truncated chunks were excluded from the initial state.
                # Merge each such chunk exactly once with its logical IDs.
                for k in T.serial(CHUNKS):
                    if counts[k] > SLOTS * 4:
                        for part in T.serial(CHUNK // 4096):
                            j = k * (CHUNK // 4096) + part
                            T.copy(S[r, j * 4096 : (j + 1) * 4096], s[:4096])
                            T.evaluate(
                                tirx.call_extern(
                                    "void",
                                    "fallback_step",
                                    access_ptr(s, "r"),
                                    access_ptr(ids, "rw"),
                                    access_ptr(a, "rw"),
                                    access_ptr(b, "rw"),
                                    access_ptr(state, "rw"),
                                    j,
                                    1,
                                )
                            )
            with T.SimdVF():
                for i in T.serial(32):
                    _, idx = T.simd.vdintlv(T.simd.vld(ints[128 * i]), T.simd.vld(ints[128 * i + 64]))
                    T.simd.vsts(ids[i * 64], idx)
            if bad == 0:
                mapped = T.view(s, (16384,), "int32")
                T.copy(Indices[r, :], mapped[:CAPACITY])
                with T.SimdVF():
                    for i in T.serial(32):
                        ix = T.simd.vld(ids[i * 64])
                        T.simd.vsts(ids[i * 64], T.simd.vgather2(mapped[0], tirx.reinterpret("uint32x64", ix)))
            T.copy(ids[:2048], Output[r, :])

    return [
        tilelang.compile(fn, target="ascend", execution_backend="cython")
        for fn in (qli_sort_pivot, qli_sort_candidates, qli_sort_final)
    ]


class PivotSelect:
    def __init__(self, rows):
        dev = "npu"
        self.pivot = torch.empty((rows, 40), dtype=torch.float32, device=dev)
        self.val = torch.empty((rows, CAPACITY), dtype=torch.float32, device=dev)
        self.ids = torch.empty_like(self.val, dtype=torch.int32)
        self.counts = torch.empty((rows, CHUNKS), dtype=torch.uint32, device=dev)
        self.flags = torch.empty((rows,), dtype=torch.uint32, device=dev)
        self.out = torch.empty((rows, 2048), dtype=torch.int32, device=dev)
        self.sample, self.filter, self.finish = compile_select()

    def __call__(self, scores, out=None):
        n = scores.shape[0]
        p, v, i, c, f = [x[:n] for x in (self.pivot, self.val, self.ids, self.counts, self.flags)]
        o = self.out[:n] if out is None else out
        self.sample(scores, p)
        self.filter(scores, p, v, i, c)
        self.finish(scores, v, i, c, o, f)
        return o.view(-1, 1, 2048)
