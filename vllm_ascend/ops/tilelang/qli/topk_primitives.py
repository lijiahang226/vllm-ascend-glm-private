# SPDX-License-Identifier: Apache-2.0

"""Shared TileLang selection steps and narrow Ascend instruction bridges.

TileLang 0.1.15 does not expose bitsort/mrgsort4 or the streaming unaligned
squeeze-store state. Only those operations use a CCE prelude. Thresholds,
candidate gathering, sorting stages and exact fallback are TileLang macros.
"""

import tilelang.ascend.language as T
from tilelang.language.builtin import access_ptr
from tvm import tirx

TOP_K = 2048
SORT_SIZE = 4096
PARTITION_SIZE = 16384
SAMPLED_SELECTION_MIN = 8192
# Leave headroom above TopK to reduce underfilled samples and repeated scans.
SAMPLE_RANKS = (80, 95, 120)

TOPK_CODE = r"""
#include <tl_templates/ascend/simd_inst.h>
__aicore__ inline void qli_bitsort(__ubuf__ float* dst, __ubuf__ float* scores,
    __ubuf__ int* ids, int repeats) {
    asc_sync(); asc_bitsort(dst,scores,(__ubuf__ uint32_t*)ids,repeats); asc_sync();
}
__aicore__ inline void qli_merge4(__ubuf__ float* dst, __ubuf__ float* p0,
    __ubuf__ float* p1, __ubuf__ float* p2, __ubuf__ float* p3,
    int n0, int n1, int n2, int n3, int repeats, int mask) {
    __ubuf__ float* lists[4]={p0,p1,p2,p3};
    asc_sync(); asc_mrgsort4(dst,lists,repeats,n0,n1,n2,n3,false,mask); asc_sync();
}
__simd_vf__ inline void qli_filter_vf(__ubuf__ float* scores,
    __ubuf__ int* ids, __ubuf__ uint32_t* count, float pivot) {
    auto all=asc_create_mask_b32(PAT_ALL);
    vector_store_unalign cache;
    vector_int32_t compact;
    asc_squeeze_and_storeunalign_init();
    for(int j=0;j<16384;j+=64) {
        auto value=simd_inst::vlds_norm<float>(scores+j,0);
        auto keep=simd_inst::vcmps_ge(value,pivot,all);
        vector_int32_t ix; asc_arange(ix,j);
        asc_squeeze_and_storeunalign(ids,compact,cache,ix,keep);
    }
    asc_squeeze_and_storeunalign_finalize(ids,cache);
    asc_storealign_squeeze_status(count);
}
__aicore__ inline void qli_filter(__ubuf__ float* scores, __ubuf__ int* ids,
    __ubuf__ uint32_t* count, float pivot) {
    asc_sync(); qli_filter_vf(scores,ids,count,pivot); asc_sync();
}
"""


@T.macro
def bit_sort(dst, scores, ids, size):
    T.evaluate(
        tirx.call_extern(
            "void", "qli_bitsort", access_ptr(dst, "w"), access_ptr(scores, "r"), access_ptr(ids, "r"), size // 32
        )
    )


@T.macro
def merge_four(dst, p0, p1, p2, p3, n0, n1, n2, n3, repeats, mask):
    T.evaluate(
        tirx.call_extern(
            "void",
            "qli_merge4",
            access_ptr(dst, "w"),
            access_ptr(p0, "r"),
            access_ptr(p1, "r"),
            access_ptr(p2, "r"),
            access_ptr(p3, "r"),
            n0,
            n1,
            n2,
            n3,
            repeats,
            mask,
        )
    )


@T.macro
def merge_runs(dst, src, size, repeats, mask=15):
    merge_four(dst, src[0], src[2 * size], src[4 * size], src[6 * size], size, size, size, size, repeats, mask)


@T.macro
def filter_candidates(scores, ids, count, pivot):
    # The hardware count is in bytes; all selection decisions use count / 4.
    T.evaluate(
        tirx.call_extern(
            "void", "qli_filter", access_ptr(scores, "r"), access_ptr(ids, "w"), access_ptr(count, "w"), pivot
        )
    )


@T.macro
def initialize_ids(ids, base, size):
    with T.SimdVF():
        for block in T.serial(size // 64):
            T.simd.vsts(ids[block * 64], T.simd.vci(base + block * 64, "int32"))


@T.macro
def copy_pairs(dst, src):
    with T.SimdVF():
        for block in T.serial(TOP_K * 2 // 64):
            T.simd.vsts(dst[block * 64], T.simd.vld(src[block * 64]))


@T.macro
def gather_candidates(scores, ids, selected, count, size=SORT_SIZE):
    with T.SimdVF():
        for block in T.serial(T.ceildiv(size, 64)):
            active = T.simd.vcmps(T.simd.vci(block * 64, "int32"), count, op="lt")
            index = T.simd.vsel(T.simd.vld(ids[block * 64]), T.simd.vdup(0, "int32"), active)
            value = T.simd.vgather2(scores[0], tirx.reinterpret("uint32x64", index))
            T.simd.vsts(
                selected[block * 64], T.simd.vsel(value, T.simd.vdup(-T.infinity("float32"), "float32"), active)
            )


@T.macro
def sort_block(a, b, scores, ids):
    bit_sort(a, scores, ids, SORT_SIZE)
    merge_runs(b, a, 32, 32)
    merge_runs(a, b, 128, 8)
    merge_runs(b, a, 512, 2)
    merge_runs(a, b, TOP_K, 1, 3)


@T.macro
def merge_pair(state, incoming, scratch):
    merge_four(scratch, state, incoming, state, incoming, TOP_K, TOP_K, TOP_K, TOP_K, 1, 3)
    copy_pairs(state, scratch)


@T.macro
def merge_quad(state, incoming, scratch):
    merge_four(scratch, state, incoming[0, 0], incoming[1, 0], incoming[2, 0], TOP_K, TOP_K, TOP_K, TOP_K, 1, 15)
    copy_pairs(state, scratch)


@T.macro
def sort_candidates(a, b, scores, ids, state, count):
    # Sort only complete 128-element groups, padding the last group with -inf.
    repeats = T.ceildiv(count, 128)
    tiles = T.ceildiv(repeats, 4)
    if tiles > 7:
        sort_block(a, b, scores, ids)
        copy_pairs(state, a)
    else:
        bit_sort(a, scores, ids, repeats * 128)
        merge_runs(b, a, 32, repeats)
        merge_runs(a, b, 128, repeats // 4)
        if tiles == 4:
            merge_runs(state, a, 512, 1)
        else:
            tail = repeats % 4 * 128
            last = (tiles - 1) * 1024
            if tail == 128:
                with T.SimdVF():
                    for block in T.serial(4):
                        T.simd.vsts(a[last + block * 64], T.simd.vld(b[last + block * 64]))
            elif tail != 0:
                merge_four(
                    a[last],
                    b[last],
                    b[last + 256],
                    b[last + 512],
                    b[last + 768],
                    128,
                    128,
                    128,
                    128,
                    1,
                    (1 << (tail // 128)) - 1,
                )
            tail_size = T.if_then_else(tail == 0, 512, tail)
            lists = tiles - 3
            merge_four(
                b,
                a[3072],
                a[4096],
                a[5120],
                a[6144],
                512,
                T.if_then_else(lists == 2, tail_size, 512),
                T.if_then_else(lists == 3, tail_size, 512),
                tail_size,
                1,
                (1 << lists) - 1,
            )
            merge_four(state, a[0], a[1024], a[2048], b, 512, 512, 512, (lists - 1) * 512 + tail_size, 1, 15)


@T.macro
def select_partition(scores, ids, selected, a, b, state, count, valid=PARTITION_SIZE):
    # Scale sample ranks to the live prefix; fixed ranks underfill shorter
    # prefixes and unnecessarily trigger the full-sort fallback.
    # The common short-prefix case only needs the first 4096 scores.
    tail_max = T.view(count, (8,), "float32")
    with T.SimdVF():
        maximum = T.alloc_var("float32x64", init=T.simd.vdup(-T.infinity("float32"), "float32"))
        for block in T.serial(SORT_SIZE // 64, PARTITION_SIZE // 64):
            maximum = T.simd.vmax(maximum, T.simd.vld(scores[block * 64]))
        T.simd.vsts(tail_max[0], T.simd.vcmax(maximum), T.simd.vcmps(T.simd.vci(0, "int32"), 1, op="lt"))
    if tail_max[0] == -T.infinity("float32"):
        initialize_ids(ids, 0, SORT_SIZE)
        sort_block(a, b, scores, ids)
        copy_pairs(state, a)
    else:
        initialize_ids(ids, 0, 512)
        bit_sort(a, scores, ids, 512)
        merge_runs(b, a, 32, 4)
        merge_runs(a, b, 128, 1)
        filter_candidates(scores, ids, count, a[2 * (SAMPLE_RANKS[0] * PARTITION_SIZE // valid)])
        if count[0] // 4 < TOP_K:
            filter_candidates(scores, ids, count, a[2 * (SAMPLE_RANKS[1] * PARTITION_SIZE // valid)])
            if count[0] // 4 < TOP_K:
                filter_candidates(scores, ids, count, a[2 * (SAMPLE_RANKS[2] * PARTITION_SIZE // valid)])
        n = T.cast(count[0] // 4, "int32")
        if n >= TOP_K and n <= SORT_SIZE:
            gather_candidates(scores, ids, selected, n)
            sort_candidates(a, b, selected, ids, state, n)
        else:
            for chunk in T.serial(PARTITION_SIZE // SORT_SIZE):
                initialize_ids(ids, chunk * SORT_SIZE, SORT_SIZE)
                sort_block(a, b, scores[chunk * SORT_SIZE], ids)
                if chunk == 0:
                    copy_pairs(state, a)
                else:
                    merge_pair(state, a, b)


@T.macro
def select_direct(scores, ids, selected, a, b, state, count, valid):
    # A short tail needs only a small sorting network, padded to TopK for merging.
    if valid <= 128:
        initialize_ids(ids, 0, 128)
        bit_sort(a, scores, ids, 128)
        merge_runs(state, a, 32, 1)
        with T.SimdVF():
            for block in T.serial(4, TOP_K * 2 // 64):
                T.simd.vsts(state[block * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
    elif valid <= 512:
        initialize_ids(ids, 0, 512)
        bit_sort(a, scores, ids, 512)
        merge_runs(b, a, 32, 4)
        merge_runs(state, b, 128, 1)
        with T.SimdVF():
            for block in T.serial(16, TOP_K * 2 // 64):
                T.simd.vsts(state[block * 64], T.simd.vdup(-T.infinity("float32"), "float32"))
    elif valid <= TOP_K:
        initialize_ids(ids, 0, TOP_K)
        bit_sort(a, scores, ids, TOP_K)
        merge_runs(b, a, 32, 16)
        merge_runs(a, b, 128, 4)
        merge_runs(state, a, 512, 1)
    elif valid >= SAMPLED_SELECTION_MIN:
        select_partition(scores, ids, selected, a, b, state, count, valid)
    else:
        for chunk in T.serial(T.ceildiv(valid, SORT_SIZE)):
            initialize_ids(ids, chunk * SORT_SIZE, SORT_SIZE)
            sort_block(a, b, scores[chunk * SORT_SIZE], ids)
            if chunk == 0:
                copy_pairs(state, a)
            else:
                merge_pair(state, a, b)


@T.macro
def select_candidates(scores, ids, selected, a, b, state, count, pivot):
    filter_candidates(scores, ids, count, pivot)
    n = T.cast(count[0] // 4, "int32")
    if n <= SORT_SIZE:
        gather_candidates(scores, ids, selected, n)
        if n >= TOP_K:
            sort_candidates(a, b, selected, ids, state, n)
        else:
            sort_block(a, b, selected, ids)
            copy_pairs(state, a)
    else:
        # Filtered indices are ascending, so forward in-place compaction cannot
        # overwrite an unread source. Pad to a full block for the final sort.
        gather_candidates(scores, ids, scores, n, T.ceildiv(n, SORT_SIZE) * SORT_SIZE)
        for chunk in T.serial(T.ceildiv(n, SORT_SIZE)):
            sort_block(a, b, scores[chunk * SORT_SIZE], ids[chunk * SORT_SIZE])
            if chunk == 0:
                copy_pairs(state, a)
            else:
                merge_pair(state, a, b)
