# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.language.builtin import access_ptr
from tvm import tirx

ROW_CODE = r"""
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void row_ids(__ubuf__ int32_t* ids,int base,int n) {
    auto all=asc_create_mask_b32(PAT_ALL);
    for(int j=0;j<n;j+=64) {
        vector_int32_t ix;
        asc_arange(ix,base+j);
        asc_storealign(ids+j,ix,all);
    }
}
// Estimate row cutoffs from independent 32-way sample sorts. Exact counting
// and the full sort fallback below cover poorly estimated distributions.
__simd_vf__ inline void estimate_pivots(__ubuf__ float* pairs,__ubuf__ float* out) {
    auto all=asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane;
    asc_arange(lane,0);
    auto mask=simd_inst::vcmps_lt(lane,16,all);
    for(int p=0;p<3;p++) {
        vector_int32_t index;
        asc_arange(index,0);
        auto off=simd_inst::vmuls(index,64,all,MODE_ZEROING);
        int rank=p==0?4:(p==1?6:9);
        auto ix=simd_inst::vadds(off,rank*2,all,MODE_ZEROING);
        auto val=simd_inst::vgather2(pairs,(vector_uint32_t)ix,mask);
        vector_float sum;
        asc_reduce_sum(sum,val,mask);
        asc_storealign(out+p*8,sum,simd_inst::vcmps_lt(lane,1,all));
    }
}
__simd_vf__ inline void row_filter(__ubuf__ float* s,__ubuf__ int32_t* ids,__ubuf__ uint32_t* count,float pivot) {
    auto all=asc_create_mask_b32(PAT_ALL);
    vector_store_unalign cache;
    vector_int32_t compact;
    asc_squeeze_and_storeunalign_init();
    for(int j=0;j<16384;j+=64) {
        auto x=simd_inst::vlds_norm<float>(s+j,0);
        auto keep=simd_inst::vcmps_ge(x,pivot,all);
        vector_int32_t ix;
        asc_arange(ix,j);
        asc_squeeze_and_storeunalign(ids,compact,cache,ix,keep);
    }
    asc_squeeze_and_storeunalign_finalize(ids,cache);
    asc_storealign_squeeze_status(count);
}
__simd_vf__ inline void row_gather(__ubuf__ float* s,__ubuf__ int32_t* ids,__ubuf__ float* selected,int count) {
    auto all=asc_create_mask_b32(PAT_ALL);
    int bound=count>3584?4096:((count+127)/128)*128;
    for(int j=0;j<bound;j+=64) {
        vector_int32_t ix,position;
        asc_loadalign(ix,ids+j);
        asc_arange(position,j);
        auto keep=simd_inst::vcmps_lt(position,count,all);
        vector_uint32_t safe=(vector_uint32_t)simd_inst::vsel(ix,simd_inst::vdup<int>(0,all,MODE_ZEROING),keep);
        auto val=simd_inst::vgather2(s,safe,all);
        val=simd_inst::vsel(val,simd_inst::vdup<float>(-__builtin_inff(),all,MODE_ZEROING),keep);
        asc_storealign(selected+j,val,all);
    }
}
__simd_vf__ inline void row_save(__ubuf__ float* dst,__ubuf__ float* src) {
    auto all=asc_create_mask_b32(PAT_ALL);
    for(int j=0;j<4096;j+=64) {
        auto x=simd_inst::vlds_norm<float>(src+j,0);
        asc_storealign(dst+j,x,all);
    }
}
__aicore__ inline void row_merge(__ubuf__ float* dst,__ubuf__ float* src,int len,int repeats,int mask) {
    __ubuf__ float* lists[4]={src,src+2*len,src+4*len,src+6*len};
    asc_mrgsort4(dst,lists,repeats,len,len,len,len,false,mask);
    asc_sync_pipe(PIPE_V);
}
__aicore__ inline void sort4096(__ubuf__ float* a,__ubuf__ float* b,__ubuf__ float* s,__ubuf__ int* ids) {
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,128);
    asc_sync_pipe(PIPE_V);
    row_merge(b,a,32,32,15);
    row_merge(a,b,128,8,15);
    row_merge(b,a,512,2,15);
    row_merge(a,b,2048,1,3);
}
__aicore__ inline void sort_candidates(__ubuf__ float* a,__ubuf__ float* b,__ubuf__ float* s,
                                        __ubuf__ int* ids,__ubuf__ float* state,int n) {
    int repeats=(n+127)/128;
    int tiles=(repeats+3)/4;
    if(tiles>7) { sort4096(a,b,s,ids); row_save(state,a); asc_sync(); return; }
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,repeats*4);
    asc_sync_pipe(PIPE_V);
    row_merge(b,a,32,repeats,15);
    row_merge(a,b,128,repeats/4,15);
    if(tiles==4) { row_merge(state,a,512,1,15); return; }
    int tail=(repeats%4)*128;
    __ubuf__ float* last=a+(tiles-1)*1024;
    if(tail==128) last=b+(tiles-1)*1024;
    else if(tail) row_merge(last,b+(tiles-1)*1024,128,1,(1<<(tail/128))-1);
    else tail=512;
    int lists_to_merge=tiles-3;
    __ubuf__ float* short_lists[4]={a+3072,a+4096,a+5120,a+6144};
    int sizes[4]={512,512,512,512};
    short_lists[lists_to_merge-1]=last;
    sizes[lists_to_merge-1]=tail;
    asc_mrgsort4(b,short_lists,1,sizes[0],sizes[1],sizes[2],sizes[3],false,(1<<lists_to_merge)-1);
    asc_sync();
    __ubuf__ float* final_lists[4]={a,a+1024,a+2048,b};
    asc_mrgsort4(state,final_lists,1,512,512,512,(lists_to_merge-1)*512+tail,false,15);
    asc_sync();
}
__aicore__ inline void row_top(__ubuf__ float* s,__ubuf__ int* ids,__ubuf__ float* selected,
                               __ubuf__ float* a,__ubuf__ float* b,
    __ubuf__ float* state,__ubuf__ uint32_t* count,int masked_tail) {
    asc_sync();
    for(int i=0;i<masked_tail;++i) s[16383-i]=-__builtin_inff();
    row_ids(ids,0,512);
    asc_sync();
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,16);
    asc_sync();
    estimate_pivots(a,b);
    asc_sync();
    float pivot=b[0]/16.0f,lower=b[8]/16.0f,last=b[16]/16.0f;
    row_filter(s,ids,count,pivot);
    asc_sync();
    int n=count[0]/4;
    if(n<2048) {
        row_filter(s,ids,count,lower); asc_sync(); n=count[0]/4;
        if(n<2048) { row_filter(s,ids,count,last); asc_sync(); n=count[0]/4; }
    }
    if(n>=2048 && n<=4096) {
        row_gather(s,ids,selected,n);
        asc_sync();
        sort_candidates(a,b,selected,ids,state,n);
    } else {
        for(int i=0;i<4;++i) {
            row_ids(ids,i*4096,4096);
            asc_sync();
            sort4096(a,b,s+i*4096,ids);
            if(i==0) {
                row_save(state,a);
            } else {
                __ubuf__ float* lists[4]={state,a,state,a};
                asc_mrgsort4(b,lists,1,2048,2048,2048,2048,false,3);
                asc_sync();
                row_save(state,b);
            }
            asc_sync();
        }
    }
    asc_sync();
}
"""


@lru_cache(None)
def build_row(tokens=5):
    rows = T.dynamic("rows")

    @T.prim_func
    def qli_sort_row(
        S: T.Tensor((rows, 16384), "float32"),
        Out: T.Tensor((rows, 2048), "int32"),
        Count: T.Tensor((rows, 8), "uint32"),
    ):
        with T.Kernel(rows, prelude=ROW_CODE) as r:
            s = T.alloc_shared((16384,), "float32")
            ids = T.alloc_shared((16384,), "int32")
            selected = T.alloc_shared((4096,), "float32")
            a = T.alloc_shared((8192,), "float32")
            b = T.alloc_shared((8192,), "float32")
            state = T.alloc_shared((7168,), "float32")
            count = T.alloc_shared((8,), "uint32")
            ints = T.view(state, (7168,), "int32")
            T.copy(S[r, :16384], s)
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
                    tokens - 1 - r % tokens,
                )
            )
            with T.SimdVF():
                for i in T.serial(32):
                    _, y = T.simd.vdintlv(T.simd.vld(ints[128 * i]), T.simd.vld(ints[128 * i + 64]))
                    T.simd.vsts(ids[i * 64], y)
            T.copy(ids[:2048], Out[r, :])

    return tilelang.compile(qli_sort_row, target="ascend", execution_backend="cython")


class RowSelect:
    def __init__(self, rows):
        self.kernel = build_row()
        self.out = torch.empty((rows, 2048), dtype=torch.int32, device="npu")
        self.count = torch.empty((rows, 8), dtype=torch.uint32, device="npu")

    def __call__(self, scores, tokens=5, out=None):
        if out is None:
            out = self.out[: scores.shape[0]]
        kernel = self.kernel if tokens == 5 else build_row(tokens)
        kernel(scores, out, self.count[: scores.shape[0]])
        return out.view(-1, 1, 2048)
