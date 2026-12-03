# SPDX-License-Identifier: Apache-2.0

"""Shared Ascend device sorting/merge primitives used by every TopK strategy.

Scores arrive with the causal mask applied by the scoring stage. The prelude
uses native bit sorting, four-way merge and SIMD compaction; it is compiled
as part of each TileLang kernel, not executed on the host.
"""

TOPK_CODE = r"""
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void row_ids(__ubuf__ int32_t* ids,int base,int n) {
    auto all=asc_create_mask_b32(PAT_ALL);
    for(int j=0;j<n;j+=64) {
        vector_int32_t ix;
        asc_arange(ix,base+j);
        asc_storealign(ids+j,ix,all);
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
    for(int j=0;j<4096;j+=64) {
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
    asc_sync();
}
__aicore__ inline void sort4096(__ubuf__ float* a,__ubuf__ float* b,__ubuf__ float* s,__ubuf__ int* ids) {
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,128);
    asc_sync();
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
    asc_sync();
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
__aicore__ inline void row_top_full(__ubuf__ float* s,__ubuf__ int* ids,__ubuf__ float* selected,
                               __ubuf__ float* a,__ubuf__ float* b,
    __ubuf__ float* state,__ubuf__ uint32_t* count) {
    asc_sync();
    row_ids(ids,0,512);
    asc_sync();
    asc_bitsort(a,s,(__ubuf__ uint32_t*)ids,16);
    asc_sync();
    row_merge(b,a,32,4,15);
    row_merge(a,b,128,1,15);
    float pivot=a[2*70],lower=a[2*85],last=a[2*110];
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

__aicore__ inline void qli_merge_pair(__ubuf__ float* state,
    __ubuf__ float* incoming, __ubuf__ float* scratch) {
    __ubuf__ float* lists[4]={state,incoming,state,incoming};
    asc_sync();
    asc_mrgsort4(scratch,lists,1,2048,2048,2048,2048,false,3);
    asc_sync();
    row_save(state,scratch);
    asc_sync();
}
__aicore__ inline void qli_merge_quad(__ubuf__ float* state,
    __ubuf__ float* incoming,__ubuf__ float* scratch) {
    __ubuf__ float* lists[4]={state,incoming,incoming+4096,incoming+8192};
    asc_sync();
    asc_mrgsort4(scratch,lists,1,2048,2048,2048,2048,false,15);
    asc_sync(); row_save(state,scratch); asc_sync();
}
__simd_vf__ inline void qli_tail_max(__ubuf__ float* s,__ubuf__ float* out) {
    auto all=asc_create_mask_b32(PAT_ALL);
    auto maximum=simd_inst::vdup<float>(-__builtin_inff(),all,MODE_ZEROING);
    for(int j=4096;j<16384;j+=64) {
        auto value=simd_inst::vlds_norm<float>(s+j,0);
        asc_max(maximum,maximum,value,all);
    }
    vector_float reduced;
    asc_reduce_max(reduced,maximum,all);
    vector_int32_t lane; asc_arange(lane,0);
    asc_storealign(out,reduced,simd_inst::vcmps_lt(lane,1,all));
}
__aicore__ inline void row_top(__ubuf__ float* s,__ubuf__ int* ids,
    __ubuf__ float* selected,__ubuf__ float* a,__ubuf__ float* b,
    __ubuf__ float* state,__ubuf__ uint32_t* count) {
    asc_sync(); qli_tail_max(s,(__ubuf__ float*)count); asc_sync();
    if(((__ubuf__ float*)count)[0]==-__builtin_inff()) {
        row_ids(ids,0,4096); asc_sync(); sort4096(a,b,s,ids);
        row_save(state,a); asc_sync();
    } else row_top_full(s,ids,selected,a,b,state,count);
}
"""
