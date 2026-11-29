# SPDX-License-Identifier: Apache-2.0


def single_target_relu(source, target):
    if "qli_scores_stride_longnz_kernel" in source:
        skew = 32
    elif "qli_scores_nz_kernel" in source:
        skew = 64
    else:
        return source
    if "asc_copy_l0c2ub(" not in source:
        return source
    body = source.replace("asc_copy_l0c2ub(", "qli_flip_handoff(")
    pos = body.index('extern "C" __global__')
    wrapper = r"""
__aicore__ inline void qli_flip_handoff(__ubuf__ float* dst,__cc__ float* src,
    uint16_t n,uint16_t m,uint32_t ds,uint16_t ss,int8_t block,asc_dual_dst_mode dual,
    asc_unit_flag_mode flag,asc_quant_mode quant,asc_relu_pre_mode relu,bool channel,
    bool nd,bool dn,bool clip) {
    asc_copy_l0c2ub(dst,src,n,m,(m/2)*16+QLI_SKEW,ss,block,dual,flag,quant,relu,false,false,false,false);
}
"""
    return body[:pos] + wrapper.replace("QLI_SKEW", str(skew)) + body[pos:]
