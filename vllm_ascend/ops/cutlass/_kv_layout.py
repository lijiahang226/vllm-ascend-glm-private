"""Packed sparse KV caches: page pitch may vary, page contents may not."""


def has_contiguous_pages(kv):
    # Shape and byte dtype are checked by the caller. The singleton head axis
    # has no effect on addresses. A one-page view never uses its outer stride.
    return (
        kv.stride(3) == 1
        and kv.stride(1) == kv.shape[3]
        and (kv.shape[0] == 1 or kv.stride(0) >= kv.shape[1] * kv.shape[3])
    )


def paged_kv_admission(signature):
    # Both contracts declare exactly the KV inputs as quantized. Keep the
    # contiguity rule for every other tensor, including supplied out buffers.
    flags = dict(signature.specializations).get("tensor_contiguity", "")
    kv_indices = dict(signature.inference.quantization) if signature.inference else {}
    if any(flag == "0" and i not in kv_indices for i, flag in enumerate(flags)):
        return ("only KV caches may be non-contiguous along the page axis",)
    return ()
