#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <acl/acl_rt.h>
#include <c10/core/Storage.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

void launch(const std::string& name, std::uintptr_t function, std::uint32_t blocks, std::string payload,
            std::vector<at::Tensor> tensors)
{
    TORCH_CHECK(function != 0 && blocks > 0, "Invalid CATLASS DSL kernel or block count");
    const auto stream = c10_npu::getCurrentNPUStream();
    std::vector<c10::Storage> storages;
    storages.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        TORCH_CHECK(tensor.device() == stream.device() && tensor.has_storage(),
                    "CATLASS DSL tensors must have storage on the launch device");
        c10::Storage storage = tensor.storage();
        c10_npu::NPUCachingAllocator::recordStream(storage.data_ptr(), stream);
        storages.emplace_back(std::move(storage));
    }
    if (payload.empty()) {
        payload.resize(sizeof(std::uint64_t), '\0');
    }

    // Keep the packet and its storage owners alive until CANN consumes the launch.
    // Capture c10::Storage instead of at::Tensor so the taskqueue background thread
    // never destroys a TorchNPU TensorImpl/PyObject slot (which would take the GIL
    // while the main thread holds it waiting for the queue, causing AB-BA deadlock).
    const auto raw_stream = stream.stream(false);
    auto submit = [function, blocks, raw_stream, payload = std::move(payload),
                   storages = std::move(storages)]() mutable -> int {
        return aclrtLaunchKernelWithHostArgs(reinterpret_cast<aclrtFuncHandle>(function), blocks, raw_stream, nullptr,
                                             payload.data(), payload.size(), nullptr, 0);
    };
    at_npu::native::OpCommand::RunOpApiV2(name, submit);
}

}  // namespace

PYBIND11_MODULE(_flashinfer_catlass_dsl_launcher, module)
{
    module.def("launch", &launch, pybind11::call_guard<pybind11::gil_scoped_release>());
}
