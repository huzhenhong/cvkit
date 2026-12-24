#include <catch2/catch_test_macros.hpp>

#include "cvkit/core/capability.h"
#include "cvkit/core/exec.h"
#include "cvkit/core/transfer.h"
#include "cvkit/core/types.h"

TEST_CASE("frame stores image metadata")
{
    cvkit::core::Frame frame{};
    frame.desc.width    = 640;
    frame.desc.height   = 480;
    frame.desc.channels = 3;

    CHECK(frame.desc.width == 640);
    CHECK(frame.desc.height == 480);
    CHECK(frame.desc.channels == 3);
}

TEST_CASE("exec context follows host and cuda queue rules")
{
    cvkit::core::ExecContext host{};
    CHECK(host.valid());

    host.queue = reinterpret_cast<void*>(0x1);
    CHECK_FALSE(host.valid());

    cvkit::core::ExecContext cuda{};
    cuda.memory = cvkit::core::MemoryDevice::cuda;
    CHECK_FALSE(cuda.valid());

    cuda.queue = reinterpret_cast<void*>(0x1);
    CHECK(cuda.valid());
}

TEST_CASE("required transfer is explicit and pairwise")
{
    using cvkit::core::MemoryDevice;
    using cvkit::core::TransferKind;

    CHECK(cvkit::core::required_transfer(MemoryDevice::host, MemoryDevice::host) == TransferKind::none);
    CHECK(cvkit::core::required_transfer(MemoryDevice::cuda, MemoryDevice::cuda) == TransferKind::none);
    CHECK(cvkit::core::required_transfer(MemoryDevice::host, MemoryDevice::cuda) == TransferKind::host_to_cuda);
    CHECK(cvkit::core::required_transfer(MemoryDevice::cuda, MemoryDevice::host) == TransferKind::cuda_to_host);
    CHECK(cvkit::core::required_transfer(MemoryDevice::host, MemoryDevice::npu) == TransferKind::unsupported);
    CHECK(cvkit::core::memory_is_placed_for(MemoryDevice::cuda, MemoryDevice::cuda));
    CHECK_FALSE(cvkit::core::memory_is_placed_for(MemoryDevice::host, MemoryDevice::cuda));
}

TEST_CASE("capability desc records native memory")
{
    cvkit::core::CapabilityDesc desc{};
    desc.name          = "background_model";
    desc.kind          = cvkit::core::CapabilityKind::background_model;
    desc.native_memory = cvkit::core::MemoryDevice::cuda;
    desc.inputs.push_back(cvkit::core::CapabilityPort{"image", "image", false});
    desc.outputs.push_back(cvkit::core::CapabilityPort{"mask", "mask", false});

    CHECK(desc.kind == cvkit::core::CapabilityKind::background_model);
    CHECK(desc.native_memory == cvkit::core::MemoryDevice::cuda);
    CHECK(desc.inputs.front().name == "image");
    CHECK(desc.outputs.front().kind == "mask");
}
