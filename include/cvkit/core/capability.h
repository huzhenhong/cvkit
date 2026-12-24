#pragma once

// 能力节点的调度描述。传统算法和深度学习任务实现分开，调度面共用这份描述。
//
// native_memory 声明节点真正计算时所在的位置。
// 调度层必须先把输入放到 native_memory，再调用节点。
// 节点输出也停在 native_memory；是否搬回 host 由调度层按下游需求决定。

#include "cvkit/core/core_export.h"
#include "cvkit/core/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cvkit::core
{

    enum class BK_CORE_EXPORT CapabilityKind : std::uint8_t
    {
        unknown,
        background_model,
        detection,
        face_detection,
        classification,
        segmentation,
        pose,
        facemesh,
        promptable_segmentation,
    };

    struct BK_CORE_EXPORT CapabilityPort
    {
        std::string name{};
        std::string kind{};
        bool        optional{false};
    };

    struct BK_CORE_EXPORT CapabilityDesc
    {
        std::string                 name{};
        CapabilityKind              kind{CapabilityKind::unknown};
        MemoryDevice                native_memory{MemoryDevice::host};
        int                         device_index{0};
        std::vector<CapabilityPort> inputs{};
        std::vector<CapabilityPort> outputs{};
    };

}  // namespace cvkit::core
