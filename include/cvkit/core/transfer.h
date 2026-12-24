#pragma once

// 显式搬运规则。
//
// 媒体只声明帧在 host 还是 cuda。
// 调度层比较媒体位置、能力节点 native memory、以及下游是否要读 host 结果，
// 再决定是否插入 H2D / D2H。
// 能力节点和算法库只处理已经放到位的缓冲；位置不符时直接失败，不得在节点内隐式拷贝。

#include "cvkit/core/core_export.h"
#include "cvkit/core/types.h"

#include <cstdint>

namespace cvkit::core
{

    enum class BK_CORE_EXPORT TransferKind : std::uint8_t
    {
        none,
        host_to_cuda,
        cuda_to_host,
        unsupported,
    };

    [[nodiscard]] inline TransferKind required_transfer(MemoryDevice from, MemoryDevice to)
    {
        if (from == to)
        {
            return TransferKind::none;
        }
        if (from == MemoryDevice::host && to == MemoryDevice::cuda)
        {
            return TransferKind::host_to_cuda;
        }
        if (from == MemoryDevice::cuda && to == MemoryDevice::host)
        {
            return TransferKind::cuda_to_host;
        }
        return TransferKind::unsupported;
    }

    [[nodiscard]] inline bool memory_is_placed_for(MemoryDevice actual, MemoryDevice required)
    {
        return actual == required;
    }

}  // namespace cvkit::core
