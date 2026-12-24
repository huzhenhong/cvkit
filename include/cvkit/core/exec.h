#pragma once

// 调度层交给能力节点的执行上下文。
//
// 调度层负责：放置内存、选择 stream、按需等待。
// 能力节点只在已经放到位的缓冲上计算：
// - host：queue 必须为空，在调用线程上完成
// - cuda：queue 是调度层持有的 cudaStream_t，以 void* 传递，避免把 CUDA 运行时类型写进公共头
// 能力节点不得自行创建 stream，不得做 H2D/D2H，也不得替调度层同步。

#include "cvkit/core/core_export.h"
#include "cvkit/core/types.h"

namespace cvkit::core
{

    struct BK_CORE_EXPORT ExecContext
    {
        MemoryDevice       memory{MemoryDevice::host};
        int                device_index{0};
        void*              queue{nullptr};

        [[nodiscard]] bool valid() const
        {
            if (memory == MemoryDevice::host)
            {
                return queue == nullptr;
            }
            if (memory == MemoryDevice::cuda)
            {
                return queue != nullptr;
            }
            return false;
        }
    };

}  // namespace cvkit::core
