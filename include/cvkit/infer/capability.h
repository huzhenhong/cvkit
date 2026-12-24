#pragma once

// 能力节点接口。TaskGraph 后续按这个接口挂传统算法和 DL 任务。
//
// 输入输出使用现有 TaskInput / TaskOutput。
// 图像和掩码必须已经位于 desc().native_memory。
// ExecContext.memory 必须与 native_memory 一致。
// run / reset 只提交计算，不搬运、不同步。
//
// classicdet 对齐：
// - ImageView.data/width/height/format/memory 对应已放置图像的像素、尺寸、格式和位置
// - classicdet::ExecContext.memory / queue 对应 cvkit::core::ExecContext
// - BackgroundModel::NativeMemory() 对应 CapabilityDesc::native_memory
// - Reset / Update 对应 reset / run；Foreground 作为 mask 输出

#include "cvkit/core/capability.h"
#include "cvkit/core/exec.h"
#include "cvkit/infer/infer_export.h"
#include "cvkit/infer/task_io.h"

namespace cvkit::infer
{

    [[nodiscard]] inline cvkit::core::MemoryDevice to_core_memory(MemoryDevice memory)
    {
        switch (memory)
        {
            case MemoryDevice::cuda:
                return cvkit::core::MemoryDevice::cuda;
            case MemoryDevice::npu:
                return cvkit::core::MemoryDevice::npu;
            case MemoryDevice::host:
            default:
                return cvkit::core::MemoryDevice::host;
        }
    }

    [[nodiscard]] inline MemoryDevice to_infer_memory(cvkit::core::MemoryDevice memory)
    {
        switch (memory)
        {
            case cvkit::core::MemoryDevice::cuda:
                return MemoryDevice::cuda;
            case cvkit::core::MemoryDevice::npu:
                return MemoryDevice::npu;
            case cvkit::core::MemoryDevice::host:
            default:
                return MemoryDevice::host;
        }
    }

    [[nodiscard]] inline bool image_placed_for(const ImageValue& image, cvkit::core::MemoryDevice required)
    {
        if (to_core_memory(image.memory_device) != required || !image.is_placed())
        {
            return false;
        }
        return true;
    }

    class BK_INFER_EXPORT ICapability
    {
      public:
        virtual ~ICapability();

        virtual cvkit::core::CapabilityDesc desc() const = 0;

        virtual bool                        reset(const TaskInput& input, TaskOutput& output, cvkit::core::ExecContext& ctx)
        {
            static_cast<void>(input);
            static_cast<void>(output);
            static_cast<void>(ctx);
            return true;
        }

        virtual bool run(const TaskInput& input, TaskOutput& output, cvkit::core::ExecContext& ctx) = 0;
    };

}  // namespace cvkit::infer
