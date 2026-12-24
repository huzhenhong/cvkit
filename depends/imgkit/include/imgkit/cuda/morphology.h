#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cuda_runtime.h>
#include <cstdint>

// MorphologyEx 是本库在 Erode / Dilate 之上的组合接口，供 OPEN / CLOSE 使用。
// workspace 与 workspace_ex 各至少 height * width。

namespace imgkit
{
    namespace cuda
    {
        IMGKIT_API RetCode MorphologyEx(cudaStream_t         stream,
                                        int32_t              height,
                                        int32_t              width,
                                        int32_t              inWidthStride,
                                        const unsigned char* inData,
                                        int32_t              outWidthStride,
                                        unsigned char*       outData,
                                        unsigned char*       workspace,
                                        unsigned char*       workspace_ex,
                                        MorphTypes           op,
                                        int32_t              ksize,
                                        int32_t              iterations = 1);
    }  // namespace cuda
}  // namespace imgkit
