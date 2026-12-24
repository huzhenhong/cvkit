#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cuda_runtime.h>
#include <cstdint>

// 对应 ppl.cv CUDA Resize。当前只支持 INTERPOLATION_LINEAR。
// channels 为 1 或 3。紧密排列时 inWidthStride = inWidth * channels。

namespace imgkit
{
    namespace cuda
    {
        IMGKIT_API RetCode Resize(cudaStream_t         stream,
                                  int32_t              inHeight,
                                  int32_t              inWidth,
                                  int32_t              inWidthStride,
                                  const unsigned char* inData,
                                  int32_t              outHeight,
                                  int32_t              outWidth,
                                  int32_t              outWidthStride,
                                  unsigned char*       outData,
                                  int32_t              channels,
                                  InterpolationType    interpolation = INTERPOLATION_LINEAR);
    }  // namespace cuda
}  // namespace imgkit
