#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cstdint>

// 对应 ppl.cv x86 ResizeLinear。
// channels 为 1 或 3。紧密排列时 inWidthStride = inWidth * channels。

namespace imgkit
{
    namespace x86
    {
        IMGKIT_API RetCode ResizeLinear(int32_t              inHeight,
                                        int32_t              inWidth,
                                        int32_t              inWidthStride,
                                        const unsigned char* inData,
                                        int32_t              outHeight,
                                        int32_t              outWidth,
                                        int32_t              outWidthStride,
                                        unsigned char*       outData,
                                        int32_t              channels);
    }  // namespace x86
}  // namespace imgkit
