#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cstdint>

// morphologyEx 是本库在 Erode / Dilate 之上的组合接口，供 OPEN / CLOSE 使用。
// scratch 至少 height * width。

namespace imgkit
{
    namespace x86
    {
        IMGKIT_API RetCode MorphologyEx(int32_t              height,
                                        int32_t              width,
                                        int32_t              inWidthStride,
                                        const unsigned char* inData,
                                        int32_t              outWidthStride,
                                        unsigned char*       outData,
                                        unsigned char*       scratch,
                                        MorphTypes           op,
                                        int32_t              ksize,
                                        int32_t              iterations = 1);
    }  // namespace x86
}  // namespace imgkit
