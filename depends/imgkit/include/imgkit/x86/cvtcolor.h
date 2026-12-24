#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cstdint>

// 对应 ppl.cv x86 BGR2GRAY / RGB2GRAY。
// inWidthStride 以元素计，紧密排列时等于 width * 3；outWidthStride 紧密排列时等于 width。

namespace imgkit
{
    namespace x86
    {
        IMGKIT_API RetCode BGR2GRAY(int32_t              height,
                                    int32_t              width,
                                    int32_t              inWidthStride,
                                    const unsigned char* inData,
                                    int32_t              outWidthStride,
                                    unsigned char*       outData);

        IMGKIT_API RetCode RGB2GRAY(int32_t              height,
                                    int32_t              width,
                                    int32_t              inWidthStride,
                                    const unsigned char* inData,
                                    int32_t              outWidthStride,
                                    unsigned char*       outData);
    }  // namespace x86
}  // namespace imgkit
