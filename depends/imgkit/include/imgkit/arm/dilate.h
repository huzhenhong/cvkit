#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cstdint>

// 对应 ppl.cv ARM Dilate。当前结构元为矩形；kernel 可为空。
// scratch 至少 height * outWidthStride，是本库热路径避免内部分配的扩展参数。

namespace imgkit
{
    namespace arm
    {
        IMGKIT_API RetCode Dilate(int32_t              height,
                                  int32_t              width,
                                  int32_t              inWidthStride,
                                  const unsigned char* inData,
                                  int32_t              kernelx_len,
                                  int32_t              kernely_len,
                                  const unsigned char* kernel,
                                  int32_t              outWidthStride,
                                  unsigned char*       outData,
                                  unsigned char*       scratch,
                                  int32_t              iterations = 1);
    }  // namespace arm
}  // namespace imgkit
