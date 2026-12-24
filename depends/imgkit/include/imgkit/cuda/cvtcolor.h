#pragma once

#include "imgkit/types.h"
#include "imgkit/export.h"

#include <cuda_runtime.h>
#include <cstdint>

// 对应 ppl.cv CUDA BGR2GRAY / RGB2GRAY。stream 为空时走默认流。
// inWidthStride 以元素计，紧密排列时等于 width * 3；outWidthStride 紧密排列时等于 width。

namespace imgkit
{
    namespace cuda
    {
        IMGKIT_API RetCode BGR2GRAY(cudaStream_t         stream,
                                    int32_t              height,
                                    int32_t              width,
                                    int32_t              inWidthStride,
                                    const unsigned char* inData,
                                    int32_t              outWidthStride,
                                    unsigned char*       outData);

        IMGKIT_API RetCode RGB2GRAY(cudaStream_t         stream,
                                    int32_t              height,
                                    int32_t              width,
                                    int32_t              inWidthStride,
                                    const unsigned char* inData,
                                    int32_t              outWidthStride,
                                    unsigned char*       outData);
    }  // namespace cuda
}  // namespace imgkit
