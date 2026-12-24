#pragma once

#include "imgkit/c_api.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // CUDA C 接口。链接 libimgkit_cuda.so。指针均为 device 内存。
    // stream 为空时走默认流；本接口只提交 kernel / D2D，不在内部同步。
    // MorphologyEx 需要两块 height * width 的 workspace。
    // 返回值：0 成功，非 0 失败。

    IMGKIT_API int imgkit_cuda_BGR2GRAY(void*                stream,
                                        int32_t              height,
                                        int32_t              width,
                                        int32_t              inWidthStride,
                                        const unsigned char* inData,
                                        int32_t              outWidthStride,
                                        unsigned char*       outData);

    IMGKIT_API int imgkit_cuda_RGB2GRAY(void*                stream,
                                        int32_t              height,
                                        int32_t              width,
                                        int32_t              inWidthStride,
                                        const unsigned char* inData,
                                        int32_t              outWidthStride,
                                        unsigned char*       outData);

    IMGKIT_API int imgkit_cuda_Resize(void*                stream,
                                      int32_t              inHeight,
                                      int32_t              inWidth,
                                      int32_t              inWidthStride,
                                      const unsigned char* inData,
                                      int32_t              outHeight,
                                      int32_t              outWidth,
                                      int32_t              outWidthStride,
                                      unsigned char*       outData,
                                      int32_t              channels,
                                      int32_t              interpolation);

    IMGKIT_API int imgkit_cuda_Erode(void*                stream,
                                     int32_t              height,
                                     int32_t              width,
                                     int32_t              inWidthStride,
                                     const unsigned char* inData,
                                     int32_t              kernelx_len,
                                     int32_t              kernely_len,
                                     const unsigned char* kernel,
                                     int32_t              outWidthStride,
                                     unsigned char*       outData,
                                     unsigned char*       workspace,
                                     int32_t              iterations);

    IMGKIT_API int imgkit_cuda_Dilate(void*                stream,
                                      int32_t              height,
                                      int32_t              width,
                                      int32_t              inWidthStride,
                                      const unsigned char* inData,
                                      int32_t              kernelx_len,
                                      int32_t              kernely_len,
                                      const unsigned char* kernel,
                                      int32_t              outWidthStride,
                                      unsigned char*       outData,
                                      unsigned char*       workspace,
                                      int32_t              iterations);

    IMGKIT_API int imgkit_cuda_MorphologyEx(void*                stream,
                                            int32_t              height,
                                            int32_t              width,
                                            int32_t              inWidthStride,
                                            const unsigned char* inData,
                                            int32_t              outWidthStride,
                                            unsigned char*       outData,
                                            unsigned char*       workspace,
                                            unsigned char*       workspace_ex,
                                            int32_t              op,
                                            int32_t              ksize,
                                            int32_t              iterations);

#ifdef __cplusplus
}
#endif
