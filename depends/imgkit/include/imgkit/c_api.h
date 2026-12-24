#pragma once

#include "imgkit/export.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    // 主机 C 接口。链接 libimgkit_<arch>_st.so 或 libimgkit_<arch>_mt.so。
    // 同一进程不要同时链接 st 与 mt。
    // 参数顺序与 ppl.cv 对齐：height / width / stride / data。
    // mt 库内部用 OpenMP；当前只接受紧密排列（stride == width * channels）。
    // 形态学结构元为矩形；kernel 可为空。scratch 至少 height * width。
    // 返回值：0 成功，非 0 失败。

    enum
    {
        IMGKIT_RC_SUCCESS           = 0,
        IMGKIT_RC_INVALID_VALUE     = 1,
        IMGKIT_MORPH_ERODE          = 0,
        IMGKIT_MORPH_DILATE         = 1,
        IMGKIT_MORPH_OPEN           = 2,
        IMGKIT_MORPH_CLOSE          = 3,
        IMGKIT_INTERPOLATION_LINEAR = 1
    };

    IMGKIT_API int imgkit_BGR2GRAY(int32_t              height,
                                   int32_t              width,
                                   int32_t              inWidthStride,
                                   const unsigned char* inData,
                                   int32_t              outWidthStride,
                                   unsigned char*       outData);

    IMGKIT_API int imgkit_RGB2GRAY(int32_t              height,
                                   int32_t              width,
                                   int32_t              inWidthStride,
                                   const unsigned char* inData,
                                   int32_t              outWidthStride,
                                   unsigned char*       outData);

    IMGKIT_API int imgkit_ResizeLinear(int32_t              inHeight,
                                       int32_t              inWidth,
                                       int32_t              inWidthStride,
                                       const unsigned char* inData,
                                       int32_t              outHeight,
                                       int32_t              outWidth,
                                       int32_t              outWidthStride,
                                       unsigned char*       outData,
                                       int32_t              channels);

    IMGKIT_API int imgkit_Erode(int32_t              height,
                                int32_t              width,
                                int32_t              inWidthStride,
                                const unsigned char* inData,
                                int32_t              kernelx_len,
                                int32_t              kernely_len,
                                const unsigned char* kernel,
                                int32_t              outWidthStride,
                                unsigned char*       outData,
                                unsigned char*       scratch,
                                int32_t              iterations);

    IMGKIT_API int imgkit_Dilate(int32_t              height,
                                 int32_t              width,
                                 int32_t              inWidthStride,
                                 const unsigned char* inData,
                                 int32_t              kernelx_len,
                                 int32_t              kernely_len,
                                 const unsigned char* kernel,
                                 int32_t              outWidthStride,
                                 unsigned char*       outData,
                                 unsigned char*       scratch,
                                 int32_t              iterations);

    IMGKIT_API int imgkit_MorphologyEx(int32_t              height,
                                       int32_t              width,
                                       int32_t              inWidthStride,
                                       const unsigned char* inData,
                                       int32_t              outWidthStride,
                                       unsigned char*       outData,
                                       unsigned char*       scratch,
                                       int32_t              op,
                                       int32_t              ksize,
                                       int32_t              iterations);

#ifdef __cplusplus
}
#endif
