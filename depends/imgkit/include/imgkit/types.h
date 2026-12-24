#pragma once

// 与 ppl.cv 对齐的公共类型。当前实现只覆盖 uint8 子集。

namespace imgkit
{
    enum RetCode
    {
        RC_SUCCESS       = 0,
        RC_INVALID_VALUE = 1
    };

    enum InterpolationType
    {
        INTERPOLATION_LINEAR = 1
    };

    enum BorderType
    {
        BORDER_CONSTANT    = 0,
        BORDER_REPLICATE   = 1,
        BORDER_REFLECT     = 2,
        BORDER_REFLECT_101 = 4,
        BORDER_DEFAULT     = BORDER_REFLECT_101
    };

    enum MorphTypes
    {
        MORPH_ERODE  = 0,
        MORPH_DILATE = 1,
        MORPH_OPEN   = 2,
        MORPH_CLOSE  = 3
    };
}  // namespace imgkit
