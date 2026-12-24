#include "opencv_utils.h"

#include "cvkit/image/ops.h"

#include <cstring>

namespace cvkit::infer::detail
{

    cv::Mat frame_to_mat_copy(const cvkit::core::Frame& frame)
    {
        if (frame.desc.width <= 0 || frame.desc.height <= 0 || frame.desc.channels <= 0 || frame.data.empty())
        {
            return {};
        }

        const auto type = frame.desc.channels == 3 ? CV_8UC3 : CV_8UC1;
        cv::Mat    mat(frame.desc.height, frame.desc.width, type, const_cast<std::uint8_t*>(frame.data.data()));
        return mat.clone();
    }

    cv::Mat resize_linear_u8(const cv::Mat& source, int width, int height)
    {
        if (source.empty() || width <= 0 || height <= 0 || source.depth() != CV_8U ||
            (source.channels() != 1 && source.channels() != 3))
        {
            return {};
        }

        const cv::Mat      packed = source.isContinuous() ? source : source.clone();

        cvkit::core::Frame input{};
        input.desc.width    = packed.cols;
        input.desc.height   = packed.rows;
        input.desc.channels = packed.channels();
        input.desc.format   = packed.channels() == 3 ? cvkit::core::PixelFormat::bgr8 : cvkit::core::PixelFormat::unknown;
        const auto bytes    = packed.total() * packed.elemSize();
        input.data.assign(packed.data, packed.data + bytes);

        const auto resized = cvkit::image::resize(input, width, height);
        if (resized.data.empty() || resized.desc.width != width || resized.desc.height != height)
        {
            return {};
        }

        cv::Mat output(height, width, packed.type());
        if (resized.data.size() != output.total() * output.elemSize())
        {
            return {};
        }
        std::memcpy(output.data, resized.data.data(), resized.data.size());
        return output;
    }

}  // namespace cvkit::infer::detail
