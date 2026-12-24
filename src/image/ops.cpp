#include "cvkit/image/ops.h"

#if defined(CVKIT_WITH_IMGKIT)
    #include "imgkit/c_api.h"
#else
    #include <opencv2/core.hpp>
    #include <opencv2/imgproc.hpp>
#endif

namespace cvkit::image
{

    cvkit::core::Frame resize(const cvkit::core::Frame& input, int width, int height)
    {
        cvkit::core::Frame output{};
        output.desc.width    = width;
        output.desc.height   = height;
        output.desc.channels = input.desc.channels;
        output.desc.format   = input.desc.format;
        output.pts           = input.pts;
        output.source        = input.source;

#if defined(CVKIT_WITH_IMGKIT)
        if (input.desc.width <= 0 || input.desc.height <= 0 || width <= 0 || height <= 0 ||
            (input.desc.channels != 1 && input.desc.channels != 3) || input.data.empty())
        {
            return output;
        }

        const auto in_stride  = input.desc.width * input.desc.channels;
        const auto out_stride = width * input.desc.channels;
        const auto in_bytes   = static_cast<std::size_t>(in_stride) * static_cast<std::size_t>(input.desc.height);
        if (input.data.size() < in_bytes)
        {
            return output;
        }

        output.data.resize(static_cast<std::size_t>(out_stride) * static_cast<std::size_t>(height));
        const int rc = imgkit_ResizeLinear(
            input.desc.height,
            input.desc.width,
            in_stride,
            input.data.data(),
            height,
            width,
            out_stride,
            output.data.data(),
            input.desc.channels);
        if (rc != IMGKIT_RC_SUCCESS)
        {
            output.data.clear();
        }
#else
        if (input.desc.width <= 0 || input.desc.height <= 0 || input.desc.channels <= 0 || input.data.empty())
        {
            return output;
        }

        const auto input_type = input.desc.channels == 3 ? CV_8UC3 : CV_8UC1;
        cv::Mat    input_mat(input.desc.height, input.desc.width, input_type, const_cast<std::uint8_t*>(input.data.data()));
        cv::Mat    output_mat;
        cv::resize(input_mat, output_mat, cv::Size(width, height), 0.0, 0.0, cv::INTER_LINEAR);

        const auto bytes = output_mat.total() * output_mat.elemSize();
        output.data.assign(output_mat.data, output_mat.data + bytes);
#endif
        return output;
    }

}  // namespace cvkit::image
