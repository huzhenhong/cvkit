#include "yolo_preprocess_cuda.h"

#if defined(CVKIT_WITH_CUDA_PREPROCESS_KERNEL)
    #include "yolo_preprocess_cuda_kernel.h"
#endif

namespace cvkit::infer::detail
{

    std::optional<LetterboxResult> preprocess_yolo_cuda(
        const cvkit::infer::ImageValue&  image,
        const std::vector<std::int64_t>& input_shape,
        bool                             prefer_device_tensor_output,
        std::string*                     error_message,
        void*                            queue)
    {
        if (!image.has_valid_device_view())
        {
            if (error_message != nullptr)
            {
                *error_message = "cuda image input does not expose a valid external device view";
            }
            return std::nullopt;
        }

#if defined(CVKIT_WITH_CUDA_PREPROCESS_KERNEL)
        LetterboxResult result{};
        if (preprocess_yolo_cuda_kernel(image, input_shape, prefer_device_tensor_output, result, queue))
        {
            return result;
        }
        if (error_message != nullptr)
        {
            *error_message = "cuda kernel preprocess failed";
        }
        return std::nullopt;
#else
        static_cast<void>(input_shape);
        static_cast<void>(prefer_device_tensor_output);
        static_cast<void>(queue);
        if (error_message != nullptr)
        {
            *error_message = "cuda preprocess kernel is not available in this build";
        }
        return std::nullopt;
#endif
    }

}  // namespace cvkit::infer::detail
