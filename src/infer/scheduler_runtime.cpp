#include "scheduler_runtime.h"

#include "cvkit/core/transfer.h"
#include "cvkit/infer/capability.h"

#include <cstring>
#include <future>
#include <utility>

#if defined(CVKIT_WITH_CUDA_RUNTIME)
    #include <cuda_runtime_api.h>
#endif

namespace cvkit::infer::detail
{
    namespace
    {

        void set_error(std::string* error_message, std::string message)
        {
            if (error_message != nullptr)
            {
                *error_message = std::move(message);
            }
        }

        [[nodiscard]] ImageValue image_from_frame(const cvkit::core::Frame& frame)
        {
            ImageValue image{};
            image.frame         = frame;
            image.memory_device = MemoryDevice::host;
            image.device        = DeviceRef{DeviceKind::cpu, 0};
            image.storage       = StorageKind::owned;
            return image;
        }

        [[nodiscard]] const ImageValue* find_image_value(const TaskInput& input, ImageValue& converted)
        {
            if (const auto* image = input.find<ImageValue>("image"); image != nullptr)
            {
                return image;
            }
            if (const auto* frame = input.find<cvkit::core::Frame>("image"); frame != nullptr)
            {
                converted = image_from_frame(*frame);
                return &converted;
            }
            return nullptr;
        }

        [[nodiscard]] TaskInput replace_image(const TaskInput& input, ImageValue image)
        {
            TaskInput placed{};
            bool      replaced = false;
            for (const auto& item : input.items)
            {
                if (item.name == "image")
                {
                    placed.add("image", image);
                    replaced = true;
                    continue;
                }
                placed.items.push_back(item);
            }
            if (!replaced)
            {
                placed.add("image", std::move(image));
            }
            return placed;
        }

#if defined(CVKIT_WITH_CUDA_RUNTIME)
        [[nodiscard]] cudaStream_t as_stream(void* queue)
        {
            return static_cast<cudaStream_t>(queue);
        }

        void cuda_free_device(void* ptr)
        {
            if (ptr != nullptr)
            {
                cudaFree(ptr);
            }
        }
#endif

    }  // namespace

    SchedulerRuntime::SchedulerRuntime() = default;

    SchedulerRuntime::~SchedulerRuntime()
    {
#if defined(CVKIT_WITH_CUDA_RUNTIME)
        std::lock_guard<std::mutex> lock(mutex_);
        if (stream_ != nullptr)
        {
            cudaStreamSynchronize(as_stream(stream_));
            cudaStreamDestroy(as_stream(stream_));
            stream_ = nullptr;
        }
#endif
    }

    bool SchedulerRuntime::ensure_ready(int device_index)
    {
        device_index_ = device_index;
#if !defined(CVKIT_WITH_CUDA_RUNTIME)
        static_cast<void>(device_index);
        return true;
#else
        std::lock_guard<std::mutex> lock(mutex_);
        if (cudaSetDevice(device_index_) != cudaSuccess)
        {
            return false;
        }
        if (stream_ == nullptr && cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t*>(&stream_), cudaStreamNonBlocking) != cudaSuccess)
        {
            stream_ = nullptr;
            return false;
        }
        return stream_ != nullptr;
#endif
    }

    bool SchedulerRuntime::wait()
    {
#if !defined(CVKIT_WITH_CUDA_RUNTIME)
        return true;
#else
        std::lock_guard<std::mutex> lock(mutex_);
        if (stream_ == nullptr)
        {
            return true;
        }
        return cudaStreamSynchronize(as_stream(stream_)) == cudaSuccess;
#endif
    }

    void* SchedulerRuntime::queue() const
    {
#if !defined(CVKIT_WITH_CUDA_RUNTIME)
        return nullptr;
#else
        std::lock_guard<std::mutex> lock(mutex_);
        return stream_;
#endif
    }

    cvkit::core::ExecContext SchedulerRuntime::exec_context(cvkit::core::MemoryDevice memory, int device_index) const
    {
        cvkit::core::ExecContext ctx{};
        ctx.memory       = memory;
        ctx.device_index = device_index;
        if (memory == cvkit::core::MemoryDevice::cuda)
        {
            ctx.queue = queue();
        }
        return ctx;
    }

    std::optional<ImageValue> SchedulerRuntime::place_image(
        const ImageValue& image,
        MemoryDevice      required,
        std::string*      error_message)
    {
        const auto from = to_core_memory(image.memory_device);
        const auto to   = to_core_memory(required);
        const auto kind = cvkit::core::required_transfer(from, to);
        if (kind == cvkit::core::TransferKind::none)
        {
            if (!image_placed_for(image, to) && !(required == MemoryDevice::host && image.has_valid_host_layout()))
            {
                set_error(error_message, "input image is not placed for the required memory");
                return std::nullopt;
            }
            return image;
        }
        if (kind == cvkit::core::TransferKind::unsupported)
        {
            set_error(error_message, "required image transfer is unsupported");
            return std::nullopt;
        }

#if !defined(CVKIT_WITH_CUDA_RUNTIME)
        set_error(error_message, "cuda runtime is not available for image transfer");
        return std::nullopt;
#else
        if (!ensure_ready(image.device.index) || !wait())
        {
            set_error(error_message, "failed to prepare scheduler cuda stream");
            return std::nullopt;
        }

        if (kind == cvkit::core::TransferKind::host_to_cuda)
        {
            if (!image.has_valid_host_layout())
            {
                set_error(error_message, "host input image must be host accessible");
                return std::nullopt;
            }

            const auto packed_stride = image.packed_row_stride_bytes();
            const auto height        = static_cast<std::size_t>(
                image.frame.desc.format == cvkit::core::PixelFormat::nv12 ? image.frame.desc.height * 3 / 2 : image.frame.desc.height);
            const auto bytes = packed_stride * (image.frame.desc.format == cvkit::core::PixelFormat::nv12 ? static_cast<std::size_t>(image.frame.desc.height) * 3U / 2U : static_cast<std::size_t>(image.frame.desc.height));
            if (bytes == 0U)
            {
                set_error(error_message, "host input image has an empty byte size");
                return std::nullopt;
            }

            void* device_ptr = nullptr;
            if (cudaMalloc(&device_ptr, bytes) != cudaSuccess)
            {
                set_error(error_message, "failed to allocate cuda image buffer");
                return std::nullopt;
            }

            const auto* src           = static_cast<const unsigned char*>(image.pixel_data());
            const auto  source_stride = image.effective_row_stride_bytes();
            cudaError_t copy_status   = cudaSuccess;
            if (image.frame.desc.format == cvkit::core::PixelFormat::nv12 || image.is_packed())
            {
                copy_status = cudaMemcpyAsync(device_ptr, src, bytes, cudaMemcpyHostToDevice, as_stream(queue()));
            }
            else
            {
                copy_status = cudaMemcpy2DAsync(
                    device_ptr,
                    packed_stride,
                    src,
                    source_stride,
                    packed_stride,
                    height,
                    cudaMemcpyHostToDevice,
                    as_stream(queue()));
            }
            if (copy_status != cudaSuccess)
            {
                cudaFree(device_ptr);
                set_error(error_message, "failed to copy host image to cuda");
                return std::nullopt;
            }

            ImageValue placed       = image;
            placed.memory_device    = MemoryDevice::cuda;
            placed.device           = DeviceRef{DeviceKind::cuda, device_index_};
            placed.storage          = StorageKind::owned;
            placed.row_stride_bytes = packed_stride;
            placed.external_data    = device_ptr;
            placed.storage_bytes    = bytes;
            placed.storage_owner    = std::shared_ptr<void>(device_ptr, cuda_free_device);
            placed.frame.data.clear();
            return placed;
        }

        if (!image.has_valid_device_view())
        {
            set_error(error_message, "cuda image does not expose a valid external device view");
            return std::nullopt;
        }

        const auto packed_stride = image.packed_row_stride_bytes();
        const auto rows          = image.frame.desc.format == cvkit::core::PixelFormat::nv12 ? static_cast<std::size_t>(image.frame.desc.height) * 3U / 2U : static_cast<std::size_t>(image.frame.desc.height);
        const auto bytes         = packed_stride * rows;
        if (bytes == 0U)
        {
            set_error(error_message, "cuda image has an empty byte size");
            return std::nullopt;
        }

        ImageValue placed       = image;
        placed.memory_device    = MemoryDevice::host;
        placed.device           = DeviceRef{DeviceKind::cpu, 0};
        placed.storage          = StorageKind::owned;
        placed.row_stride_bytes = packed_stride;
        placed.external_data    = nullptr;
        placed.storage_bytes    = 0;
        placed.storage_owner.reset();
        placed.frame.data.assign(bytes, std::uint8_t{0});

        const auto copy_status = cudaMemcpy2DAsync(
            placed.frame.data.data(),
            packed_stride,
            image.external_data,
            image.effective_row_stride_bytes(),
            packed_stride,
            rows,
            cudaMemcpyDeviceToHost,
            as_stream(queue()));
        if (copy_status != cudaSuccess || !wait())
        {
            set_error(error_message, "failed to copy cuda image to host");
            return std::nullopt;
        }
        return placed;
#endif
    }

    std::optional<TensorValue> SchedulerRuntime::place_tensor(
        const TensorValue& tensor,
        MemoryDevice       required,
        std::string*       error_message)
    {
        const auto kind = cvkit::core::required_transfer(to_core_memory(tensor.memory_device), to_core_memory(required));
        if (kind == cvkit::core::TransferKind::none)
        {
            if (required == MemoryDevice::host && !tensor.has_valid_host_layout())
            {
                set_error(error_message, "host tensor is not placed");
                return std::nullopt;
            }
            if (required == MemoryDevice::cuda && !tensor.has_valid_device_view())
            {
                set_error(error_message, "cuda tensor is not placed");
                return std::nullopt;
            }
            return tensor;
        }
        if (kind == cvkit::core::TransferKind::unsupported)
        {
            set_error(error_message, "required tensor transfer is unsupported");
            return std::nullopt;
        }

#if !defined(CVKIT_WITH_CUDA_RUNTIME)
        set_error(error_message, "cuda runtime is not available for tensor transfer");
        return std::nullopt;
#else
        if (!ensure_ready(device_index_))
        {
            set_error(error_message, "failed to prepare scheduler cuda stream");
            return std::nullopt;
        }

        const auto bytes = tensor.packed_byte_size();
        if (bytes == 0U)
        {
            set_error(error_message, "tensor has an empty byte size");
            return std::nullopt;
        }

        if (kind == cvkit::core::TransferKind::host_to_cuda)
        {
            if (!tensor.has_valid_host_layout())
            {
                set_error(error_message, "host tensor does not expose a valid host layout");
                return std::nullopt;
            }

            void* device_ptr = nullptr;
            if (cudaMalloc(&device_ptr, bytes) != cudaSuccess)
            {
                set_error(error_message, "failed to allocate cuda tensor buffer");
                return std::nullopt;
            }
            if (cudaMemcpyAsync(device_ptr, tensor.data.data(), bytes, cudaMemcpyHostToDevice, as_stream(queue())) != cudaSuccess)
            {
                cudaFree(device_ptr);
                set_error(error_message, "failed to copy host tensor to cuda");
                return std::nullopt;
            }

            TensorValue placed   = tensor;
            placed.memory_device = MemoryDevice::cuda;
            placed.storage       = StorageKind::owned;
            placed.external_data = device_ptr;
            placed.storage_bytes = bytes;
            placed.storage_owner = std::shared_ptr<void>(device_ptr, cuda_free_device);
            placed.data.clear();
            return placed;
        }

        if (!tensor.has_valid_device_view())
        {
            set_error(error_message, "cuda tensor does not expose a valid external device view");
            return std::nullopt;
        }
        if (!wait())
        {
            set_error(error_message, "failed to wait for cuda tensor producers");
            return std::nullopt;
        }

        TensorValue placed   = tensor;
        placed.memory_device = MemoryDevice::host;
        placed.storage       = StorageKind::owned;
        placed.external_data = nullptr;
        placed.storage_bytes = 0;
        placed.storage_owner.reset();
        placed.data.assign(tensor.element_count(), 0.0F);
        if (cudaMemcpyAsync(placed.data.data(), tensor.external_data, bytes, cudaMemcpyDeviceToHost, as_stream(queue())) != cudaSuccess ||
            !wait())
        {
            set_error(error_message, "failed to copy cuda tensor to host");
            return std::nullopt;
        }
        return placed;
#endif
    }

    MemoryDevice SchedulerRuntime::required_image_memory(
        TaskKind         task,
        Backend          backend,
        const DeviceRef& device,
        const TaskInput& input) const
    {
        ImageValue  converted{};
        const auto* image = find_image_value(input, converted);
        if (image == nullptr || image->memory_device != MemoryDevice::cuda)
        {
            return MemoryDevice::host;
        }

#if defined(CVKIT_WITH_CUDA_PREPROCESS_KERNEL)
        if (task == TaskKind::detection)
        {
            return MemoryDevice::cuda;
        }
        if (task == TaskKind::promptable_segmentation && backend == Backend::onnxruntime && device.kind == DeviceKind::cuda)
        {
            return MemoryDevice::cuda;
        }
#else
        static_cast<void>(task);
        static_cast<void>(backend);
        static_cast<void>(device);
#endif
        return MemoryDevice::host;
    }

    std::optional<TaskInput> SchedulerRuntime::place_task_input(
        const TaskInput& input,
        MemoryDevice     required_image_memory,
        std::string*     error_message)
    {
        ImageValue  converted{};
        const auto* image = find_image_value(input, converted);
        if (image == nullptr)
        {
            return input;
        }

        auto placed_image = place_image(*image, required_image_memory, error_message);
        if (!placed_image.has_value())
        {
            return std::nullopt;
        }
        return replace_image(input, std::move(*placed_image));
    }

    ScheduledBackendSession::ScheduledBackendSession(
        std::shared_ptr<IBackendSession>  inner,
        std::shared_ptr<SchedulerRuntime> scheduler)
        : inner_(std::move(inner))
        , scheduler_(std::move(scheduler))
    {
    }

    bool ScheduledBackendSession::load(const ModelSpec& spec)
    {
        if (inner_ == nullptr || !inner_->load(spec) || !inner_->ready())
        {
            return false;
        }
        if (scheduler_ != nullptr)
        {
            const auto device_index = spec.device.kind == DeviceKind::cuda ? spec.device.index : 0;
            if (!scheduler_->ensure_ready(device_index))
            {
                return false;
            }
            inner_->set_execution_queue(scheduler_->queue());
        }
        return true;
    }

    bool ScheduledBackendSession::ready() const
    {
        return inner_ != nullptr && inner_->ready();
    }

    Backend ScheduledBackendSession::backend() const
    {
        return inner_ != nullptr ? inner_->backend() : Backend::none;
    }

    const TensorInfo* ScheduledBackendSession::input_info(std::size_t index) const
    {
        return inner_ != nullptr ? inner_->input_info(index) : nullptr;
    }

    const TensorInfo* ScheduledBackendSession::output_info(std::size_t index) const
    {
        return inner_ != nullptr ? inner_->output_info(index) : nullptr;
    }

    void ScheduledBackendSession::set_execution_queue(void* queue)
    {
        if (inner_ != nullptr)
        {
            inner_->set_execution_queue(queue);
        }
    }

    MemoryDevice ScheduledBackendSession::native_input_memory() const
    {
        return inner_ != nullptr ? inner_->native_input_memory() : MemoryDevice::host;
    }

    std::optional<RawTensorMap> ScheduledBackendSession::place_inputs(const RawTensorMap& inputs) const
    {
        if (scheduler_ == nullptr)
        {
            return inputs;
        }

        RawTensorMap placed;
        placed.reserve(inputs.size());
        const auto required = native_input_memory();
        for (const auto& input : inputs)
        {
            auto tensor = scheduler_->place_tensor(input, required);
            if (!tensor.has_value())
            {
                return std::nullopt;
            }
            placed.push_back(std::move(*tensor));
        }
        if (required == MemoryDevice::host && !scheduler_->wait())
        {
            return std::nullopt;
        }
        return placed;
    }

    RawTensorMap ScheduledBackendSession::materialize_outputs(RawTensorMap outputs) const
    {
        if (scheduler_ == nullptr)
        {
            return outputs;
        }
        if (native_input_memory() == MemoryDevice::cuda && !scheduler_->wait())
        {
            return {};
        }

        RawTensorMap host_outputs;
        host_outputs.reserve(outputs.size());
        for (auto& output : outputs)
        {
            if (output.memory_device == MemoryDevice::host)
            {
                host_outputs.push_back(std::move(output));
                continue;
            }
            auto host_output = scheduler_->place_tensor(output, MemoryDevice::host);
            if (!host_output.has_value())
            {
                return {};
            }
            host_outputs.push_back(std::move(*host_output));
        }
        return host_outputs;
    }

    RawTensorMap ScheduledBackendSession::run(const RawTensorMap& inputs) const
    {
        if (inner_ == nullptr)
        {
            return {};
        }
        auto placed = place_inputs(inputs);
        if (!placed.has_value())
        {
            return {};
        }
        return materialize_outputs(inner_->run(*placed));
    }

    bool ScheduledBackendSession::supports_async() const
    {
        return inner_ != nullptr && inner_->supports_async();
    }

    BackendFuture ScheduledBackendSession::run_async(const RawTensorMap& inputs) const
    {
        if (inner_ == nullptr)
        {
            return make_ready_backend_future({});
        }
        auto placed = place_inputs(inputs);
        if (!placed.has_value())
        {
            return make_ready_backend_future({});
        }

        auto inner_future = inner_->run_async(*placed);
        auto inner        = inner_;
        auto scheduler    = scheduler_;
        auto placed_keep  = std::make_shared<RawTensorMap>(std::move(*placed));
        auto future       = std::async(
                                std::launch::async,
                                [inner = std::move(inner), scheduler = std::move(scheduler), inner_future = std::move(inner_future), placed_keep]() mutable
                                {
                              static_cast<void>(placed_keep);
                              auto outputs = inner_future.get();
                              if (scheduler == nullptr)
                              {
                                  return outputs;
                              }
                              if (inner != nullptr && inner->native_input_memory() == MemoryDevice::cuda && !scheduler->wait())
                              {
                                  return RawTensorMap{};
                              }

                              RawTensorMap host_outputs;
                              host_outputs.reserve(outputs.size());
                              for (auto& output : outputs)
                              {
                                  if (output.memory_device == MemoryDevice::host)
                                  {
                                      host_outputs.push_back(std::move(output));
                                      continue;
                                  }
                                  auto host_output = scheduler->place_tensor(output, MemoryDevice::host);
                                  if (!host_output.has_value())
                                  {
                                      return RawTensorMap{};
                                  }
                                  host_outputs.push_back(std::move(*host_output));
                              }
                              return host_outputs;
                                })
                                .share();
        return BackendFuture{std::move(future)};
    }

    std::shared_ptr<IBackendSession> wrap_scheduled_backend(
        std::unique_ptr<IBackendSession>  inner,
        std::shared_ptr<SchedulerRuntime> scheduler)
    {
        if (inner == nullptr)
        {
            return nullptr;
        }
        return std::make_shared<ScheduledBackendSession>(std::shared_ptr<IBackendSession>(std::move(inner)), std::move(scheduler));
    }

}  // namespace cvkit::infer::detail
