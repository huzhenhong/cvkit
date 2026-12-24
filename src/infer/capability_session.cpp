#include "cvkit/infer/background_model.h"

#include "cvkit/core/transfer.h"
#include "graph/graph.h"

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(CVKIT_WITH_CUDA_RUNTIME)
    #include <cuda_runtime_api.h>
#endif

namespace cvkit::infer
{

    class CapabilitySession::Impl
    {
      public:
        std::unique_ptr<ICapability> capability{};
        bool                         host_output{true};
        std::string                  last_error{};
        detail::TaskGraph            graph{};
        bool                         reset_next{false};

#if defined(CVKIT_WITH_CUDA_RUNTIME)
        cudaStream_t   stream{nullptr};
        unsigned char* pinned_src{nullptr};
        unsigned char* device_src{nullptr};
        unsigned char* pinned_fg{nullptr};
        std::size_t    src_bytes{0};
        std::size_t    fg_bytes{0};
#endif

        void set_error(std::string message)
        {
            last_error = std::move(message);
        }

        bool ensure_cuda_resources(const ImageValue& image, const cvkit::core::CapabilityDesc& desc)
        {
            if (desc.native_memory != cvkit::core::MemoryDevice::cuda)
            {
                return true;
            }
#if !defined(CVKIT_WITH_CUDA_RUNTIME)
            static_cast<void>(image);
            set_error("cuda runtime is not available in this build");
            return false;
#else
            if (cudaSetDevice(desc.device_index) != cudaSuccess)
            {
                set_error("failed to set cuda device");
                return false;
            }
            if (stream == nullptr && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            {
                set_error("failed to create cuda stream");
                return false;
            }

            const auto bytes = image.required_byte_size();
            if (bytes == 0U)
            {
                set_error("input image has an empty byte size");
                return false;
            }
            if (src_bytes != bytes)
            {
                release_src();
                if (cudaMallocHost(reinterpret_cast<void**>(&pinned_src), bytes) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void**>(&device_src), bytes) != cudaSuccess)
                {
                    set_error("failed to allocate cuda staging buffers");
                    return false;
                }
                src_bytes = bytes;
            }
            return true;
#endif
        }

        bool place_image(const ImageValue& input, cvkit::core::MemoryDevice required, ImageValue& placed)
        {
            const auto from = to_core_memory(input.memory_device);
            const auto kind = cvkit::core::required_transfer(from, required);
            if (kind == cvkit::core::TransferKind::none)
            {
                if (!image_placed_for(input, required))
                {
                    set_error("input image is not placed for the capability native memory");
                    return false;
                }
                placed = input;
                return true;
            }
            if (kind == cvkit::core::TransferKind::unsupported)
            {
                set_error("required image transfer is unsupported");
                return false;
            }
            if (kind == cvkit::core::TransferKind::cuda_to_host)
            {
                set_error("cuda to host input transfer is not used by the background model path");
                return false;
            }

#if !defined(CVKIT_WITH_CUDA_RUNTIME)
            set_error("cuda runtime is not available for host to cuda transfer");
            return false;
#else
            if (!input.has_valid_host_layout() || !input.is_packed())
            {
                set_error("host input image must be packed and host accessible");
                return false;
            }
            const auto bytes = input.required_byte_size();
            std::memcpy(pinned_src, input.pixel_data(), bytes);
            if (cudaMemcpyAsync(device_src, pinned_src, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            {
                set_error("failed to copy host image to cuda");
                return false;
            }

            placed                  = input;
            placed.memory_device    = MemoryDevice::cuda;
            placed.device           = DeviceRef{DeviceKind::cuda, capability->desc().device_index};
            placed.storage          = StorageKind::external_view;
            placed.external_data    = device_src;
            placed.storage_bytes    = bytes;
            placed.row_stride_bytes = input.effective_row_stride_bytes();
            placed.frame.data.clear();
            placed.storage_owner.reset();
            return placed.is_placed();
#endif
        }

        bool materialize_mask(TaskOutput& output)
        {
            auto* mask = const_cast<MaskValue*>(output.find<MaskValue>("mask"));
            if (mask == nullptr || !mask->is_placed())
            {
                set_error("capability did not produce a placed mask");
                return false;
            }
            if (!host_output || mask->is_host_accessible())
            {
                return true;
            }

#if !defined(CVKIT_WITH_CUDA_RUNTIME)
            set_error("cuda runtime is not available for mask download");
            return false;
#else
            const auto bytes = mask->storage_bytes;
            if (fg_bytes != bytes)
            {
                if (pinned_fg != nullptr)
                {
                    cudaFreeHost(pinned_fg);
                    pinned_fg = nullptr;
                }
                if (cudaMallocHost(reinterpret_cast<void**>(&pinned_fg), bytes) != cudaSuccess)
                {
                    set_error("failed to allocate pinned mask buffer");
                    return false;
                }
                fg_bytes = bytes;
            }
            if (cudaMemcpyAsync(pinned_fg, mask->external_data, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            {
                set_error("failed to copy cuda mask to host");
                return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess)
            {
                set_error("failed to wait for cuda mask download");
                return false;
            }

            MaskValue host_mask     = *mask;
            host_mask.memory_device = MemoryDevice::host;
            host_mask.device        = DeviceRef{DeviceKind::cpu, 0};
            host_mask.storage       = StorageKind::owned;
            host_mask.external_data = nullptr;
            host_mask.storage_bytes = 0;
            host_mask.storage_owner.reset();
            host_mask.frame.data.assign(pinned_fg, pinned_fg + bytes);
            output = TaskOutput{};
            output.add("mask", std::move(host_mask));
            return true;
#endif
        }

        bool execute(const TaskInput& input, TaskOutput& output, bool reset)
        {
            last_error.clear();
            if (capability == nullptr)
            {
                set_error("capability session is empty");
                return false;
            }

            const auto* image = input.find<ImageValue>("image");
            if (image == nullptr)
            {
                set_error("task input is missing image");
                return false;
            }

            const auto desc = capability->desc();
            if (!ensure_cuda_resources(*image, desc))
            {
                return false;
            }

            ImageValue placed{};
            if (!place_image(*image, desc.native_memory, placed))
            {
                return false;
            }

            TaskInput placed_input{};
            placed_input.add("image", placed);

            cvkit::core::ExecContext ctx{};
            ctx.memory       = desc.native_memory;
            ctx.device_index = desc.device_index;
#if defined(CVKIT_WITH_CUDA_RUNTIME)
            ctx.queue = desc.native_memory == cvkit::core::MemoryDevice::cuda ? static_cast<void*>(stream) : nullptr;
#endif
            if (!ctx.valid())
            {
                set_error("execution context is invalid");
                return false;
            }

            const bool ok = reset ? capability->reset(placed_input, output, ctx) : capability->run(placed_input, output, ctx);
            if (!ok)
            {
                set_error("capability execution failed");
                return false;
            }

#if defined(CVKIT_WITH_CUDA_RUNTIME)
            if (desc.native_memory == cvkit::core::MemoryDevice::cuda && cudaStreamSynchronize(stream) != cudaSuccess)
            {
                set_error("failed to wait for capability cuda work");
                return false;
            }
#endif
            return materialize_mask(output);
        }

        void release_src()
        {
#if defined(CVKIT_WITH_CUDA_RUNTIME)
            if (device_src != nullptr)
            {
                cudaFree(device_src);
                device_src = nullptr;
            }
            if (pinned_src != nullptr)
            {
                cudaFreeHost(pinned_src);
                pinned_src = nullptr;
            }
            src_bytes = 0;
#endif
        }

        void release()
        {
#if defined(CVKIT_WITH_CUDA_RUNTIME)
            if (stream != nullptr)
            {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
                stream = nullptr;
            }
            release_src();
            if (pinned_fg != nullptr)
            {
                cudaFreeHost(pinned_fg);
                pinned_fg = nullptr;
            }
            fg_bytes = 0;
#endif
        }

        class BackgroundModelNode final : public detail::INode
        {
          public:
            explicit BackgroundModelNode(Impl* session)
                : session_(session)
            {
            }

            std::string_view name() const override
            {
                return "background_model";
            }

            std::vector<std::string> consumes() const override
            {
                return {"image"};
            }

            std::vector<std::string> produces() const override
            {
                return {"mask"};
            }

            detail::Packet process(detail::Packet packet) const override
            {
                if (session_->execute(packet.input, packet.output, session_->reset_next))
                {
                    session_->reset_next = false;
                }
                return packet;
            }

          private:
            Impl* session_{nullptr};
        };
    };

    CapabilitySession::CapabilitySession()
        : impl_(std::make_unique<Impl>())
    {
    }

    CapabilitySession::~CapabilitySession()
    {
        if (impl_ != nullptr)
        {
            impl_->release();
        }
    }

    CapabilitySession::CapabilitySession(CapabilitySession&&) noexcept                            = default;
    CapabilitySession&                 CapabilitySession::operator=(CapabilitySession&&) noexcept = default;

    std::unique_ptr<CapabilitySession> CapabilitySession::Create(
        std::unique_ptr<ICapability> capability,
        bool                         host_output)
    {
        if (capability == nullptr)
        {
            return nullptr;
        }
        auto session                = std::make_unique<CapabilitySession>();
        session->impl_->capability  = std::move(capability);
        session->impl_->host_output = host_output;
        session->impl_->graph.add_node(std::make_shared<Impl::BackgroundModelNode>(session->impl_.get()));
        return session;
    }

    bool CapabilitySession::reset(const TaskInput& input, TaskOutput& output)
    {
        impl_->reset_next = true;
        return run(input, output);
    }

    bool CapabilitySession::run(const TaskInput& input, TaskOutput& output)
    {
        detail::Packet packet{};
        packet.input  = input;
        packet.output = output;
        packet        = impl_->graph.run_sync(std::move(packet));
        output        = std::move(packet.output);
        return impl_->last_error.empty() && output.find<MaskValue>("mask") != nullptr;
    }

    GraphInfo CapabilitySession::graph_info() const
    {
        GraphInfo info{};
        for (const auto& node : impl_->graph.metadata())
        {
            info.nodes.push_back(GraphNodeInfo{node.name, node.depends_on, node.consumes, node.produces});
        }
        const auto boundary   = impl_->graph.boundary();
        info.boundary.inputs  = boundary.inputs;
        info.boundary.outputs = boundary.outputs;
        return info;
    }

    std::string_view CapabilitySession::last_error() const
    {
        return impl_->last_error;
    }

    std::unique_ptr<CapabilitySession> create_background_model_session(const BackgroundModelSpec& spec)
    {
        auto capability = create_background_model_capability(spec);
        return CapabilitySession::Create(std::move(capability), spec.host_output);
    }

}  // namespace cvkit::infer
