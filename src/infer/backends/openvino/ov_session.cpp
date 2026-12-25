#include "ov_session.h"

#if defined(CVKIT_WITH_OPENVINO)
    #include <openvino/openvino.hpp>
#endif

#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cvkit::infer::detail
{

    class OvSession::Impl
    {
      public:
#if defined(CVKIT_WITH_OPENVINO)
        ov::Core                 core{};
        ov::CompiledModel        compiled{};
        mutable ov::InferRequest request{};
        mutable std::mutex       execution_mutex{};
        std::vector<std::string> input_names_{};
        std::vector<std::string> output_names_{};
        std::vector<TensorInfo>  input_infos_{};
        std::vector<TensorInfo>  output_infos_{};
#endif
        bool                       ready_{false};

        void                       reset();
        [[nodiscard]] bool         load(const ModelSpec& spec);
        [[nodiscard]] RawTensorMap run(const RawTensorMap& inputs) const;
    };

}  // namespace cvkit::infer::detail

namespace cvkit::infer::detail
{
#if defined(CVKIT_WITH_OPENVINO)
    namespace
    {

        [[nodiscard]] TensorDataType ov_data_type(const ov::element::Type& type)
        {
            if (type == ov::element::f32)
            {
                return TensorDataType::float32;
            }
            if (type == ov::element::f16)
            {
                return TensorDataType::float16;
            }
            if (type == ov::element::i32)
            {
                return TensorDataType::int32;
            }
            if (type == ov::element::i64)
            {
                return TensorDataType::int64;
            }
            if (type == ov::element::u8)
            {
                return TensorDataType::uint8;
            }
            if (type == ov::element::boolean)
            {
                return TensorDataType::boolean;
            }
            return TensorDataType::unknown;
        }

        [[nodiscard]] std::vector<std::int64_t> ov_shape(const ov::PartialShape& shape)
        {
            std::vector<std::int64_t> dims;
            if (!shape.rank().is_static())
            {
                return dims;
            }

            dims.reserve(static_cast<std::size_t>(shape.rank().get_length()));
            for (const auto& dim : shape)
            {
                dims.push_back(dim.is_static() ? dim.get_length() : -1);
            }
            return dims;
        }

        [[nodiscard]] std::string ov_port_name(const ov::Output<const ov::Node>& port)
        {
            const auto names = port.get_names();
            if (!names.empty())
            {
                return *names.begin();
            }
            return port.get_any_name();
        }

        [[nodiscard]] bool to_ov_shape(const std::vector<std::int64_t>& shape, ov::Shape& ov_dims)
        {
            ov_dims.clear();
            if (shape.empty())
            {
                return false;
            }

            ov_dims.reserve(shape.size());
            for (const auto dim : shape)
            {
                if (dim <= 0)
                {
                    return false;
                }
                ov_dims.push_back(static_cast<std::size_t>(dim));
            }
            return true;
        }

        [[nodiscard]] std::vector<std::int64_t> from_ov_shape(const ov::Shape& shape)
        {
            std::vector<std::int64_t> dims;
            dims.reserve(shape.size());
            for (const auto dim : shape)
            {
                dims.push_back(static_cast<std::int64_t>(dim));
            }
            return dims;
        }

    }  // namespace
#endif

    void OvSession::Impl::reset()
    {
        ready_ = false;
#if defined(CVKIT_WITH_OPENVINO)
        request  = ov::InferRequest{};
        compiled = ov::CompiledModel{};
        input_names_.clear();
        output_names_.clear();
        input_infos_.clear();
        output_infos_.clear();
#endif
    }

    bool OvSession::Impl::load(const ModelSpec& spec)
    {
        reset();
#if defined(CVKIT_WITH_OPENVINO)
        if (spec.model_path.empty() || !std::filesystem::exists(spec.model_path))
        {
            return false;
        }
        if (spec.device.kind != DeviceKind::cpu)
        {
            return false;
        }

        try
        {
            const auto model = core.read_model(spec.model_path);
            compiled         = core.compile_model(model, "CPU");
            request          = compiled.create_infer_request();

            const auto inputs = compiled.inputs();
            input_names_.reserve(inputs.size());
            input_infos_.reserve(inputs.size());
            for (const auto& port : inputs)
            {
                input_names_.push_back(ov_port_name(port));
                input_infos_.push_back(TensorInfo{
                    input_names_.back(),
                    ov_shape(port.get_partial_shape()),
                    ov_data_type(port.get_element_type()),
                    MemoryDevice::host});
            }

            const auto outputs = compiled.outputs();
            output_names_.reserve(outputs.size());
            output_infos_.reserve(outputs.size());
            for (const auto& port : outputs)
            {
                output_names_.push_back(ov_port_name(port));
                output_infos_.push_back(TensorInfo{
                    output_names_.back(),
                    ov_shape(port.get_partial_shape()),
                    ov_data_type(port.get_element_type()),
                    MemoryDevice::host});
            }

            ready_ = !input_infos_.empty() && !output_infos_.empty();
            return ready_;
        }
        catch (const ov::Exception&)
        {
            reset();
            return false;
        }
#else
        static_cast<void>(spec);
        return false;
#endif
    }

    RawTensorMap OvSession::Impl::run(const RawTensorMap& inputs) const
    {
        RawTensorMap outputs{};
#if defined(CVKIT_WITH_OPENVINO)
        if (!ready_ || inputs.empty() || input_names_.empty() || output_names_.empty())
        {
            return outputs;
        }

        try
        {
            const std::lock_guard<std::mutex> lock(execution_mutex);
            std::size_t                       bound_inputs = 0;
            for (std::size_t i = 0; i < inputs.size() && i < input_names_.size(); ++i)
            {
                const auto& input = inputs[i];
                if (!is_supported_backend_input_tensor(input) || input.data.empty())
                {
                    continue;
                }

                ov::Shape ov_dims;
                if (!to_ov_shape(input.shape, ov_dims))
                {
                    return {};
                }

                const auto expected = ov::shape_size(ov_dims);
                if (expected != input.data.size())
                {
                    return {};
                }

                ov::Tensor tensor(
                    ov::element::f32,
                    ov_dims,
                    const_cast<float*>(input.data.data()));
                request.set_tensor(input_names_[i], tensor);
                ++bound_inputs;
            }

            if (bound_inputs == 0)
            {
                return outputs;
            }

            request.infer();

            outputs.reserve(output_names_.size());
            for (const auto& name : output_names_)
            {
                const auto tensor    = request.get_tensor(name);
                const auto data_type = ov_data_type(tensor.get_element_type());
                if (!is_supported_backend_output_tensor_type(data_type))
                {
                    continue;
                }

                RawTensor output{};
                output.name          = name;
                output.shape         = from_ov_shape(tensor.get_shape());
                output.data_type     = data_type;
                output.memory_device = MemoryDevice::host;
                const auto* data     = tensor.data<float>();
                const auto  size     = tensor.get_size();
                if (data != nullptr && size > 0)
                {
                    output.data.assign(data, data + size);
                }
                outputs.push_back(std::move(output));
            }
        }
        catch (const ov::Exception&)
        {
            return {};
        }
#else
        static_cast<void>(inputs);
#endif
        return outputs;
    }

    OvSession::OvSession()
        : impl_(std::make_shared<Impl>())
    {
    }

    OvSession::~OvSession() = default;

    OvSession::OvSession(OvSession&&) noexcept            = default;
    OvSession& OvSession::operator=(OvSession&&) noexcept = default;

    bool       OvSession::load(const ModelSpec& spec)
    {
        return impl_ != nullptr && impl_->load(spec);
    }

    bool OvSession::ready() const
    {
        return impl_ != nullptr && impl_->ready_;
    }

    Backend OvSession::backend() const
    {
        return Backend::openvino;
    }

    const TensorInfo* OvSession::input_info(std::size_t index) const
    {
#if defined(CVKIT_WITH_OPENVINO)
        if (impl_ != nullptr && index < impl_->input_infos_.size())
        {
            return &impl_->input_infos_[index];
        }
#else
        static_cast<void>(index);
#endif
        return nullptr;
    }

    const TensorInfo* OvSession::output_info(std::size_t index) const
    {
#if defined(CVKIT_WITH_OPENVINO)
        if (impl_ != nullptr && index < impl_->output_infos_.size())
        {
            return &impl_->output_infos_[index];
        }
#else
        static_cast<void>(index);
#endif
        return nullptr;
    }

    RawTensorMap OvSession::run(const RawTensorMap& inputs) const
    {
        if (impl_ == nullptr)
        {
            return {};
        }
        return impl_->run(inputs);
    }

    MemoryDevice OvSession::native_input_memory() const
    {
        return MemoryDevice::host;
    }

}  // namespace cvkit::infer::detail
