#pragma once

#include "../backend_session.h"

#include <memory>

namespace cvkit::infer::detail
{

    class OvSession final : public IBackendSession
    {
      public:
        OvSession();
        ~OvSession() override;

        OvSession(OvSession&&) noexcept;
        OvSession& operator=(OvSession&&) noexcept;

        OvSession(const OvSession&)                   = delete;
        OvSession&        operator=(const OvSession&) = delete;

        bool              load(const ModelSpec& spec) override;
        bool              ready() const override;
        Backend           backend() const override;
        const TensorInfo* input_info(std::size_t index = 0) const override;
        const TensorInfo* output_info(std::size_t index = 0) const override;
        RawTensorMap      run(const RawTensorMap& inputs) const override;
        MemoryDevice      native_input_memory() const override;

      private:
        class Impl;
        std::shared_ptr<Impl> impl_;
    };

}  // namespace cvkit::infer::detail
