#pragma once

#include "cvkit/core/exec.h"
#include "cvkit/infer/model.h"
#include "cvkit/infer/task_io.h"

#include "backends/backend_session.h"

#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace cvkit::infer::detail
{

    class SchedulerRuntime
    {
      public:
        SchedulerRuntime();
        ~SchedulerRuntime();

        SchedulerRuntime(const SchedulerRuntime&)                                  = delete;
        SchedulerRuntime&                       operator=(const SchedulerRuntime&) = delete;

        [[nodiscard]] bool                      ensure_ready(int device_index);
        [[nodiscard]] bool                      wait();
        [[nodiscard]] void*                     queue() const;
        [[nodiscard]] cvkit::core::ExecContext  exec_context(cvkit::core::MemoryDevice memory, int device_index) const;

        [[nodiscard]] std::optional<ImageValue> place_image(
            const ImageValue& image,
            MemoryDevice      required,
            std::string*      error_message = nullptr);
        [[nodiscard]] std::optional<TensorValue> place_tensor(
            const TensorValue& tensor,
            MemoryDevice       required,
            std::string*       error_message = nullptr);
        [[nodiscard]] std::optional<TaskInput> place_task_input(
            const TaskInput& input,
            MemoryDevice     required_image_memory,
            std::string*     error_message = nullptr);

        [[nodiscard]] MemoryDevice required_image_memory(
            TaskKind         task,
            Backend          backend,
            const DeviceRef& device,
            const TaskInput& input) const;

      private:
        mutable std::mutex mutex_{};
        int                device_index_{0};
#if defined(CVKIT_WITH_CUDA_RUNTIME)
        void* stream_{nullptr};
#endif
    };

    class ScheduledBackendSession final : public IBackendSession
    {
      public:
        ScheduledBackendSession(
            std::shared_ptr<IBackendSession>  inner,
            std::shared_ptr<SchedulerRuntime> scheduler);

        bool              load(const ModelSpec& spec) override;
        bool              ready() const override;
        Backend           backend() const override;
        const TensorInfo* input_info(std::size_t index = 0) const override;
        const TensorInfo* output_info(std::size_t index = 0) const override;
        RawTensorMap      run(const RawTensorMap& inputs) const override;
        bool              supports_async() const override;
        BackendFuture     run_async(const RawTensorMap& inputs) const override;
        void              set_execution_queue(void* queue) override;
        MemoryDevice      native_input_memory() const override;

      private:
        [[nodiscard]] std::optional<RawTensorMap> place_inputs(const RawTensorMap& inputs) const;
        [[nodiscard]] RawTensorMap                materialize_outputs(RawTensorMap outputs) const;

        std::shared_ptr<IBackendSession>          inner_{};
        std::shared_ptr<SchedulerRuntime>         scheduler_{};
    };

    [[nodiscard]] std::shared_ptr<IBackendSession> wrap_scheduled_backend(
        std::unique_ptr<IBackendSession>  inner,
        std::shared_ptr<SchedulerRuntime> scheduler);

}  // namespace cvkit::infer::detail
