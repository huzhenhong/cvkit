#pragma once

// 背景模型能力节点与调度入口。
//
// cvkit 通过 classicdet 的 C 接口 dlopen 对应后端库。
// 调度层负责放置内存、提供 stream、按需等待和显式搬运。
// 能力节点只处理已经放到 native_memory 上的图像，并输出同位置的 mask。

#include "cvkit/infer/capability.h"
#include "cvkit/infer/infer_export.h"
#include "cvkit/infer/model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace cvkit::infer
{

    enum class BK_INFER_EXPORT BackgroundModelBackend : std::uint8_t
    {
        cpu_st,
        cpu_mt,
        cuda,
    };

    struct BK_INFER_EXPORT BackgroundModelSpec
    {
        BackgroundModelBackend backend{BackgroundModelBackend::cpu_mt};
        std::string            library_dir{};
        int                    img_width{0};
        int                    img_height{0};
        int                    out_width{0};
        int                    out_height{0};
        int                    device_id{0};
        bool                   host_output{true};
    };

    [[nodiscard]] BK_INFER_EXPORT std::unique_ptr<ICapability> create_background_model_capability(
        const BackgroundModelSpec& spec);

    class BK_INFER_EXPORT CapabilitySession
    {
      public:
        CapabilitySession();
        ~CapabilitySession();

        CapabilitySession(CapabilitySession&&) noexcept;
        CapabilitySession& operator=(CapabilitySession&&) noexcept;

        CapabilitySession(const CapabilitySession&)                                                 = delete;
        CapabilitySession&                                      operator=(const CapabilitySession&) = delete;

        [[nodiscard]] static std::unique_ptr<CapabilitySession> Create(
            std::unique_ptr<ICapability> capability,
            bool                         host_output = true);

        [[nodiscard]] bool             reset(const TaskInput& input, TaskOutput& output);

        [[nodiscard]] bool             run(const TaskInput& input, TaskOutput& output);

        [[nodiscard]] GraphInfo        graph_info() const;

        [[nodiscard]] std::string_view last_error() const;

      private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    [[nodiscard]] BK_INFER_EXPORT std::unique_ptr<CapabilitySession> create_background_model_session(
        const BackgroundModelSpec& spec);

}  // namespace cvkit::infer
