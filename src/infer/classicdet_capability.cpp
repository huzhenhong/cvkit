#include "cvkit/infer/background_model.h"

#include <dlfcn.h>

#include <string>
#include <utility>

#if defined(CVKIT_WITH_CLASSICDET)
    #include "api/classicdet.h"
#endif

namespace cvkit::infer
{

    namespace
    {

#if defined(CVKIT_WITH_CLASSICDET)

        const char* host_arch()
        {
    #if defined(__aarch64__) || defined(__arm64__)
            return "arm";
    #elif defined(__x86_64__) || defined(_M_X64)
            return "x86";
    #else
            return "";
    #endif
        }

        std::string library_name(BackgroundModelBackend backend)
        {
            switch (backend)
            {
                case BackgroundModelBackend::cpu_st:
                    return std::string("libclassicdet_") + host_arch() + "_st.so";
                case BackgroundModelBackend::cpu_mt:
                    return std::string("libclassicdet_") + host_arch() + "_mt.so";
                case BackgroundModelBackend::cuda:
                    return "libclassicdet_cuda.so";
            }
            return {};
        }

        int classicdet_backend(BackgroundModelBackend backend)
        {
            switch (backend)
            {
                case BackgroundModelBackend::cpu_st:
                    return CLASSICDET_BACKEND_CPU_ST;
                case BackgroundModelBackend::cpu_mt:
                    return CLASSICDET_BACKEND_CPU_MT;
                case BackgroundModelBackend::cuda:
                    return CLASSICDET_BACKEND_CUDA;
            }
            return CLASSICDET_BACKEND_CPU_MT;
        }

        cvkit::core::MemoryDevice native_memory_for(BackgroundModelBackend backend)
        {
            return backend == BackgroundModelBackend::cuda ? cvkit::core::MemoryDevice::cuda : cvkit::core::MemoryDevice::host;
        }

        struct ClassicdetApi
        {
            void* handle                                         = nullptr;
            void* (*create)(const classicdet_config*)            = nullptr;
            void (*destroy)(void*)                               = nullptr;
            int (*reset)(void*, const classicdet_image*, void*)  = nullptr;
            int (*update)(void*, const classicdet_image*, void*) = nullptr;
            const unsigned char* (*foreground)(void*)            = nullptr;
            int (*out_width)(void*)                              = nullptr;
            int (*out_height)(void*)                             = nullptr;
        };

        bool load_api(ClassicdetApi& api, const std::string& path)
        {
            api.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (api.handle == nullptr)
            {
                return false;
            }
            api.create     = reinterpret_cast<void* (*)(const classicdet_config*)>(dlsym(api.handle, "classicdet_model_create"));
            api.destroy    = reinterpret_cast<void (*)(void*)>(dlsym(api.handle, "classicdet_model_destroy"));
            api.reset      = reinterpret_cast<int (*)(void*, const classicdet_image*, void*)>(dlsym(api.handle, "classicdet_model_reset"));
            api.update     = reinterpret_cast<int (*)(void*, const classicdet_image*, void*)>(dlsym(api.handle, "classicdet_model_update"));
            api.foreground = reinterpret_cast<const unsigned char* (*)(void*)>(dlsym(api.handle, "classicdet_model_foreground"));
            api.out_width  = reinterpret_cast<int (*)(void*)>(dlsym(api.handle, "classicdet_model_out_width"));
            api.out_height = reinterpret_cast<int (*)(void*)>(dlsym(api.handle, "classicdet_model_out_height"));
            return api.create != nullptr && api.destroy != nullptr && api.reset != nullptr && api.update != nullptr &&
                   api.foreground != nullptr && api.out_width != nullptr && api.out_height != nullptr;
        }

        bool to_classicdet_image(const ImageValue& image, classicdet_image& out)
        {
            if (!image.is_placed() || !image.is_packed())
            {
                return false;
            }
            if (image.frame.desc.format != cvkit::core::PixelFormat::bgr8 &&
                image.frame.desc.format != cvkit::core::PixelFormat::rgb8)
            {
                return false;
            }
            const auto* pixels = static_cast<const unsigned char*>(image.pixel_data());
            if (pixels == nullptr)
            {
                return false;
            }
            out.data   = pixels;
            out.width  = image.frame.desc.width;
            out.height = image.frame.desc.height;
            out.format = image.frame.desc.format == cvkit::core::PixelFormat::rgb8 ? CLASSICDET_FORMAT_RGB : CLASSICDET_FORMAT_BGR;
            out.memory = image.memory_device == MemoryDevice::cuda ? CLASSICDET_MEMORY_CUDA : CLASSICDET_MEMORY_HOST;
            return true;
        }

        class ClassicdetCapability final : public ICapability
        {
          public:
            ClassicdetCapability(BackgroundModelSpec spec, ClassicdetApi api, void* model)
                : spec_(std::move(spec))
                , api_(api)
                , model_(model)
            {
                desc_.name          = "background_model";
                desc_.kind          = cvkit::core::CapabilityKind::background_model;
                desc_.native_memory = native_memory_for(spec_.backend);
                desc_.device_index  = spec_.device_id;
                desc_.inputs.push_back(cvkit::core::CapabilityPort{"image", "image", false});
                desc_.outputs.push_back(cvkit::core::CapabilityPort{"mask", "mask", false});
            }

            ~ClassicdetCapability() override
            {
                if (model_ != nullptr)
                {
                    api_.destroy(model_);
                    model_ = nullptr;
                }
                if (api_.handle != nullptr)
                {
                    dlclose(api_.handle);
                    api_.handle = nullptr;
                }
            }

            cvkit::core::CapabilityDesc desc() const override
            {
                return desc_;
            }

            bool reset(const TaskInput& input, TaskOutput& output, cvkit::core::ExecContext& ctx) override
            {
                return invoke(input, output, ctx, true);
            }

            bool run(const TaskInput& input, TaskOutput& output, cvkit::core::ExecContext& ctx) override
            {
                return invoke(input, output, ctx, false);
            }

          private:
            bool invoke(const TaskInput& input, TaskOutput& output, cvkit::core::ExecContext& ctx, bool reset)
            {
                if (!ctx.valid() || ctx.memory != desc_.native_memory)
                {
                    return false;
                }
                const auto* image = input.find<ImageValue>("image");
                if (image == nullptr || !image_placed_for(*image, desc_.native_memory))
                {
                    return false;
                }

                classicdet_image c_image{};
                if (!to_classicdet_image(*image, c_image))
                {
                    return false;
                }

                const int ok = reset ? api_.reset(model_, &c_image, ctx.queue) : api_.update(model_, &c_image, ctx.queue);
                if (ok == 0)
                {
                    return false;
                }

                const unsigned char* fg    = api_.foreground(model_);
                const int            out_w = api_.out_width(model_);
                const int            out_h = api_.out_height(model_);
                if (fg == nullptr || out_w <= 0 || out_h <= 0)
                {
                    return false;
                }

                MaskValue mask{};
                mask.frame.desc.width    = out_w;
                mask.frame.desc.height   = out_h;
                mask.frame.desc.channels = 1;
                mask.frame.desc.format   = cvkit::core::PixelFormat::unknown;
                mask.frame.pts           = image->frame.pts;
                mask.frame.source        = image->frame.source;
                mask.device              = DeviceRef{
                    desc_.native_memory == cvkit::core::MemoryDevice::cuda ? DeviceKind::cuda : DeviceKind::cpu,
                    desc_.device_index};
                if (desc_.native_memory == cvkit::core::MemoryDevice::host)
                {
                    mask.memory_device = MemoryDevice::host;
                    mask.storage       = StorageKind::owned;
                    mask.frame.data.assign(fg, fg + static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h));
                }
                else
                {
                    mask.memory_device    = MemoryDevice::cuda;
                    mask.storage          = StorageKind::external_view;
                    mask.external_data    = fg;
                    mask.storage_bytes    = static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h);
                    mask.row_stride_bytes = static_cast<std::size_t>(out_w);
                }
                output = TaskOutput{};
                output.add("mask", std::move(mask));
                return mask_ok(output);
            }

            static bool mask_ok(const TaskOutput& output)
            {
                const auto* mask = output.find<MaskValue>("mask");
                return mask != nullptr && mask->is_placed();
            }

            BackgroundModelSpec         spec_{};
            ClassicdetApi               api_{};
            void*                       model_{nullptr};
            cvkit::core::CapabilityDesc desc_{};
        };

#endif

    }  // namespace

    std::unique_ptr<ICapability> create_background_model_capability(const BackgroundModelSpec& spec)
    {
#if !defined(CVKIT_WITH_CLASSICDET)
        static_cast<void>(spec);
        return nullptr;
#else
        if (spec.img_width <= 0 || spec.img_height <= 0 || spec.library_dir.empty() || host_arch()[0] == '\0')
        {
            return nullptr;
        }
        if (spec.backend == BackgroundModelBackend::cuda)
        {
    #if !defined(CVKIT_WITH_CUDA_RUNTIME)
            return nullptr;
    #endif
        }

        ClassicdetApi api{};
        const auto    path = spec.library_dir + "/" + library_name(spec.backend);
        if (!load_api(api, path))
        {
            if (api.handle != nullptr)
            {
                dlclose(api.handle);
            }
            return nullptr;
        }

        classicdet_config cfg{};
        cfg.backend          = classicdet_backend(spec.backend);
        cfg.device_id        = spec.device_id;
        cfg.num_threads      = 0;
        cfg.img_width        = spec.img_width;
        cfg.img_height       = spec.img_height;
        cfg.out_width        = spec.out_width > 0 ? spec.out_width : spec.img_width;
        cfg.out_height       = spec.out_height > 0 ? spec.out_height : spec.img_height;
        cfg.in_format        = CLASSICDET_FORMAT_BGR;
        cfg.neighbourhood    = 3;
        cfg.num_samples      = 20;
        cfg.min_matchs       = 2;
        cfg.radius           = 20;
        cfg.random_range     = 16;
        cfg.open_kernel      = 3;
        cfg.open_iterations  = 1;
        cfg.close_kernel     = 3;
        cfg.close_iterations = 1;

        void* model = api.create(&cfg);
        if (model == nullptr)
        {
            dlclose(api.handle);
            return nullptr;
        }
        return std::make_unique<ClassicdetCapability>(spec, api, model);
#endif
    }

}  // namespace cvkit::infer
