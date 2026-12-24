#include <catch2/catch_test_macros.hpp>

#include "api/background_model.h"
#include "api/classicdet.h"
#include "cvkit/core/types.h"
#include "cvkit/media/source.h"

#if defined(CVKIT_WITH_CLASSICDET_CUDA)
    #include <cuda_runtime.h>
#endif

#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace
{
#ifndef CVKIT_CLASSICDET_LIB_DIR
    #define CVKIT_CLASSICDET_LIB_DIR "."
#endif

#ifndef CVKIT_CLASSICDET_HOST_ARCH
    #define CVKIT_CLASSICDET_HOST_ARCH "arm"
#endif

#ifndef CVKIT_CLASSICDET_VIDEO
    #define CVKIT_CLASSICDET_VIDEO ""
#endif

    struct LoadedBackend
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

    classicdet_config to_c_config(const classicdet::BackgroundModelConfig& cfg)
    {
        classicdet_config out{};
        out.backend          = static_cast<int>(cfg.backend);
        out.device_id        = cfg.device_id;
        out.num_threads      = cfg.num_threads;
        out.img_width        = cfg.img_width;
        out.img_height       = cfg.img_height;
        out.out_width        = cfg.out_width;
        out.out_height       = cfg.out_height;
        out.in_format        = static_cast<int>(cfg.in_format);
        out.neighbourhood    = cfg.neighbourhood;
        out.num_samples      = cfg.num_samples;
        out.min_matchs       = cfg.min_matchs;
        out.radius           = cfg.radius;
        out.random_range     = cfg.random_range;
        out.open_kernel      = cfg.open_kernel;
        out.open_iterations  = cfg.open_iterations;
        out.close_kernel     = cfg.close_kernel;
        out.close_iterations = cfg.close_iterations;
        return out;
    }

    std::string classicdet_lib_dir()
    {
        if (const char* env = std::getenv("CLASSICDET_LIB_DIR"))
        {
            if (env[0] != '\0')
            {
                return env;
            }
        }
        return CVKIT_CLASSICDET_LIB_DIR;
    }

    const char* classicdet_lib_name(classicdet::Backend backend)
    {
        switch (backend)
        {
            case classicdet::Backend::CpuSt:
                return "libclassicdet_" CVKIT_CLASSICDET_HOST_ARCH "_st.so";
            case classicdet::Backend::CpuMt:
                return "libclassicdet_" CVKIT_CLASSICDET_HOST_ARCH "_mt.so";
            case classicdet::Backend::Cuda:
                return "libclassicdet_cuda.so";
        }
        return nullptr;
    }

    LoadedBackend load_backend(classicdet::Backend backend)
    {
        const char* name = classicdet_lib_name(backend);
        REQUIRE(name != nullptr);
        const std::string path   = classicdet_lib_dir() + "/" + name;
        void*             handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        REQUIRE(handle != nullptr);

        LoadedBackend lib;
        lib.handle     = handle;
        lib.create     = reinterpret_cast<void* (*)(const classicdet_config*)>(dlsym(handle, "classicdet_model_create"));
        lib.destroy    = reinterpret_cast<void (*)(void*)>(dlsym(handle, "classicdet_model_destroy"));
        lib.reset      = reinterpret_cast<int (*)(void*, const classicdet_image*, void*)>(dlsym(handle, "classicdet_model_reset"));
        lib.update     = reinterpret_cast<int (*)(void*, const classicdet_image*, void*)>(dlsym(handle, "classicdet_model_update"));
        lib.foreground = reinterpret_cast<const unsigned char* (*)(void*)>(dlsym(handle, "classicdet_model_foreground"));
        lib.out_width  = reinterpret_cast<int (*)(void*)>(dlsym(handle, "classicdet_model_out_width"));
        lib.out_height = reinterpret_cast<int (*)(void*)>(dlsym(handle, "classicdet_model_out_height"));
        REQUIRE(lib.create != nullptr);
        REQUIRE(lib.destroy != nullptr);
        REQUIRE(lib.reset != nullptr);
        REQUIRE(lib.update != nullptr);
        REQUIRE(lib.foreground != nullptr);
        REQUIRE(lib.out_width != nullptr);
        REQUIRE(lib.out_height != nullptr);
        return lib;
    }

    void unload_backend(LoadedBackend& lib)
    {
        if (lib.handle != nullptr)
        {
            dlclose(lib.handle);
        }
        lib = LoadedBackend{};
    }

    struct Session
    {
        LoadedBackend                     lib{};
        void*                             model{nullptr};
        classicdet::BackgroundModelConfig cfg{};
#if defined(CVKIT_WITH_CLASSICDET_CUDA)
        cudaStream_t   stream{nullptr};
        unsigned char* pinned_src{nullptr};
        unsigned char* device_src{nullptr};
        unsigned char* pinned_fg{nullptr};
        std::size_t    src_bytes{0};
#endif
        std::size_t fg_bytes{0};

        Session()                          = default;
        Session(const Session&)            = delete;
        Session& operator=(const Session&) = delete;
        Session(Session&& other) noexcept
        {
            *this = static_cast<Session&&>(other);
        }
        Session& operator=(Session&& other) noexcept
        {
            if (this == &other)
            {
                return *this;
            }
            lib      = other.lib;
            model    = other.model;
            cfg      = other.cfg;
            fg_bytes = other.fg_bytes;
#if defined(CVKIT_WITH_CLASSICDET_CUDA)
            stream           = other.stream;
            pinned_src       = other.pinned_src;
            device_src       = other.device_src;
            pinned_fg        = other.pinned_fg;
            src_bytes        = other.src_bytes;
            other.stream     = nullptr;
            other.pinned_src = nullptr;
            other.device_src = nullptr;
            other.pinned_fg  = nullptr;
#endif
            other.lib   = {};
            other.model = nullptr;
            return *this;
        }

        ~Session()
        {
#if defined(CVKIT_WITH_CLASSICDET_CUDA)
            if (stream != nullptr)
            {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
            if (device_src != nullptr)
            {
                cudaFree(device_src);
            }
            if (pinned_src != nullptr)
            {
                cudaFreeHost(pinned_src);
            }
            if (pinned_fg != nullptr)
            {
                cudaFreeHost(pinned_fg);
            }
#endif
            if (model != nullptr)
            {
                lib.destroy(model);
            }
            unload_backend(lib);
        }
    };

    Session make_session(classicdet::Backend backend, int width, int height, int device_id)
    {
        Session session;
        session.cfg                   = classicdet::BackgroundModelConfig::Default(width, height);
        session.cfg.backend           = backend;
        session.cfg.device_id         = device_id;
        session.lib                   = load_backend(backend);
        const classicdet_config c_cfg = to_c_config(session.cfg);
        session.model                 = session.lib.create(&c_cfg);
        REQUIRE(session.model != nullptr);
        session.fg_bytes = static_cast<std::size_t>(session.lib.out_width(session.model)) *
                           static_cast<std::size_t>(session.lib.out_height(session.model));
        if (backend == classicdet::Backend::Cuda)
        {
#if defined(CVKIT_WITH_CLASSICDET_CUDA)
            session.src_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
            REQUIRE(cudaStreamCreateWithFlags(&session.stream, cudaStreamNonBlocking) == cudaSuccess);
            REQUIRE(cudaMallocHost(&session.pinned_src, session.src_bytes) == cudaSuccess);
            REQUIRE(cudaMalloc(&session.device_src, session.src_bytes) == cudaSuccess);
            REQUIRE(cudaMallocHost(&session.pinned_fg, session.fg_bytes) == cudaSuccess);
#else
            FAIL("CUDA classicdet path is not enabled in this build");
#endif
        }
        return session;
    }

    const unsigned char* run_frame(Session& session, const unsigned char* host_bgr, bool reset)
    {
        if (session.cfg.backend != classicdet::Backend::Cuda)
        {
            classicdet_image image{};
            image.data   = host_bgr;
            image.width  = session.cfg.img_width;
            image.height = session.cfg.img_height;
            image.format = CLASSICDET_FORMAT_BGR;
            image.memory = CLASSICDET_MEMORY_HOST;
            if (reset)
            {
                REQUIRE(session.lib.reset(session.model, &image, nullptr) != 0);
            }
            else
            {
                REQUIRE(session.lib.update(session.model, &image, nullptr) != 0);
            }
            return session.lib.foreground(session.model);
        }

#if defined(CVKIT_WITH_CLASSICDET_CUDA)
        std::memcpy(session.pinned_src, host_bgr, session.src_bytes);
        REQUIRE(cudaMemcpyAsync(session.device_src, session.pinned_src, session.src_bytes, cudaMemcpyHostToDevice, session.stream) ==
                cudaSuccess);

        classicdet_image image{};
        image.data   = session.device_src;
        image.width  = session.cfg.img_width;
        image.height = session.cfg.img_height;
        image.format = CLASSICDET_FORMAT_BGR;
        image.memory = CLASSICDET_MEMORY_CUDA;
        if (reset)
        {
            REQUIRE(session.lib.reset(session.model, &image, session.stream) != 0);
        }
        else
        {
            REQUIRE(session.lib.update(session.model, &image, session.stream) != 0);
        }

        const unsigned char* fg = session.lib.foreground(session.model);
        REQUIRE(cudaMemcpyAsync(session.pinned_fg, fg, session.fg_bytes, cudaMemcpyDeviceToHost, session.stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(session.stream) == cudaSuccess);
        return session.pinned_fg;
#else
        (void)host_bgr;
        (void)reset;
        FAIL("CUDA classicdet path is not enabled in this build");
        return nullptr;
#endif
    }

    std::size_t diff_count(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b)
    {
        std::size_t diff = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            diff += a[i] != b[i];
        }
        return diff;
    }

    std::size_t foreground_count(const std::vector<unsigned char>& mask)
    {
        std::size_t count = 0;
        for (unsigned char value : mask)
        {
            count += value == 255;
        }
        return count;
    }

    std::string video_path()
    {
        if (const char* env = std::getenv("CVKIT_CLASSICDET_VIDEO"))
        {
            if (env[0] != '\0')
            {
                return env;
            }
        }
        return CVKIT_CLASSICDET_VIDEO;
    }

    std::vector<std::vector<unsigned char>> read_frames(const std::string& video, int frames, int* width, int* height)
    {
        cvkit::media::SourceOptions options{};
        options.uri           = video;
        options.backend       = cvkit::media::ReaderBackend::opencv;
        options.output_memory = cvkit::media::SourceMemory::host;

        cvkit::media::Source source;
        REQUIRE(source.open(std::move(options)));

        std::vector<std::vector<unsigned char>> out;
        for (int i = 0; i < frames; ++i)
        {
            cvkit::core::Frame frame{};
            REQUIRE(source.read(frame));
            REQUIRE(frame.desc.format == cvkit::core::PixelFormat::bgr8);
            REQUIRE(frame.desc.channels == 3);
            REQUIRE(frame.desc.width > 0);
            REQUIRE(frame.desc.height > 0);
            if (i == 0)
            {
                *width  = frame.desc.width;
                *height = frame.desc.height;
            }
            else
            {
                REQUIRE(frame.desc.width == *width);
                REQUIRE(frame.desc.height == *height);
            }
            out.push_back(std::move(frame.data));
        }
        return out;
    }

    std::vector<unsigned char> run_backend(
        classicdet::Backend                            backend,
        const std::vector<std::vector<unsigned char>>& frames,
        int                                            width,
        int                                            height)
    {
        Session              session = make_session(backend, width, height, 0);
        const unsigned char* fg      = run_frame(session, frames.front().data(), true);
        for (std::size_t i = 1; i < frames.size(); ++i)
        {
            fg = run_frame(session, frames[i].data(), false);
        }
        return std::vector<unsigned char>(fg, fg + session.fg_bytes);
    }
}  // namespace

TEST_CASE("cvkit source frames match across classicdet st mt and cuda libraries")
{
    const auto video = video_path();
    if (video.empty() || !std::filesystem::exists(video))
    {
        SKIP("classicdet integration video is not present");
    }

    constexpr int k_frames = 8;
    int           width    = 0;
    int           height   = 0;
    const auto    frames   = read_frames(video, k_frames, &width, &height);
    REQUIRE(static_cast<int>(frames.size()) == k_frames);

    const auto cpu_st = run_backend(classicdet::Backend::CpuSt, frames, width, height);
    const auto cpu_mt = run_backend(classicdet::Backend::CpuMt, frames, width, height);
    REQUIRE(cpu_st.size() == cpu_mt.size());
    CHECK(diff_count(cpu_st, cpu_mt) == 0);
    INFO("cpu_st foreground " << foreground_count(cpu_st) << " / " << cpu_st.size());
    INFO("cpu_mt foreground " << foreground_count(cpu_mt) << " / " << cpu_mt.size());

#if defined(CVKIT_WITH_CLASSICDET_CUDA)
    const auto cuda = run_backend(classicdet::Backend::Cuda, frames, width, height);
    REQUIRE(cpu_st.size() == cuda.size());
    CHECK(diff_count(cpu_st, cuda) == 0);
    INFO("cuda foreground " << foreground_count(cuda) << " / " << cuda.size());
#endif
}
