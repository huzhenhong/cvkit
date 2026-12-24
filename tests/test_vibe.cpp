#include <catch2/catch_test_macros.hpp>

#include "background_model/background_model.h"
#include "cvkit/core/types.h"
#include "cvkit/media/source.h"

#if defined(CVKIT_WITH_VIBE_CUDA)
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
#ifndef CVKIT_VIBE_LIB_DIR
    #define CVKIT_VIBE_LIB_DIR "."
#endif

#ifndef CVKIT_VIBE_HOST_ARCH
    #define CVKIT_VIBE_HOST_ARCH "arm"
#endif

#ifndef CVKIT_VIBE_VIDEO
    #define CVKIT_VIBE_VIDEO ""
#endif

    struct LoadedBackend
    {
        void* handle = nullptr;
        vibe::BackgroundModel* (*create)(const vibe::BackgroundModelConfig*) = nullptr;
        void (*destroy)(vibe::BackgroundModel*) = nullptr;
    };

    std::string vibe_lib_dir()
    {
        if (const char* env = std::getenv("VIBE_LIB_DIR"))
        {
            if (env[0] != '\0')
            {
                return env;
            }
        }
        return CVKIT_VIBE_LIB_DIR;
    }

    const char* vibe_lib_name(vibe::Backend backend)
    {
        switch (backend)
        {
        case vibe::Backend::CpuSt:
            return "libvibe_" CVKIT_VIBE_HOST_ARCH "_st.so";
        case vibe::Backend::CpuMt:
            return "libvibe_" CVKIT_VIBE_HOST_ARCH "_mt.so";
        case vibe::Backend::Cuda:
            return "libvibe_cuda.so";
        }
        return nullptr;
    }

    LoadedBackend load_backend(vibe::Backend backend)
    {
        const char* name = vibe_lib_name(backend);
        REQUIRE(name != nullptr);
        const std::string path = vibe_lib_dir() + "/" + name;
        void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        REQUIRE(handle != nullptr);

        LoadedBackend lib;
        lib.handle = handle;
        lib.create = reinterpret_cast<vibe::BackgroundModel* (*)(const vibe::BackgroundModelConfig*)>(
            dlsym(handle, "vibe_create"));
        lib.destroy = reinterpret_cast<void (*)(vibe::BackgroundModel*)>(dlsym(handle, "vibe_destroy"));
        REQUIRE(lib.create != nullptr);
        REQUIRE(lib.destroy != nullptr);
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
        LoadedBackend lib{};
        vibe::BackgroundModel* model{nullptr};
        vibe::BackgroundModelConfig cfg{};
#if defined(CVKIT_WITH_VIBE_CUDA)
        cudaStream_t stream{nullptr};
        unsigned char* pinned_src{nullptr};
        unsigned char* device_src{nullptr};
        unsigned char* pinned_fg{nullptr};
        std::size_t src_bytes{0};
#endif
        std::size_t fg_bytes{0};

        Session() = default;
        Session(const Session&) = delete;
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
            lib = other.lib;
            model = other.model;
            cfg = other.cfg;
            fg_bytes = other.fg_bytes;
#if defined(CVKIT_WITH_VIBE_CUDA)
            stream = other.stream;
            pinned_src = other.pinned_src;
            device_src = other.device_src;
            pinned_fg = other.pinned_fg;
            src_bytes = other.src_bytes;
            other.stream = nullptr;
            other.pinned_src = nullptr;
            other.device_src = nullptr;
            other.pinned_fg = nullptr;
#endif
            other.lib = {};
            other.model = nullptr;
            return *this;
        }

        ~Session()
        {
#if defined(CVKIT_WITH_VIBE_CUDA)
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

    Session make_session(vibe::Backend backend, int width, int height, int device_id)
    {
        Session session;
        session.cfg = vibe::BackgroundModelConfig::Default(width, height);
        session.cfg.backend = backend;
        session.cfg.device_id = device_id;
        session.lib = load_backend(backend);
        session.model = session.lib.create(&session.cfg);
        REQUIRE(session.model != nullptr);
        session.fg_bytes = static_cast<std::size_t>(session.model->OutWidth()) *
                           static_cast<std::size_t>(session.model->OutHeight());
        if (backend == vibe::Backend::Cuda)
        {
#if defined(CVKIT_WITH_VIBE_CUDA)
            session.src_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
            REQUIRE(cudaStreamCreateWithFlags(&session.stream, cudaStreamNonBlocking) == cudaSuccess);
            REQUIRE(cudaMallocHost(&session.pinned_src, session.src_bytes) == cudaSuccess);
            REQUIRE(cudaMalloc(&session.device_src, session.src_bytes) == cudaSuccess);
            REQUIRE(cudaMallocHost(&session.pinned_fg, session.fg_bytes) == cudaSuccess);
#else
            FAIL("CUDA vibe path is not enabled in this build");
#endif
        }
        return session;
    }

    const unsigned char* run_frame(Session& session, const unsigned char* host_bgr, bool reset)
    {
        if (session.cfg.backend != vibe::Backend::Cuda)
        {
            vibe::ImageView image;
            image.data = host_bgr;
            image.width = session.cfg.img_width;
            image.height = session.cfg.img_height;
            image.format = vibe::PixelFormat::BGR;
            image.memory = vibe::Memory::Host;
            vibe::ExecContext ctx;
            ctx.memory = vibe::Memory::Host;
            if (reset)
            {
                REQUIRE(session.model->Reset(image, ctx));
            }
            else
            {
                REQUIRE(session.model->Update(image, ctx));
            }
            return session.model->Foreground().data;
        }

#if defined(CVKIT_WITH_VIBE_CUDA)
        std::memcpy(session.pinned_src, host_bgr, session.src_bytes);
        REQUIRE(cudaMemcpyAsync(session.device_src, session.pinned_src, session.src_bytes, cudaMemcpyHostToDevice, session.stream) ==
                cudaSuccess);

        vibe::ImageView image;
        image.data = session.device_src;
        image.width = session.cfg.img_width;
        image.height = session.cfg.img_height;
        image.format = vibe::PixelFormat::BGR;
        image.memory = vibe::Memory::Cuda;
        vibe::ExecContext ctx;
        ctx.memory = vibe::Memory::Cuda;
        ctx.queue = session.stream;
        if (reset)
        {
            REQUIRE(session.model->Reset(image, ctx));
        }
        else
        {
            REQUIRE(session.model->Update(image, ctx));
        }

        const vibe::ImageView fg = session.model->Foreground();
        REQUIRE(cudaMemcpyAsync(session.pinned_fg, fg.data, session.fg_bytes, cudaMemcpyDeviceToHost, session.stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(session.stream) == cudaSuccess);
        return session.pinned_fg;
#else
        (void)host_bgr;
        (void)reset;
        FAIL("CUDA vibe path is not enabled in this build");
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
        if (const char* env = std::getenv("CVKIT_VIBE_VIDEO"))
        {
            if (env[0] != '\0')
            {
                return env;
            }
        }
        return CVKIT_VIBE_VIDEO;
    }

    std::vector<std::vector<unsigned char>> read_frames(const std::string& video, int frames, int* width, int* height)
    {
        cvkit::media::SourceOptions options{};
        options.uri = video;
        options.backend = cvkit::media::ReaderBackend::opencv;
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
                *width = frame.desc.width;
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
        vibe::Backend backend,
        const std::vector<std::vector<unsigned char>>& frames,
        int width,
        int height)
    {
        Session session = make_session(backend, width, height, 0);
        const unsigned char* fg = run_frame(session, frames.front().data(), true);
        for (std::size_t i = 1; i < frames.size(); ++i)
        {
            fg = run_frame(session, frames[i].data(), false);
        }
        return std::vector<unsigned char>(fg, fg + session.fg_bytes);
    }
}  // namespace

TEST_CASE("cvkit source frames match across vibe st mt and cuda libraries")
{
    const auto video = video_path();
    if (video.empty() || !std::filesystem::exists(video))
    {
        SKIP("vibe integration video is not present");
    }

    constexpr int k_frames = 8;
    int width = 0;
    int height = 0;
    const auto frames = read_frames(video, k_frames, &width, &height);
    REQUIRE(static_cast<int>(frames.size()) == k_frames);

    const auto cpu_st = run_backend(vibe::Backend::CpuSt, frames, width, height);
    const auto cpu_mt = run_backend(vibe::Backend::CpuMt, frames, width, height);
    REQUIRE(cpu_st.size() == cpu_mt.size());
    CHECK(diff_count(cpu_st, cpu_mt) == 0);
    INFO("cpu_st foreground " << foreground_count(cpu_st) << " / " << cpu_st.size());
    INFO("cpu_mt foreground " << foreground_count(cpu_mt) << " / " << cpu_mt.size());

#if defined(CVKIT_WITH_VIBE_CUDA)
    const auto cuda = run_backend(vibe::Backend::Cuda, frames, width, height);
    REQUIRE(cpu_st.size() == cuda.size());
    CHECK(diff_count(cpu_st, cuda) == 0);
    INFO("cuda foreground " << foreground_count(cuda) << " / " << cuda.size());
#endif
}
