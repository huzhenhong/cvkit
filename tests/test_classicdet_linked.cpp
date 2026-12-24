#include <catch2/catch_test_macros.hpp>

#include "api/background_model.h"
#include "cvkit/core/types.h"
#include "cvkit/media/source.h"

#if defined(CVKIT_CLASSICDET_LINKED_CUDA)
    #include <cuda_runtime.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>

#ifndef CVKIT_CLASSICDET_LINKED_BACKEND
    #define CVKIT_CLASSICDET_LINKED_BACKEND classicdet::Backend::CpuMt
#endif

#ifndef CVKIT_CLASSICDET_VIDEO
    #define CVKIT_CLASSICDET_VIDEO ""
#endif

namespace
{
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
}  // namespace

#if defined(CVKIT_CLASSICDET_LINKED_CUDA)
TEST_CASE("linked cuda classicdet library consumes cvkit source host bgr frames")
#else
TEST_CASE("linked mt classicdet library consumes cvkit source host bgr frames")
#endif
{
    const auto video = video_path();
    if (video.empty() || !std::filesystem::exists(video))
    {
        SKIP("classicdet integration video is not present");
    }

    constexpr int               k_frames = 8;

    cvkit::media::SourceOptions options{};
    options.uri           = video;
    options.backend       = cvkit::media::ReaderBackend::opencv;
    options.output_memory = cvkit::media::SourceMemory::host;

    cvkit::media::Source source;
    REQUIRE(source.open(std::move(options)));

    cvkit::core::Frame first{};
    REQUIRE(source.read(first));
    REQUIRE(first.desc.format == cvkit::core::PixelFormat::bgr8);
    REQUIRE(first.desc.channels == 3);

    classicdet::BackgroundModelConfig cfg = classicdet::BackgroundModelConfig::Default(first.desc.width, first.desc.height);
    cfg.backend                           = CVKIT_CLASSICDET_LINKED_BACKEND;
    auto model                            = classicdet::BackgroundModel::Create(cfg);
    REQUIRE(model);
    REQUIRE(model->BackendKind() == CVKIT_CLASSICDET_LINKED_BACKEND);

    const int  out_w    = model->OutWidth();
    const int  out_h    = model->OutHeight();
    const auto fg_bytes = static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h);

#if defined(CVKIT_CLASSICDET_LINKED_CUDA)
    const auto     src_bytes  = static_cast<std::size_t>(cfg.img_width) * static_cast<std::size_t>(cfg.img_height) * 3;
    cudaStream_t   stream     = nullptr;
    unsigned char* pinned_src = nullptr;
    unsigned char* device_src = nullptr;
    unsigned char* pinned_fg  = nullptr;
    REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    REQUIRE(cudaMallocHost(&pinned_src, src_bytes) == cudaSuccess);
    REQUIRE(cudaMalloc(&device_src, src_bytes) == cudaSuccess);
    REQUIRE(cudaMallocHost(&pinned_fg, fg_bytes) == cudaSuccess);
#endif

    auto run = [&](const cvkit::core::Frame& frame, bool reset) -> const unsigned char*
    {
#if defined(CVKIT_CLASSICDET_LINKED_CUDA)
        std::memcpy(pinned_src, frame.data.data(), src_bytes);
        REQUIRE(cudaMemcpyAsync(device_src, pinned_src, src_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        classicdet::ImageView image;
        image.data   = device_src;
        image.width  = cfg.img_width;
        image.height = cfg.img_height;
        image.format = classicdet::PixelFormat::BGR;
        image.memory = classicdet::Memory::Cuda;
        classicdet::ExecContext ctx;
        ctx.memory = classicdet::Memory::Cuda;
        ctx.queue  = stream;
        if (reset)
        {
            REQUIRE(model->Reset(image, ctx));
        }
        else
        {
            REQUIRE(model->Update(image, ctx));
        }
        const classicdet::ImageView fg = model->Foreground();
        REQUIRE(cudaMemcpyAsync(pinned_fg, fg.data, fg_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        return pinned_fg;
#else
        classicdet::ImageView image;
        image.data   = frame.data.data();
        image.width  = cfg.img_width;
        image.height = cfg.img_height;
        image.format = classicdet::PixelFormat::BGR;
        image.memory = classicdet::Memory::Host;
        classicdet::ExecContext ctx;
        ctx.memory = classicdet::Memory::Host;
        if (reset)
        {
            REQUIRE(model->Reset(image, ctx));
        }
        else
        {
            REQUIRE(model->Update(image, ctx));
        }
        return model->Foreground().data;
#endif
    };

    const unsigned char* fg  = run(first, true);
    int                  ran = 1;
    cvkit::core::Frame   frame{};
    while (ran < k_frames && source.read(frame))
    {
        REQUIRE(frame.desc.format == cvkit::core::PixelFormat::bgr8);
        fg = run(frame, false);
        ++ran;
    }
    REQUIRE(ran == k_frames);
    REQUIRE(fg != nullptr);

    std::size_t on = 0;
    for (std::size_t i = 0; i < fg_bytes; ++i)
    {
        on += fg[i] == 255;
    }
    INFO("linked classicdet foreground " << on << " / " << fg_bytes << " after " << ran << " frames " << out_w << "x" << out_h);

#if defined(CVKIT_CLASSICDET_LINKED_CUDA)
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    cudaFree(device_src);
    cudaFreeHost(pinned_src);
    cudaFreeHost(pinned_fg);
#endif
}
