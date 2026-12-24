#include <catch2/catch_test_macros.hpp>

#include "cvkit/core/types.h"
#include "cvkit/infer/background_model.h"
#include "cvkit/media/source.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace
{
#ifndef CVKIT_CLASSICDET_LIB_DIR
    #define CVKIT_CLASSICDET_LIB_DIR "."
#endif

#ifndef CVKIT_CLASSICDET_VIDEO
    #define CVKIT_CLASSICDET_VIDEO ""
#endif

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

    std::string library_dir()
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

    std::vector<cvkit::core::Frame> read_frames(const std::string& video, int frames)
    {
        cvkit::media::SourceOptions options{};
        options.uri           = video;
        options.backend       = cvkit::media::ReaderBackend::opencv;
        options.output_memory = cvkit::media::SourceMemory::host;

        cvkit::media::Source source;
        REQUIRE(source.open(std::move(options)));

        std::vector<cvkit::core::Frame> out;
        for (int i = 0; i < frames; ++i)
        {
            cvkit::core::Frame frame{};
            REQUIRE(source.read(frame));
            REQUIRE(frame.desc.format == cvkit::core::PixelFormat::bgr8);
            REQUIRE(frame.desc.channels == 3);
            out.push_back(std::move(frame));
        }
        return out;
    }

    std::vector<unsigned char> run_backend(
        cvkit::infer::BackgroundModelBackend   backend,
        const std::vector<cvkit::core::Frame>& frames)
    {
        cvkit::infer::BackgroundModelSpec spec{};
        spec.backend     = backend;
        spec.library_dir = library_dir();
        spec.img_width   = frames.front().desc.width;
        spec.img_height  = frames.front().desc.height;
        spec.host_output = true;

        auto session = cvkit::infer::create_background_model_session(spec);
        REQUIRE(session != nullptr);

        const auto graph = session->graph_info();
        REQUIRE(graph.nodes.size() == 1);
        REQUIRE(graph.nodes.front().name == "background_model");
        REQUIRE(graph.nodes.front().consumes == std::vector<std::string>{"image"});
        REQUIRE(graph.nodes.front().produces == std::vector<std::string>{"mask"});

        std::vector<unsigned char> mask_bytes;
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
            cvkit::infer::TaskInput input{};
            input.add("image", cvkit::infer::ImageValue{frames[i]});
            cvkit::infer::TaskOutput output{};
            if (i == 0)
            {
                REQUIRE(session->reset(input, output));
            }
            else
            {
                REQUIRE(session->run(input, output));
            }
            const auto* mask = output.find<cvkit::infer::MaskValue>("mask");
            REQUIRE(mask != nullptr);
            REQUIRE(mask->is_placed());
            REQUIRE(mask->is_host_accessible());
            mask_bytes = mask->frame.data;
        }
        return mask_bytes;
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
}  // namespace

TEST_CASE("cvkit background model graph matches across classicdet st mt and cuda")
{
    const auto video = video_path();
    if (video.empty() || !std::filesystem::exists(video))
    {
        SKIP("classicdet integration video is not present");
    }

    constexpr int k_frames = 8;
    const auto    frames   = read_frames(video, k_frames);
    REQUIRE(static_cast<int>(frames.size()) == k_frames);

    const auto cpu_st = run_backend(cvkit::infer::BackgroundModelBackend::cpu_st, frames);
    const auto cpu_mt = run_backend(cvkit::infer::BackgroundModelBackend::cpu_mt, frames);
    REQUIRE(cpu_st.size() == cpu_mt.size());
    CHECK(diff_count(cpu_st, cpu_mt) == 0);
    INFO("cpu_st foreground " << foreground_count(cpu_st) << " / " << cpu_st.size());
    INFO("cpu_mt foreground " << foreground_count(cpu_mt) << " / " << cpu_mt.size());

#if defined(CVKIT_WITH_CLASSICDET_CUDA)
    const auto cuda = run_backend(cvkit::infer::BackgroundModelBackend::cuda, frames);
    REQUIRE(cpu_st.size() == cuda.size());
    CHECK(diff_count(cpu_st, cuda) == 0);
    INFO("cuda foreground " << foreground_count(cuda) << " / " << cuda.size());
#endif
}
