#include <catch2/catch_test_macros.hpp>

#include "cvkit/core/types.h"
#include "cvkit/infer/background_model.h"
#include "cvkit/media/source.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>

#ifndef CVKIT_CLASSICDET_LIB_DIR
    #define CVKIT_CLASSICDET_LIB_DIR "."
#endif

#ifndef CVKIT_CLASSICDET_VIDEO
    #define CVKIT_CLASSICDET_VIDEO ""
#endif

#ifndef CVKIT_CLASSICDET_SESSION_BACKEND
    #define CVKIT_CLASSICDET_SESSION_BACKEND cvkit::infer::BackgroundModelBackend::cpu_mt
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
}  // namespace

#if defined(CVKIT_CLASSICDET_SESSION_CUDA)
TEST_CASE("cvkit cuda background model session consumes host bgr frames")
#else
TEST_CASE("cvkit mt background model session consumes host bgr frames")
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

    cvkit::infer::BackgroundModelSpec spec{};
    spec.backend     = CVKIT_CLASSICDET_SESSION_BACKEND;
    spec.library_dir = library_dir();
    spec.img_width   = first.desc.width;
    spec.img_height  = first.desc.height;
    spec.host_output = true;

    auto session = cvkit::infer::create_background_model_session(spec);
    REQUIRE(session != nullptr);
    REQUIRE(session->graph_info().nodes.size() == 1);

    cvkit::infer::TaskInput input{};
    input.add("image", cvkit::infer::ImageValue{first});
    cvkit::infer::TaskOutput output{};
    REQUIRE(session->reset(input, output));

    int                ran = 1;
    cvkit::core::Frame frame{};
    while (ran < k_frames && source.read(frame))
    {
        REQUIRE(frame.desc.format == cvkit::core::PixelFormat::bgr8);
        input = cvkit::infer::TaskInput{};
        input.add("image", cvkit::infer::ImageValue{frame});
        REQUIRE(session->run(input, output));
        ++ran;
    }
    REQUIRE(ran == k_frames);

    const auto* mask = output.find<cvkit::infer::MaskValue>("mask");
    REQUIRE(mask != nullptr);
    REQUIRE(mask->is_placed());
    REQUIRE(mask->is_host_accessible());

    std::size_t on = 0;
    for (unsigned char value : mask->frame.data)
    {
        on += value == 255;
    }
    INFO("cvkit classicdet foreground " << on << " / " << mask->frame.data.size() << " after " << ran << " frames "
                                        << mask->frame.desc.width << "x" << mask->frame.desc.height);
}
