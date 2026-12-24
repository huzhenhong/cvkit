find_package(Catch2 REQUIRED)
include(Catch)

add_executable(cvkit_test_core
    test_core.cpp
)

target_link_libraries(cvkit_test_core
    PRIVATE
        cvkit::core
        Catch2::Catch2WithMain
)

target_compile_features(cvkit_test_core PRIVATE cxx_std_17)
set_target_properties(cvkit_test_core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
)
catch_discover_tests(cvkit_test_core)

add_executable(cvkit_test_media
    test_media.cpp
)

target_link_libraries(cvkit_test_media
    PRIVATE
        cvkit::media
        Catch2::Catch2WithMain
)

target_compile_features(cvkit_test_media PRIVATE cxx_std_17)
set_target_properties(cvkit_test_media PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
)
catch_discover_tests(cvkit_test_media)

add_executable(cvkit_test_media_infer
    test_media_infer.cpp
)

target_link_libraries(cvkit_test_media_infer
    PRIVATE
        cvkit::media
        cvkit::infer
        Catch2::Catch2WithMain
)

if(CVKIT_ENABLE_CUDA_LANGUAGE)
    target_compile_definitions(cvkit_test_media_infer PRIVATE CVKIT_WITH_CUDA_PREPROCESS_KERNEL=1)
endif()

target_compile_features(cvkit_test_media_infer PRIVATE cxx_std_17)
set_target_properties(cvkit_test_media_infer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
)
catch_discover_tests(cvkit_test_media_infer)

add_executable(cvkit_test_infer
    test_infer.cpp
)

target_link_libraries(cvkit_test_infer
    PRIVATE
        cvkit::infer
        opencv_imgcodecs
        Catch2::Catch2WithMain
)

if(TARGET CUDA::cudart)
    target_compile_definitions(cvkit_test_infer PRIVATE CVKIT_WITH_CUDA_RUNTIME=1)
    target_link_libraries(cvkit_test_infer PRIVATE CUDA::cudart)
endif()

if(CVKIT_ENABLE_CUDA_LANGUAGE)
    target_compile_definitions(cvkit_test_infer PRIVATE CVKIT_WITH_CUDA_PREPROCESS_KERNEL=1)
endif()

if(CVKIT_ENABLE_TENSORRT)
    target_compile_definitions(cvkit_test_infer PRIVATE CVKIT_WITH_TENSORRT=1)
endif()

target_compile_features(cvkit_test_infer PRIVATE cxx_std_17)
set_target_properties(cvkit_test_infer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
)
catch_discover_tests(cvkit_test_infer)

# vibe 算法库集成：cvkit Source 读帧，调度层放置内存后调用当前仓库编出的 .so。
# 对比 st/mt/cuda 时同一进程 dlopen 三份库；业务链接只链其中一份，走 C++ Create。
set(CVKIT_VIBE_ROOT "${CMAKE_SOURCE_DIR}/../vibe" CACHE PATH "vibe source root for background-model integration tests")
set(CVKIT_VIBE_LIB_DIR "${CVKIT_VIBE_ROOT}/build/lib" CACHE PATH "directory containing libvibe_*.so")
set(CVKIT_VIBE_VIDEO "${CVKIT_VIBE_ROOT}/assets/mouse_1080p_22s.mp4" CACHE FILEPATH "video used by vibe integration tests")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(CVKIT_VIBE_HOST_ARCH arm)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
    set(CVKIT_VIBE_HOST_ARCH x86)
else()
    set(CVKIT_VIBE_HOST_ARCH "")
endif()

set(_cvkit_vibe_header "${CVKIT_VIBE_ROOT}/include/background_model/background_model.h")
set(_cvkit_vibe_st "${CVKIT_VIBE_LIB_DIR}/libvibe_${CVKIT_VIBE_HOST_ARCH}_st.so")
set(_cvkit_vibe_mt "${CVKIT_VIBE_LIB_DIR}/libvibe_${CVKIT_VIBE_HOST_ARCH}_mt.so")
set(_cvkit_vibe_cuda "${CVKIT_VIBE_LIB_DIR}/libvibe_cuda.so")

if(CVKIT_VIBE_HOST_ARCH AND EXISTS "${_cvkit_vibe_header}" AND EXISTS "${_cvkit_vibe_st}" AND EXISTS "${_cvkit_vibe_mt}")
    add_library(cvkit_vibe_mt SHARED IMPORTED)
    set_target_properties(cvkit_vibe_mt PROPERTIES
        IMPORTED_LOCATION "${_cvkit_vibe_mt}"
        INTERFACE_INCLUDE_DIRECTORIES "${CVKIT_VIBE_ROOT}/include"
    )

    set(_cvkit_vibe_with_cuda OFF)
    if(EXISTS "${_cvkit_vibe_cuda}" AND TARGET CUDA::cudart)
        set(_cvkit_vibe_with_cuda ON)
        add_library(cvkit_vibe_cuda SHARED IMPORTED)
        set_target_properties(cvkit_vibe_cuda PROPERTIES
            IMPORTED_LOCATION "${_cvkit_vibe_cuda}"
            INTERFACE_INCLUDE_DIRECTORIES "${CVKIT_VIBE_ROOT}/include"
        )
    endif()

    add_executable(cvkit_test_vibe
        test_vibe.cpp
    )
    target_include_directories(cvkit_test_vibe PRIVATE "${CVKIT_VIBE_ROOT}/include")
    target_link_libraries(cvkit_test_vibe
        PRIVATE
            cvkit::media
            Catch2::Catch2WithMain
            ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(cvkit_test_vibe PRIVATE
        CVKIT_VIBE_LIB_DIR="${CVKIT_VIBE_LIB_DIR}"
        CVKIT_VIBE_HOST_ARCH="${CVKIT_VIBE_HOST_ARCH}"
        CVKIT_VIBE_VIDEO="${CVKIT_VIBE_VIDEO}"
    )
    if(_cvkit_vibe_with_cuda)
        target_compile_definitions(cvkit_test_vibe PRIVATE CVKIT_WITH_VIBE_CUDA=1)
        target_link_libraries(cvkit_test_vibe PRIVATE CUDA::cudart)
    endif()
    target_compile_features(cvkit_test_vibe PRIVATE cxx_std_17)
    set_target_properties(cvkit_test_vibe PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
        BUILD_RPATH "${CVKIT_VIBE_LIB_DIR}"
    )
    catch_discover_tests(cvkit_test_vibe)

    add_executable(cvkit_test_vibe_mt
        test_vibe_linked.cpp
    )
    target_link_libraries(cvkit_test_vibe_mt
        PRIVATE
            cvkit::media
            cvkit_vibe_mt
            Catch2::Catch2WithMain
    )
    target_compile_definitions(cvkit_test_vibe_mt PRIVATE
        CVKIT_VIBE_LINKED_BACKEND=vibe::Backend::CpuMt
        CVKIT_VIBE_VIDEO="${CVKIT_VIBE_VIDEO}"
    )
    target_compile_features(cvkit_test_vibe_mt PRIVATE cxx_std_17)
    set_target_properties(cvkit_test_vibe_mt PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
        BUILD_RPATH "${CVKIT_VIBE_LIB_DIR}"
    )
    catch_discover_tests(cvkit_test_vibe_mt)

    if(_cvkit_vibe_with_cuda)
        add_executable(cvkit_test_vibe_cuda
            test_vibe_linked.cpp
        )
        target_link_libraries(cvkit_test_vibe_cuda
            PRIVATE
                cvkit::media
                cvkit_vibe_cuda
                Catch2::Catch2WithMain
                CUDA::cudart
        )
        target_compile_definitions(cvkit_test_vibe_cuda PRIVATE
            CVKIT_VIBE_LINKED_CUDA=1
            CVKIT_VIBE_LINKED_BACKEND=vibe::Backend::Cuda
            CVKIT_VIBE_VIDEO="${CVKIT_VIBE_VIDEO}"
        )
        target_compile_features(cvkit_test_vibe_cuda PRIVATE cxx_std_17)
        set_target_properties(cvkit_test_vibe_cuda PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
            BUILD_RPATH "${CVKIT_VIBE_LIB_DIR}"
        )
        catch_discover_tests(cvkit_test_vibe_cuda)
    endif()

    message(STATUS "vibe integration tests: ${CVKIT_VIBE_LIB_DIR}")
else()
    message(STATUS "vibe integration tests skipped: missing ${CVKIT_VIBE_ROOT} libraries")
endif()

