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

# classicdet 算法库集成：cvkit Source 读帧，调度层放置内存后调用当前仓库编出的 .so。
# 对比 st/mt/cuda 时同一进程 dlopen 三份库，走 C 接口；业务链接只链其中一份，走 C++ Create。
set(CVKIT_CLASSICDET_ROOT "${CMAKE_SOURCE_DIR}/../classicdet" CACHE PATH "classicdet source root for background-model integration tests")
set(CVKIT_CLASSICDET_LIB_DIR "${CVKIT_CLASSICDET_ROOT}/build/lib" CACHE PATH "directory containing libclassicdet_*.so")
set(CVKIT_CLASSICDET_VIDEO "${CVKIT_CLASSICDET_ROOT}/assets/mouse_1080p_22s.mp4" CACHE FILEPATH "video used by classicdet integration tests")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(CVKIT_CLASSICDET_HOST_ARCH arm)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
    set(CVKIT_CLASSICDET_HOST_ARCH x86)
else()
    set(CVKIT_CLASSICDET_HOST_ARCH "")
endif()

set(_cvkit_classicdet_header "${CVKIT_CLASSICDET_ROOT}/include/api/background_model.h")
set(_cvkit_classicdet_st "${CVKIT_CLASSICDET_LIB_DIR}/libclassicdet_${CVKIT_CLASSICDET_HOST_ARCH}_st.so")
set(_cvkit_classicdet_mt "${CVKIT_CLASSICDET_LIB_DIR}/libclassicdet_${CVKIT_CLASSICDET_HOST_ARCH}_mt.so")
set(_cvkit_classicdet_cuda "${CVKIT_CLASSICDET_LIB_DIR}/libclassicdet_cuda.so")

if(CVKIT_CLASSICDET_HOST_ARCH AND EXISTS "${_cvkit_classicdet_header}" AND EXISTS "${_cvkit_classicdet_st}" AND EXISTS "${_cvkit_classicdet_mt}")
    add_library(cvkit_classicdet_mt SHARED IMPORTED)
    set_target_properties(cvkit_classicdet_mt PROPERTIES
        IMPORTED_LOCATION "${_cvkit_classicdet_mt}"
        INTERFACE_INCLUDE_DIRECTORIES "${CVKIT_CLASSICDET_ROOT}/include"
    )

    set(_cvkit_classicdet_with_cuda OFF)
    if(EXISTS "${_cvkit_classicdet_cuda}" AND TARGET CUDA::cudart)
        set(_cvkit_classicdet_with_cuda ON)
        add_library(cvkit_classicdet_cuda SHARED IMPORTED)
        set_target_properties(cvkit_classicdet_cuda PROPERTIES
            IMPORTED_LOCATION "${_cvkit_classicdet_cuda}"
            INTERFACE_INCLUDE_DIRECTORIES "${CVKIT_CLASSICDET_ROOT}/include"
        )
    endif()

    add_executable(cvkit_test_classicdet
        test_classicdet.cpp
    )
    target_include_directories(cvkit_test_classicdet PRIVATE "${CVKIT_CLASSICDET_ROOT}/include")
    target_link_libraries(cvkit_test_classicdet
        PRIVATE
            cvkit::media
            Catch2::Catch2WithMain
            ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(cvkit_test_classicdet PRIVATE
        CVKIT_CLASSICDET_LIB_DIR="${CVKIT_CLASSICDET_LIB_DIR}"
        CVKIT_CLASSICDET_HOST_ARCH="${CVKIT_CLASSICDET_HOST_ARCH}"
        CVKIT_CLASSICDET_VIDEO="${CVKIT_CLASSICDET_VIDEO}"
    )
    if(_cvkit_classicdet_with_cuda)
        target_compile_definitions(cvkit_test_classicdet PRIVATE CVKIT_WITH_CLASSICDET_CUDA=1)
        target_link_libraries(cvkit_test_classicdet PRIVATE CUDA::cudart)
    endif()
    target_compile_features(cvkit_test_classicdet PRIVATE cxx_std_17)
    set_target_properties(cvkit_test_classicdet PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
        BUILD_RPATH "${CVKIT_CLASSICDET_LIB_DIR}"
    )
    catch_discover_tests(cvkit_test_classicdet)

    add_executable(cvkit_test_classicdet_mt
        test_classicdet_linked.cpp
    )
    target_link_libraries(cvkit_test_classicdet_mt
        PRIVATE
            cvkit::media
            cvkit_classicdet_mt
            Catch2::Catch2WithMain
    )
    target_compile_definitions(cvkit_test_classicdet_mt PRIVATE
        CVKIT_CLASSICDET_LINKED_BACKEND=classicdet::Backend::CpuMt
        CVKIT_CLASSICDET_VIDEO="${CVKIT_CLASSICDET_VIDEO}"
    )
    target_compile_features(cvkit_test_classicdet_mt PRIVATE cxx_std_17)
    set_target_properties(cvkit_test_classicdet_mt PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
        BUILD_RPATH "${CVKIT_CLASSICDET_LIB_DIR}"
    )
    catch_discover_tests(cvkit_test_classicdet_mt)

    if(_cvkit_classicdet_with_cuda)
        add_executable(cvkit_test_classicdet_cuda
            test_classicdet_linked.cpp
        )
        target_link_libraries(cvkit_test_classicdet_cuda
            PRIVATE
                cvkit::media
                cvkit_classicdet_cuda
                Catch2::Catch2WithMain
                CUDA::cudart
        )
        target_compile_definitions(cvkit_test_classicdet_cuda PRIVATE
            CVKIT_CLASSICDET_LINKED_CUDA=1
            CVKIT_CLASSICDET_LINKED_BACKEND=classicdet::Backend::Cuda
            CVKIT_CLASSICDET_VIDEO="${CVKIT_CLASSICDET_VIDEO}"
        )
        target_compile_features(cvkit_test_classicdet_cuda PRIVATE cxx_std_17)
        set_target_properties(cvkit_test_classicdet_cuda PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
            BUILD_RPATH "${CVKIT_CLASSICDET_LIB_DIR}"
        )
        catch_discover_tests(cvkit_test_classicdet_cuda)
    endif()

    message(STATUS "classicdet integration tests: ${CVKIT_CLASSICDET_LIB_DIR}")
else()
    message(STATUS "classicdet integration tests skipped: missing ${CVKIT_CLASSICDET_ROOT} libraries")
endif()

