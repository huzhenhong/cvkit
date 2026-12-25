include(GenerateExportHeader)

set(CVKIT_CLASSICDET_ROOT "${CMAKE_SOURCE_DIR}/../classicdet" CACHE PATH "classicdet source root for background-model capability")
set(_cvkit_classicdet_header "${CVKIT_CLASSICDET_ROOT}/include/api/classicdet.h")
set(CVKIT_WITH_CLASSICDET OFF)
if(EXISTS "${_cvkit_classicdet_header}")
    set(CVKIT_WITH_CLASSICDET ON)
endif()

add_library(cvkit_infer
    capability.cpp
    capability_session.cpp
    classicdet_capability.cpp
    executor.cpp
    graph/graph.cpp
    model.cpp
    session.cpp
    registry.cpp
    scheduler_runtime.cpp
    tile_runner.cpp
    backends/onnxruntime/ort_session.cpp
    backends/openvino/ov_session.cpp
    backends/tensorrt/trt_session.cpp
    tasks/classification/classification_pipeline.cpp
    tasks/detection/detection_pipeline.cpp
    tasks/detection/yolo/yolo_preprocess_cpu.cpp
    tasks/detection/yolo/yolo_preprocess_cuda.cpp
    tasks/detection/yolo/yolo_postprocess.cpp
    tasks/face_detection/face_detection_pipeline.cpp
    tasks/facemesh/facemesh_pipeline.cpp
    tasks/pose/pose_pipeline.cpp
    tasks/segmentation/segmentation_pipeline.cpp
    tasks/promptable_segmentation/promptable_segmentation_pipeline.cpp
    tasks/promptable_segmentation/promptable_preprocess_cuda.cpp
    utils/debug.cpp
    utils/image_preprocess.cpp
    utils/image_value_utils.cpp
    utils/labels.cpp
    utils/nms.cpp
    utils/bbox.cpp
    utils/opencv_utils.cpp
    utils/tensor_io.cpp
    utils/tensor_layout.cpp
    utils/tensor_value_utils.cpp
)

add_library(cvkit::infer ALIAS cvkit_infer)

generate_export_header(
    cvkit_infer
    EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/generated/cvkit/infer/infer_export.h
    EXPORT_MACRO_NAME BK_INFER_EXPORT
)

target_include_directories(cvkit_infer
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(cvkit_infer
    PUBLIC
        cvkit::core
        cvkit::image
        basekit::config
        basekit::log
    PRIVATE
        opencv_core
        opencv_imgproc
)

target_compile_features(cvkit_infer PUBLIC cxx_std_17)
target_link_libraries(cvkit_infer PRIVATE ${CMAKE_DL_LIBS})

if(CVKIT_WITH_CLASSICDET)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_CLASSICDET=1)
    target_include_directories(cvkit_infer PRIVATE "${CVKIT_CLASSICDET_ROOT}/include")
    message(STATUS "classicdet capability: ${CVKIT_CLASSICDET_ROOT}")
else()
    message(STATUS "classicdet capability skipped: missing ${_cvkit_classicdet_header}")
endif()

if(CVKIT_ENABLE_ONNXRUNTIME)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_ONNXRUNTIME=1)
    target_link_libraries(cvkit_infer PRIVATE onnxruntime::onnxruntime)
endif()

if(TARGET CUDA::cudart)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_CUDA_RUNTIME=1)
    target_link_libraries(cvkit_infer PRIVATE CUDA::cudart)
endif()

if(CVKIT_ENABLE_CUDA_LANGUAGE)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_CUDA_PREPROCESS_KERNEL=1)
    target_sources(cvkit_infer PRIVATE tasks/detection/yolo/yolo_preprocess_cuda_kernel.cu)
    target_sources(cvkit_infer PRIVATE tasks/promptable_segmentation/promptable_preprocess_cuda_kernel.cu)
    set_target_properties(cvkit_infer PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

if(CVKIT_ENABLE_OPENVINO)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_OPENVINO=1)
    target_link_libraries(cvkit_infer PRIVATE openvino::runtime)
    if(TARGET openvino::frontend::onnx)
        target_link_libraries(cvkit_infer PRIVATE openvino::frontend::onnx)
    endif()

    set(_cvkit_ov_runtime_lib "")
    if(TARGET openvino::runtime)
        get_target_property(_cvkit_ov_runtime_lib openvino::runtime IMPORTED_LOCATION)
        if(NOT _cvkit_ov_runtime_lib)
            get_target_property(_cvkit_ov_runtime_lib openvino::runtime IMPORTED_LOCATION_RELEASE)
        endif()
        if(NOT _cvkit_ov_runtime_lib)
            get_target_property(_cvkit_ov_runtime_lib openvino::runtime IMPORTED_LOCATION_NOCONFIG)
        endif()
    endif()

    set(_cvkit_ov_rpath_dirs "")
    if(_cvkit_ov_runtime_lib)
        get_filename_component(_cvkit_ov_libdir "${_cvkit_ov_runtime_lib}" DIRECTORY)
        list(APPEND _cvkit_ov_rpath_dirs "${_cvkit_ov_libdir}")
        get_filename_component(_cvkit_ov_runtime_root "${_cvkit_ov_libdir}/../.." ABSOLUTE)
        if(EXISTS "${_cvkit_ov_runtime_root}/3rdparty/tbb/lib")
            list(APPEND _cvkit_ov_rpath_dirs "${_cvkit_ov_runtime_root}/3rdparty/tbb/lib")
        endif()
    endif()
    if(CVKIT_OPENVINO_PREFIX AND EXISTS "${CVKIT_OPENVINO_PREFIX}/runtime/3rdparty/tbb/lib")
        list(APPEND _cvkit_ov_rpath_dirs "${CVKIT_OPENVINO_PREFIX}/runtime/3rdparty/tbb/lib")
    endif()
    if(_cvkit_ov_rpath_dirs)
        list(REMOVE_DUPLICATES _cvkit_ov_rpath_dirs)
        set_property(TARGET cvkit_infer APPEND PROPERTY BUILD_RPATH ${_cvkit_ov_rpath_dirs})
        set_property(TARGET cvkit_infer APPEND PROPERTY INSTALL_RPATH ${_cvkit_ov_rpath_dirs})
    endif()
endif()

if(CVKIT_ENABLE_TENSORRT)
    target_compile_definitions(cvkit_infer PRIVATE CVKIT_WITH_TENSORRT=1)
    target_include_directories(cvkit_infer PRIVATE ${CVKIT_TENSORRT_INCLUDE_DIR})
    target_link_libraries(cvkit_infer PRIVATE ${CVKIT_TENSORRT_NVINFER_LIBRARY} ${CVKIT_TENSORRT_NVONNXPARSER_LIBRARY})
endif()

set_target_properties(cvkit_infer PROPERTIES
    OUTPUT_NAME cvkit_infer
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME infer
    RUNTIME_OUTPUT_DIRECTORY ${CVKIT_RUNTIME_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${CVKIT_LIBRARY_OUTPUT_DIR}
    ARCHIVE_OUTPUT_DIRECTORY ${CVKIT_LIBRARY_OUTPUT_DIR}
)

install(
    TARGETS cvkit_infer
    EXPORT cvkitTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(
    DIRECTORY
        ${PROJECT_SOURCE_DIR}/include/cvkit/infer/
        ${CMAKE_CURRENT_BINARY_DIR}/generated/cvkit/infer/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cvkit/infer
    FILES_MATCHING
        PATTERN "*.h"
)
