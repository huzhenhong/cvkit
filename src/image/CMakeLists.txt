include(GenerateExportHeader)

add_library(cvkit_image
    ops.cpp
)

add_library(cvkit::image ALIAS cvkit_image)

generate_export_header(
    cvkit_image
    EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/generated/cvkit/image/image_export.h
    EXPORT_MACRO_NAME BK_IMAGE_EXPORT
)

target_include_directories(cvkit_image
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(cvkit_image
    PUBLIC
        cvkit::core
)

if(CVKIT_ENABLE_IMGKIT)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        set(CVKIT_IMGKIT_HOST_ARCH arm)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
        set(CVKIT_IMGKIT_HOST_ARCH x86)
    else()
        message(FATAL_ERROR "unsupported host architecture for imgkit: ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    set(CVKIT_IMGKIT_ROOT "${PROJECT_SOURCE_DIR}/depends/imgkit" CACHE PATH "imgkit install prefix")
    set(CVKIT_IMGKIT_INC "${CVKIT_IMGKIT_ROOT}/include")
    set(CVKIT_IMGKIT_LIB_DIR "${CVKIT_IMGKIT_ROOT}/lib")
    set(CVKIT_IMGKIT_MT_SO "${CVKIT_IMGKIT_LIB_DIR}/libimgkit_${CVKIT_IMGKIT_HOST_ARCH}_mt.so")

    if(NOT EXISTS "${CVKIT_IMGKIT_INC}/imgkit/c_api.h" OR NOT EXISTS "${CVKIT_IMGKIT_MT_SO}")
        message(FATAL_ERROR "missing imgkit dependency: ${CVKIT_IMGKIT_ROOT}")
    endif()

    add_library(cvkit_imgkit_mt SHARED IMPORTED)
    set_target_properties(cvkit_imgkit_mt PROPERTIES
        IMPORTED_LOCATION "${CVKIT_IMGKIT_MT_SO}"
        INTERFACE_INCLUDE_DIRECTORIES "${CVKIT_IMGKIT_INC}"
    )

    target_compile_definitions(cvkit_image PRIVATE CVKIT_WITH_IMGKIT=1)
    target_link_libraries(cvkit_image
        PRIVATE
            cvkit_imgkit_mt
    )
    set_target_properties(cvkit_image PROPERTIES
        BUILD_RPATH "${CVKIT_IMGKIT_LIB_DIR}"
        INSTALL_RPATH "$ORIGIN"
    )
    message(STATUS "cvkit::image resize backend: imgkit")
else()
    target_link_libraries(cvkit_image
        PRIVATE
            opencv_core
            opencv_imgproc
    )
    set_target_properties(cvkit_image PROPERTIES
        BUILD_RPATH ""
        INSTALL_RPATH ""
    )
    message(STATUS "cvkit::image resize backend: opencv")
endif()

target_compile_features(cvkit_image PUBLIC cxx_std_17)

set_target_properties(cvkit_image PROPERTIES
    OUTPUT_NAME cvkit_image
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME image
    RUNTIME_OUTPUT_DIRECTORY ${CVKIT_RUNTIME_OUTPUT_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${CVKIT_LIBRARY_OUTPUT_DIR}
    ARCHIVE_OUTPUT_DIRECTORY ${CVKIT_LIBRARY_OUTPUT_DIR}
)

install(
    TARGETS cvkit_image
    EXPORT cvkitTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES
    ${PROJECT_SOURCE_DIR}/include/cvkit/image/ops.h
    ${CMAKE_CURRENT_BINARY_DIR}/generated/cvkit/image/image_export.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cvkit/image
)
if(CVKIT_ENABLE_IMGKIT)
    install(FILES
        ${CVKIT_IMGKIT_MT_SO}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()
