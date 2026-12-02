cmake_minimum_required(VERSION 3.15)
project(madmom_native VERSION 1.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(native_sources src/online.cpp src/nn.cpp src/decoders.cpp)
add_library(madmom_native SHARED ${native_sources})
add_library(madmom_native_static STATIC ${native_sources})
add_library(madmom::native ALIAS madmom_native)
add_library(madmom::native_static ALIAS madmom_native_static)
foreach(target madmom_native madmom_native_static)
    target_compile_definitions(${target} PRIVATE MADMOM_NATIVE_BUILD=1)
    target_include_directories(${target} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_compile_features(${target} PRIVATE cxx_std_17)
    # Reassociation and contraction change recurrent model results.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -ffp-contract=off)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /fp:strict)
    endif()
endforeach()
target_compile_definitions(madmom_native_static PUBLIC MADMOM_NATIVE_STATIC=1)
set_target_properties(madmom_native PROPERTIES
    VERSION ${PROJECT_VERSION} SOVERSION 1 EXPORT_NAME native)
set_target_properties(madmom_native_static PROPERTIES EXPORT_NAME native_static)
if(NOT WIN32)
    set_target_properties(madmom_native_static PROPERTIES OUTPUT_NAME madmom_native)
endif()

install(TARGETS madmom_native madmom_native_static EXPORT madmom_nativeTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/madmom_engine.h include/madmom_exports.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/madmom_native)
configure_package_config_file(cmake/madmom_nativeConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/madmom_nativeConfig.cmake
    INSTALL_DESTINATION ${config_dir})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/madmom_nativeConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT madmom_nativeTargets NAMESPACE madmom:: DESTINATION ${config_dir})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/madmom_nativeConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/madmom_nativeConfigVersion.cmake
    DESTINATION ${config_dir})
if(APPLE)
    set(native_private_libs "-lc++ -lm")
else()
    set(native_private_libs "-lstdc++ -lm")
endif()
file(RELATIVE_PATH native_pc_prefix "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig"
    "${CMAKE_INSTALL_PREFIX}")
foreach(dir lib include)
    string(TOUPPER ${dir} upper_dir)
    if(IS_ABSOLUTE "${CMAKE_INSTALL_${upper_dir}DIR}")
        set(native_pc_${dir}dir "${CMAKE_INSTALL_${upper_dir}DIR}")
    else()
        set(native_pc_${dir}dir "\${prefix}/${CMAKE_INSTALL_${upper_dir}DIR}")
    endif()
endforeach()
configure_file(cmake/madmom_native.pc.in madmom_native.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/madmom_native.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME native_install COMMAND ${CMAKE_COMMAND}
        -Dbuild_dir=${CMAKE_CURRENT_BINARY_DIR}
        -Dsource_dir=${CMAKE_CURRENT_SOURCE_DIR}
        -Dlib_dir=${CMAKE_INSTALL_LIBDIR}
        -Dinclude_dir=${CMAKE_INSTALL_INCLUDEDIR}
        -Dconfig=$<CONFIG>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/install.cmake)
endif()
set(MADMOM_NATIVE_TEST_ASSET "" CACHE FILEPATH "Exported model for native API tests")
if(BUILD_TESTING AND MADMOM_NATIVE_TEST_ASSET)
    add_executable(madmom_native_api_test tests/api.cpp)
    target_compile_features(madmom_native_api_test PRIVATE cxx_std_11)
    target_link_libraries(madmom_native_api_test PRIVATE madmom_native)
    add_test(NAME native_api COMMAND madmom_native_api_test
        "${MADMOM_NATIVE_TEST_ASSET}")

    enable_language(C)
    add_executable(madmom_conformance tests/conformance.c)
    target_compile_features(madmom_conformance PRIVATE c_std_11)
    target_link_libraries(madmom_conformance PRIVATE madmom_native)
    add_test(NAME streaming_conformance COMMAND madmom_conformance
        "${MADMOM_NATIVE_TEST_ASSET}")
endif()
