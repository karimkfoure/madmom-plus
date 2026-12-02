set(prefix "${build_dir}/install-test")
file(REMOVE_RECURSE "${prefix}" "${prefix}-moved" "${build_dir}/consumer-test")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${build_dir}"
    --prefix "${prefix}" --config "${config}" RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "SDK installation failed")
endif()
file(GLOB headers RELATIVE "${prefix}/${include_dir}" "${prefix}/${include_dir}/*.h")
if(NOT headers STREQUAL "madmom_engine.h;madmom_exports.h")
    message(FATAL_ERROR "Unexpected public headers: ${headers}")
endif()
file(RENAME "${prefix}" "${prefix}-moved")
set(prefix "${prefix}-moved")
set(ENV{PKG_CONFIG_PATH} "${prefix}/${lib_dir}/pkgconfig")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${source_dir}/tests/consumer"
    -B "${build_dir}/consumer-test" "-DCMAKE_PREFIX_PATH=${prefix}"
    "-Dmadmom_native_DIR=${prefix}/${lib_dir}/cmake/madmom_native"
    RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Installed SDK discovery failed")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build_dir}/consumer-test"
    --config "${config}" --parallel 2 RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Installed SDK consumer build failed")
endif()
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" -C "${config}" --output-on-failure
    WORKING_DIRECTORY "${build_dir}/consumer-test" RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Installed SDK consumers failed")
endif()
