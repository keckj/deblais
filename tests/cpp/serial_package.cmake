# SPDX-License-Identifier: MIT OR Apache-2.0
# A serial install from a parent which already discovered OpenMP must also
# be consumable when that dependency is absent.
cmake_minimum_required(VERSION 3.18)

function(run)
  execute_process(COMMAND "${CMAKE_COMMAND}" ${ARGV} RESULT_VARIABLE status)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "CMake command failed (${status}): ${ARGV}")
  endif()
endfunction()

file(MAKE_DIRECTORY "${test_dir}/host" "${test_dir}/consumer")
file(WRITE "${test_dir}/host/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.18)
project(host LANGUAGES CXX)
set(OpenMP_CXX_FOUND TRUE)
set(DEBLAIS_OPENMP OFF CACHE BOOL "" FORCE)
if(SKBUILD)
  # The host wheel owns its extension target and only uses the C++ headers.
  add_custom_target(_core)
endif()
add_subdirectory("${deblais_source_dir}" deblais)
]=])
file(WRITE "${test_dir}/consumer/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.18)
project(consumer LANGUAGES CXX)
find_package(deblais CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE deblais::deblais)
]=])
file(WRITE "${test_dir}/consumer/main.cpp" "#include <deblais/version.hpp>\nint main() { return deblais::version[0] == 0; }\n")

set(prefix "${test_dir}/prefix")
run(-S "${test_dir}/host" -B "${test_dir}/host-build" "-Ddeblais_source_dir=${source_dir}"
    "-DCMAKE_CXX_COMPILER=${cxx_compiler}" "-DCMAKE_INSTALL_PREFIX=${prefix}")
run(--install "${test_dir}/host-build" --config Release)
run(-S "${test_dir}/consumer" -B "${test_dir}/consumer-build" "-DCMAKE_CXX_COMPILER=${cxx_compiler}"
    "-DCMAKE_PREFIX_PATH=${prefix}" -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE)
run(--build "${test_dir}/consumer-build" --config Release)

run(-S "${test_dir}/host" -B "${test_dir}/wheel-host-build" "-Ddeblais_source_dir=${source_dir}"
    "-DCMAKE_CXX_COMPILER=${cxx_compiler}" -DSKBUILD=2 -DDEBLAIS_BUILD_PYTHON=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_pybind11=TRUE)
