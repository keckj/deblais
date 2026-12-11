# SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.18)

file(STRINGS include/deblais/version.hpp _deblais_version REGEX "#define DEBLAIS_VERSION_STRING")
string(REGEX REPLACE ".*\"([0-9.]+)\".*" "\\1" DEBLAIS_VERSION "${_deblais_version}")

project(deblais VERSION ${DEBLAIS_VERSION} LANGUAGES CXX
        DESCRIPTION "Exact optimal transport between point clouds, header only"
        HOMEPAGE_URL "https://github.com/keckj/deblais")

# Top level project (not add_subdirectory / FetchContent): tests and examples default to ON.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT SKBUILD)
  set(_deblais_top ON)
else()
  set(_deblais_top OFF)
endif()
option(DEBLAIS_BUILD_TESTS "Build the C++ tests" ${_deblais_top})
option(DEBLAIS_TEST_SUITES "Compile the C++ tests in three translation units (deblais_suite_<name>) instead of one per test" OFF)
option(DEBLAIS_BUILD_EXAMPLES "Build the C++ examples" ${_deblais_top})
option(DEBLAIS_BUILD_PYTHON "Build the Python extension module" OFF)
option(DEBLAIS_OPENMP "Use OpenMP when it is available" ON)
option(DEBLAIS_NATIVE "Tune the tests, examples and Python module for this machine (-march=native)" OFF)
set(DEBLAIS_PYTHON_MAX_DIM 8 CACHE STRING "Largest dimension of the Python module")
set(DEBLAIS_ARCH "" CACHE STRING "Instruction set of the tests, examples and Python module (-march=<value>), e.g. x86-64-v3")

include(GNUInstallDirs)

# ---- The library: headers, C++17, threads, and OpenMP when found

add_library(deblais INTERFACE)
add_library(deblais::deblais ALIAS deblais)
target_compile_features(deblais INTERFACE cxx_std_17)
target_include_directories(deblais INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

find_package(Threads REQUIRED)
target_link_libraries(deblais INTERFACE Threads::Threads)

set(_deblais_uses_openmp OFF)
if(DEBLAIS_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(deblais INTERFACE OpenMP::OpenMP_CXX)
    set(_deblais_uses_openmp ON)
  else()
    message(WARNING "deblais: OpenMP not found, the solvers will run on one thread")
  endif()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(CMAKE_BUILD_TYPE Release)
endif()

function(deblais_tune target)
  if(DEBLAIS_NATIVE)
    target_compile_options(${target} PRIVATE -march=native)
  elseif(DEBLAIS_ARCH)
    target_compile_options(${target} PRIVATE -march=${DEBLAIS_ARCH})
  endif()
endfunction()

# The warnings that the tests, the examples and the Python module build under; the continuous
# integration turns them into errors (CMAKE_COMPILE_WARNING_AS_ERROR).
function(deblais_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion
      -Wcast-qual -Wcast-align -Wformat=2 -Wundef -Wimplicit-fallthrough -Wnon-virtual-dtor -Woverloaded-virtual
      -Wextra-semi -Wunused -Wmissing-declarations -Wredundant-decls)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target} PRIVATE -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wuseless-cast)
  endif()
endfunction()

# ---- Tests and examples

if(DEBLAIS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
if(DEBLAIS_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ---- Python module (enabled by the deblais pyproject.toml for pip install .)

if(DEBLAIS_BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 2.13 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE python/bindings.cpp)
  target_link_libraries(_core PRIVATE deblais::deblais)
  target_compile_definitions(_core PRIVATE DEBLAIS_MAX_DIM=${DEBLAIS_PYTHON_MAX_DIM})
  deblais_tune(_core)
  deblais_warnings(_core)
  if(SKBUILD AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    install(TARGETS _core LIBRARY DESTINATION deblais)
  endif()
endif()

# ---- Install: headers and a CMake package (find_package(deblais))

if(NOT SKBUILD)
  include(CMakePackageConfigHelpers)
  install(DIRECTORY include/deblais DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(TARGETS deblais EXPORT deblaisTargets)
  install(EXPORT deblaisTargets NAMESPACE deblais:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/deblais)
  configure_package_config_file(cmake/deblaisConfig.cmake.in ${PROJECT_BINARY_DIR}/deblaisConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/deblais)
  write_basic_package_version_file(${PROJECT_BINARY_DIR}/deblaisConfigVersion.cmake
    COMPATIBILITY SameMajorVersion ARCH_INDEPENDENT)
  install(FILES ${PROJECT_BINARY_DIR}/deblaisConfig.cmake ${PROJECT_BINARY_DIR}/deblaisConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/deblais)
endif()
