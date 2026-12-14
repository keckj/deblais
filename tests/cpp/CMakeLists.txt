# SPDX-License-Identifier: MIT OR Apache-2.0

# Every test is one file with a main of its own: test_<name>.cpp gives the test deblais_<name>,
# and test_deblais.cpp gives deblais_tests.
set(deblais_test_names tests geometric_edges certificate_precision matrix_precision partial partial_geometry
  unbalanced sided_penalty smooth_penalty matrix_penalty custom_penalty penalty_law exp_sum_divergence start_plan
  coarse_start penalty_certificate)

# The suites of DEBLAIS_TEST_SUITES: the tests that one translation unit holds together. The peak
# memory of a compiler stays under 12 GB for each of them.
set(deblais_suite_core tests certificate_precision geometric_edges)
set(deblais_suite_partial partial partial_geometry unbalanced matrix_precision matrix_penalty)
set(deblais_suite_penalties sided_penalty smooth_penalty custom_penalty penalty_law exp_sum_divergence start_plan coarse_start
  penalty_certificate)

if(DEBLAIS_TEST_SUITES)
  # A suite is one translation unit that holds several tests, each in a namespace of its own, so
  # the library is compiled once per suite and not once per test. The headers the tests include
  # come first: inside a namespace their include guards leave them empty.
  set(suited "")
  foreach(suite core partial penalties)
    set(suite_headers "")
    set(suite_tests "")
    set(suite_cases "")
    foreach(name ${deblais_suite_${suite}})
      set(source test_${name}.cpp)
      if(name STREQUAL "tests")
        set(source test_deblais.cpp)
      endif()
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${source})
      file(STRINGS ${source} includes REGEX "^#include <")
      list(APPEND suite_headers ${includes})
      string(APPEND suite_tests
        "namespace suite_${name} {\nint main();\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/${source}\"\n}\n")
      string(APPEND suite_cases "  if (name == \"${name}\") return suite_${name}::main();\n")
      add_test(NAME deblais_${name} COMMAND deblais_suite_${suite} ${name})
      list(APPEND suited ${name})
    endforeach()
    list(REMOVE_DUPLICATES suite_headers)
    list(SORT suite_headers)
    list(JOIN suite_headers "\n" suite_headers)
    file(CONFIGURE OUTPUT suite_${suite}.cpp CONTENT
"// Written by CMake (DEBLAIS_TEST_SUITES): several tests in one translation unit.
#include <iostream>
#include <string>
${suite_headers}
${suite_tests}
int main(int argc, char** argv) {
  const std::string name = argc > 1 ? argv[1] : \"\";
${suite_cases}  std::cerr << \"deblais_suite_${suite}: no test named '\" << name << \"'\\n\";
  return 2;
}
" @ONLY)
    add_executable(deblais_suite_${suite} ${CMAKE_CURRENT_BINARY_DIR}/suite_${suite}.cpp)
    target_link_libraries(deblais_suite_${suite} PRIVATE deblais::deblais)
    deblais_warnings(deblais_suite_${suite})
  endforeach()
  deblais_tune(deblais_suite_core)
  # Every test belongs to one suite.
  foreach(name ${deblais_test_names})
    if(NOT name IN_LIST suited)
      message(FATAL_ERROR "deblais: the test ${name} belongs to no suite (tests/cpp/CMakeLists.txt)")
    endif()
  endforeach()
else()
  foreach(name ${deblais_test_names})
    set(source test_${name}.cpp)
    if(name STREQUAL "tests")
      set(source test_deblais.cpp)
    endif()
    add_executable(deblais_${name} ${source})
    target_link_libraries(deblais_${name} PRIVATE deblais::deblais)
    # Every test builds under the warnings of the project.
    deblais_warnings(deblais_${name})
    add_test(NAME deblais_${name} COMMAND deblais_${name})
  endforeach()
  deblais_tune(deblais_tests)
endif()

set_tests_properties(deblais_geometric_edges PROPERTIES TIMEOUT 30 ENVIRONMENT "OMP_NUM_THREADS=2")
set_tests_properties(deblais_certificate_precision PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
# A simplex that cycles on tied arcs never returns.
set_tests_properties(deblais_partial_geometry PROPERTIES TIMEOUT 300)
set_tests_properties(deblais_sided_penalty PROPERTIES TIMEOUT 600)
set_tests_properties(deblais_smooth_penalty deblais_matrix_penalty deblais_custom_penalty deblais_penalty_law
  deblais_exp_sum_divergence deblais_start_plan deblais_coarse_start PROPERTIES TIMEOUT 900)

# The headers must compile alone, in two translation units of one program
add_executable(deblais_odr odr_a.cpp odr_b.cpp)
target_link_libraries(deblais_odr PRIVATE deblais::deblais)
deblais_warnings(deblais_odr)
add_test(NAME deblais_odr COMMAND deblais_odr)

add_test(NAME deblais_serial_package COMMAND ${CMAKE_COMMAND}
  "-Dsource_dir=${PROJECT_SOURCE_DIR}" "-Dtest_dir=${CMAKE_CURRENT_BINARY_DIR}/serial-package"
  "-Dcxx_compiler=${CMAKE_CXX_COMPILER}" -P ${CMAKE_CURRENT_SOURCE_DIR}/serial_package.cmake)
