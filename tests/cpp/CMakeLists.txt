# SPDX-License-Identifier: MIT OR Apache-2.0
add_executable(deblais_tests test_deblais.cpp)
target_link_libraries(deblais_tests PRIVATE deblais::deblais)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(deblais_tests PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
endif()
deblais_tune(deblais_tests)
add_test(NAME deblais_tests COMMAND deblais_tests)

# The headers must compile alone, in two translation units of one program
add_executable(deblais_odr odr_a.cpp odr_b.cpp)
target_link_libraries(deblais_odr PRIVATE deblais::deblais)
add_test(NAME deblais_odr COMMAND deblais_odr)

add_executable(deblais_geometric_edges test_geometric_edges.cpp)
target_link_libraries(deblais_geometric_edges PRIVATE deblais::deblais)
add_test(NAME deblais_geometric_edges COMMAND deblais_geometric_edges)
set_tests_properties(deblais_geometric_edges PROPERTIES TIMEOUT 30 ENVIRONMENT "OMP_NUM_THREADS=2")

add_test(NAME deblais_serial_package COMMAND ${CMAKE_COMMAND}
  "-Dsource_dir=${PROJECT_SOURCE_DIR}" "-Dtest_dir=${CMAKE_CURRENT_BINARY_DIR}/serial-package"
  "-Dcxx_compiler=${CMAKE_CXX_COMPILER}" -P ${CMAKE_CURRENT_SOURCE_DIR}/serial_package.cmake)

add_executable(deblais_certificate_precision test_certificate_precision.cpp)
target_link_libraries(deblais_certificate_precision PRIVATE deblais::deblais)
add_test(NAME deblais_certificate_precision COMMAND deblais_certificate_precision)
set_tests_properties(deblais_certificate_precision PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")

add_executable(deblais_matrix_precision test_matrix_precision.cpp)
target_link_libraries(deblais_matrix_precision PRIVATE deblais::deblais)
add_test(NAME deblais_matrix_precision COMMAND deblais_matrix_precision)

add_executable(deblais_partial test_partial.cpp)
target_link_libraries(deblais_partial PRIVATE deblais::deblais)
add_test(NAME deblais_partial COMMAND deblais_partial)

add_executable(deblais_partial_geometry test_partial_geometry.cpp)
target_link_libraries(deblais_partial_geometry PRIVATE deblais::deblais)
add_test(NAME deblais_partial_geometry COMMAND deblais_partial_geometry)
# A simplex that cycles on tied arcs never returns.
set_tests_properties(deblais_partial_geometry PROPERTIES TIMEOUT 300)

add_executable(deblais_unbalanced test_unbalanced.cpp)
target_link_libraries(deblais_unbalanced PRIVATE deblais::deblais)
add_test(NAME deblais_unbalanced COMMAND deblais_unbalanced)

add_executable(deblais_sided_penalty test_sided_penalty.cpp)
target_link_libraries(deblais_sided_penalty PRIVATE deblais::deblais)
add_test(NAME deblais_sided_penalty COMMAND deblais_sided_penalty)
set_tests_properties(deblais_sided_penalty PROPERTIES TIMEOUT 600)

add_executable(deblais_smooth_penalty test_smooth_penalty.cpp)
target_link_libraries(deblais_smooth_penalty PRIVATE deblais::deblais)
add_test(NAME deblais_smooth_penalty COMMAND deblais_smooth_penalty)
set_tests_properties(deblais_smooth_penalty PROPERTIES TIMEOUT 900)

add_executable(deblais_custom_penalty test_custom_penalty.cpp)
target_link_libraries(deblais_custom_penalty PRIVATE deblais::deblais)
add_test(NAME deblais_custom_penalty COMMAND deblais_custom_penalty)
set_tests_properties(deblais_custom_penalty PROPERTIES TIMEOUT 900)

add_executable(deblais_penalty_law test_penalty_law.cpp)
target_link_libraries(deblais_penalty_law PRIVATE deblais::deblais)
add_test(NAME deblais_penalty_law COMMAND deblais_penalty_law)
set_tests_properties(deblais_penalty_law PROPERTIES TIMEOUT 900)
