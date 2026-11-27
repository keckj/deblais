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
