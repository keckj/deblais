# SPDX-License-Identifier: MIT OR Apache-2.0
foreach(example quickstart certify bench)
  add_executable(deblais_${example} ${example}.cpp)
  target_link_libraries(deblais_${example} PRIVATE deblais::deblais)
  deblais_tune(deblais_${example})
  deblais_warnings(deblais_${example})
endforeach()
