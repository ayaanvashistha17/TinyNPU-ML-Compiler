cmake_minimum_required(VERSION 3.20)
project(TinyNPU VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_library(tinynpu_core
  src/parser.cpp
  src/passes.cpp
  src/functional.cpp
  src/codegen.cpp
  src/simulator.cpp
)
target_include_directories(tinynpu_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(tinynpu src/main.cpp)
target_link_libraries(tinynpu PRIVATE tinynpu_core)

enable_testing()

option(TINYNPU_USE_GTEST "Link real GoogleTest instead of bundled harness" OFF)
if(TINYNPU_USE_GTEST)
  find_package(GTest REQUIRED)
endif()

set(TEST_TARGETS test_graph test_passes test_codegen test_simulator)
foreach(t ${TEST_TARGETS})
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE tinynpu_core)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  if(TINYNPU_USE_GTEST)
    target_compile_definitions(${t} PRIVATE TINYNPU_USE_GTEST)
    target_link_libraries(${t} PRIVATE GTest::gtest_main)
  endif()
  add_test(NAME ${t} COMMAND ${t})
endforeach()