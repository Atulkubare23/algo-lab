cmake_minimum_required(VERSION 3.20)
project(algo_lab VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Header-only library
add_library(algo INTERFACE)
target_include_directories(algo INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
  target_compile_options(algo INTERFACE /W4 /permissive-)
else()
  target_compile_options(algo INTERFACE -Wall -Wextra -Wpedantic -Wno-unused-parameter)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2")
endif()
find_package(Threads REQUIRED)
target_link_libraries(algo INTERFACE Threads::Threads)

# Tests
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp)
add_executable(algo_tests ${TEST_SOURCES})
target_link_libraries(algo_tests PRIVATE algo)
enable_testing()
add_test(NAME algo_tests COMMAND algo_tests)

# Demo applications: one executable per apps/*.cpp
file(GLOB APP_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/apps/*.cpp)
foreach(src ${APP_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE algo)
endforeach()
