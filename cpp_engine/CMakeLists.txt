cmake_minimum_required(VERSION 3.15)
project(qf_cpp_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED)
find_package(pybind11 REQUIRED)

pybind11_add_module(qf_cpp_engine
    src/bindings.cpp
    src/monte_carlo.cpp
    src/brownian_bridge.cpp
)

target_include_directories(qf_cpp_engine PRIVATE include)
target_link_libraries(qf_cpp_engine PRIVATE OpenMP::OpenMP_CXX Boost::boost)
