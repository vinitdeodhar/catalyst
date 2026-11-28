cmake_minimum_required(VERSION 3.20)

project(rtd_qsim_qubit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(rtd_qsim_qubit SHARED QSimQubit.cpp)

target_include_directories(rtd_qsim_qubit
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
    ${runtime_includes}
    ${backend_utils_includes}
)

# OpenMP-parallelize the 3^N qutrit statevector kernels (optional; serial fallback).
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(rtd_qsim_qubit PRIVATE OpenMP::OpenMP_CXX)
endif()

set_property(TARGET rtd_qsim_qubit PROPERTY POSITION_INDEPENDENT_CODE ON)
