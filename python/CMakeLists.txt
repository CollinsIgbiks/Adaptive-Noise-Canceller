# Python extension module anc._core. Built by pip through scikit-build-core:
#     pip install -e "python[test]"
# For the C++ library and its own tests, use cpp/ directly.
cmake_minimum_required(VERSION 3.20...3.31)
project(anc_python LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # anc_core is linked into a shared module

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

# The C++ core, without its GoogleTest suite.
set(ANC_BUILD_TESTS OFF CACHE BOOL "Build the GoogleTest suite" FORCE)
add_subdirectory(../cpp anc_cpp)

pybind11_add_module(_core MODULE bindings/core.cpp)
target_compile_features(_core PRIVATE cxx_std_17)
target_link_libraries(_core PRIVATE anc::core)

# Warnings are not errors here: this file also compiles pybind11 and Python
# headers, which we do not control. The core itself still builds with -Werror.
target_compile_options(_core PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /utf-8>
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>)

install(TARGETS _core DESTINATION anc)