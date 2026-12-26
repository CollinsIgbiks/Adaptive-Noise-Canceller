cmake_minimum_required(VERSION 3.20...3.31)  # 3.19+ for string(JSON); policies up to 3.31

project(anc_core
    VERSION 0.2.0
    DESCRIPTION "Adaptive noise cancellation core library"
    LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(ANC_BUILD_TESTS "Build the GoogleTest suite" ON)
option(ANC_BUILD_BENCHMARK "Build the CPU benchmark (anc_benchmark)" OFF)
option(ANC_STRICT_FP
    "Disable FMA contraction so results match across compilers (tests/CI)" ON)

set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Shared compile settings
# ---------------------------------------------------------------------------
# Warnings: applied PRIVATE to our own targets only, never to dependencies.
add_library(anc_warnings INTERFACE)
target_compile_options(anc_warnings INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /WX /permissive- /utf-8>
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror>)

# Floating-point mode: PUBLIC on anc_core, because the filters are templates
# and are also instantiated inside the test translation units.
add_library(anc_fp INTERFACE)
if(ANC_STRICT_FP)
    target_compile_options(anc_fp INTERFACE
        $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
add_library(anc_core
    src/lms.cpp
    src/rls.cpp
    src/version.cpp)
add_library(anc::core ALIAS anc_core)

target_include_directories(anc_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(anc_core PUBLIC cxx_std_17)
target_compile_definitions(anc_core PRIVATE ANC_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(anc_core
    PUBLIC  anc_fp
    PRIVATE anc_warnings)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(ANC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
if(ANC_BUILD_BENCHMARK)
    add_executable(anc_benchmark benchmark/bench_filters.cpp)
    target_link_libraries(anc_benchmark PRIVATE anc::core anc_warnings)
    if(ANC_BUILD_TESTS)
        add_test(NAME benchmark_runs COMMAND anc_benchmark --quick)
    endif()
endif()