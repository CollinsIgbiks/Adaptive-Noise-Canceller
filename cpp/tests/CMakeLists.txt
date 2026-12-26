include(FetchContent)

# GoogleTest v1.18.0 (BSD-3-Clause): official release archive, pinned by hash.
# Downloaded over HTTPS by CMake itself, so no git clone is needed.
FetchContent_Declare(googletest
    URL      https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
# MSVC: link the C runtime the same way as our targets (/MD), don't install gtest.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)

# Golden vectors: generate golden_params.hpp from the manifest (single source of truth).
include(${PROJECT_SOURCE_DIR}/cmake/GoldenParams.cmake)
cmake_path(ABSOLUTE_PATH PROJECT_SOURCE_DIR NORMALIZE OUTPUT_VARIABLE _repo_cpp)
cmake_path(GET _repo_cpp PARENT_PATH _repo_root)
anc_generate_golden_params(
    "${_repo_root}/tests/data/golden/manifest.json"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/golden_params.hpp")

add_executable(anc_tests
    npy.cpp
    test_filters.cpp
    test_float32.cpp
    test_npy.cpp
    test_rls.cpp
    test_version.cpp)
target_include_directories(anc_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(anc_tests PRIVATE
    anc::core
    anc_warnings
    GTest::gtest_main)
target_compile_definitions(anc_tests PRIVATE ANC_EXPECTED_VERSION="${PROJECT_VERSION}")

gtest_discover_tests(anc_tests DISCOVERY_MODE PRE_TEST)


# Real-time safety: separate binary, because it replaces global operator new/delete
# to count allocations (that must not affect the other tests).
add_executable(anc_alloc_tests
    alloc_counter.cpp
    test_no_alloc.cpp)
target_link_libraries(anc_alloc_tests PRIVATE
    anc::core
    anc_warnings
    GTest::gtest_main)

gtest_discover_tests(anc_alloc_tests DISCOVERY_MODE PRE_TEST)