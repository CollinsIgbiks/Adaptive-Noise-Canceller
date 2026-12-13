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

add_executable(anc_tests
    test_version.cpp)
target_link_libraries(anc_tests PRIVATE
    anc::core
    anc_warnings
    GTest::gtest_main)
target_compile_definitions(anc_tests PRIVATE ANC_EXPECTED_VERSION="${PROJECT_VERSION}")

gtest_discover_tests(anc_tests DISCOVERY_MODE PRE_TEST)