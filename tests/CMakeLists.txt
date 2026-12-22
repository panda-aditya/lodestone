include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.18.0
    GIT_SHALLOW TRUE
)
# Link GoogleTest against the same C runtime as the tests on MSVC.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(lodestone_tests
    bin_io_test.cpp
    build_info_test.cpp
    collection_test.cpp
    distance_test.cpp
    exact_search_test.cpp
    filter_test.cpp
    hnsw_test.cpp
    pq_test.cpp
)
target_link_libraries(lodestone_tests PRIVATE lodestone_core GTest::gtest_main)
target_compile_definitions(lodestone_tests PRIVATE
    LODESTONE_EXPECTED_VERSION="${PROJECT_VERSION}"
    LODESTONE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)

include(GoogleTest)
gtest_discover_tests(lodestone_tests DISCOVERY_MODE PRE_TEST)

if(LODESTONE_BUILD_SERVER)
    add_executable(lodestone_server_tests server_test.cpp)
    target_link_libraries(lodestone_server_tests PRIVATE lodestone_api GTest::gtest_main)
    gtest_discover_tests(lodestone_server_tests DISCOVERY_MODE PRE_TEST)
endif()
