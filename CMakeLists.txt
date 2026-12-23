cmake_minimum_required(VERSION 3.20)
project(lodestone VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(LODESTONE_BUILD_TESTS "Build the GoogleTest suite" ON)
option(LODESTONE_WERROR "Treat compiler warnings as errors (CI turns this on)" OFF)
set(LODESTONE_SANITIZER "" CACHE STRING
    "Sanitizer build: empty for none, 'address' for ASan+UBSan, 'thread' for TSan (GCC/Clang only)")
set_property(CACHE LODESTONE_SANITIZER PROPERTY STRINGS "" address thread)

# One interface target carries the project-wide flags, so the library, tests and
# tools all build the same way.
add_library(lodestone_options INTERFACE)
target_compile_features(lodestone_options INTERFACE cxx_std_20)

if(MSVC)
    target_compile_options(lodestone_options INTERFACE /W4 /permissive- /utf-8)
    # MSVC marks portable C functions such as std::getenv as "unsafe" in favour
    # of its own _s variants; Lodestone stays with the standard ones.
    target_compile_definitions(lodestone_options INTERFACE _CRT_SECURE_NO_WARNINGS)
    # /fp:precise is MSVC's default and never fuses a*b+c into one rounding
    # unless /fp:contract is given; stated here so it is not changed by accident.
    target_compile_options(lodestone_options INTERFACE /fp:precise)
    if(LODESTONE_WERROR)
        target_compile_options(lodestone_options INTERFACE /WX)
    endif()
else()
    target_compile_options(lodestone_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow)
    # GCC fuses a*b+c into a single fused multiply-add by default when it is
    # allowed to (-ffp-contract=fast). A fused and an unfused version of the same
    # expression round differently, so distances, and from them the index graph
    # and its pinned hash, would depend on the compiler and target. Lodestone
    # writes every FMA it wants explicitly and forbids the compiler from adding
    # its own.
    target_compile_options(lodestone_options INTERFACE -ffp-contract=off)
    if(LODESTONE_WERROR)
        target_compile_options(lodestone_options INTERFACE -Werror)
    endif()
endif()

if(LODESTONE_SANITIZER)
    if(MSVC)
        message(FATAL_ERROR "LODESTONE_SANITIZER is supported with GCC and Clang only")
    endif()
    if(LODESTONE_SANITIZER STREQUAL "address")
        # UBSan findings abort the test instead of printing and carrying on.
        set(_lodestone_san -fsanitize=address,undefined -fno-sanitize-recover=undefined)
    elseif(LODESTONE_SANITIZER STREQUAL "thread")
        set(_lodestone_san -fsanitize=thread)
    else()
        message(FATAL_ERROR "LODESTONE_SANITIZER must be empty, 'address' or 'thread'")
    endif()
    target_compile_options(lodestone_options INTERFACE ${_lodestone_san} -fno-omit-frame-pointer)
    target_link_options(lodestone_options INTERFACE ${_lodestone_san})
endif()

add_library(lodestone_core
    src/bin_io.cpp
    src/build_info.cpp
    src/collection.cpp
    src/cpu_features.cpp
    src/distance.cpp
    src/distance_scalar.cpp
    src/durable_file.cpp
    src/exact_search.cpp
    src/filter.cpp
    src/hnsw.cpp
    src/pq.cpp
)
target_include_directories(lodestone_core PUBLIC include)
target_link_libraries(lodestone_core PUBLIC lodestone_options)

# x86-64 gets AVX2 and AVX-512 kernels, each in its own file compiled for its
# instruction set and chosen at run time. Other targets (and WebAssembly) use
# the scalar kernels, which give the same results.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    target_sources(lodestone_core PRIVATE src/distance_avx2.cpp src/distance_avx512.cpp)
    target_compile_definitions(lodestone_core PRIVATE LODESTONE_X86=1)
    if(MSVC)
        set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties(src/distance_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        set_source_files_properties(src/distance_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        set_source_files_properties(src/distance_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx2;-mfma")
    endif()
endif()
target_compile_definitions(lodestone_core PRIVATE
    LODESTONE_VERSION="${PROJECT_VERSION}"
    LODESTONE_BUILD_TYPE="$<IF:$<CONFIG:>,unspecified,$<CONFIG>>"
    LODESTONE_SANITIZER_NAME="${LODESTONE_SANITIZER}"
)

# The WebAssembly build (site/wasm) is single-threaded and has no threads library.
if(NOT EMSCRIPTEN)
    find_package(Threads REQUIRED)
    target_link_libraries(lodestone_core PUBLIC Threads::Threads)
endif()

option(LODESTONE_BUILD_APPS "Build the command-line tools" ON)
if(LODESTONE_BUILD_APPS)
    add_executable(lodestone_ground_truth apps/ground_truth.cpp)
    target_link_libraries(lodestone_ground_truth PRIVATE lodestone_core)
endif()

# The HTTP server (docs/HTTP.md). Off by default: configuring downloads two
# single-header libraries, checked against these hashes (D-076).
option(LODESTONE_BUILD_SERVER "Build the HTTP server" OFF)
if(LODESTONE_BUILD_SERVER)
    include(FetchContent)
    FetchContent_Declare(httplib
        URL https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.72.0/httplib.h
        URL_HASH SHA256=f80415b523826eba32ce12cbcea998e90b0af70074216335baa1b61c677e5ed6
        DOWNLOAD_NO_EXTRACT TRUE)
    FetchContent_Declare(nlohmann_json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.hpp
        URL_HASH SHA256=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63
        DOWNLOAD_NO_EXTRACT TRUE)
    FetchContent_MakeAvailable(httplib nlohmann_json)
    configure_file("${nlohmann_json_SOURCE_DIR}/json.hpp"
        "${CMAKE_CURRENT_BINARY_DIR}/server-include/nlohmann/json.hpp" COPYONLY)
    add_library(lodestone_api STATIC server/api.cpp)
    target_include_directories(lodestone_api PUBLIC server)
    # SYSTEM: our warning flags are not applied to their code.
    target_include_directories(lodestone_api SYSTEM PUBLIC
        "${httplib_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/server-include")
    target_link_libraries(lodestone_api PUBLIC lodestone_core)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND LODESTONE_SANITIZER)
        # GCC's own <regex>, which cpp-httplib uses, sets this off falsely when
        # sanitizers are on.
        target_compile_options(lodestone_api PUBLIC -Wno-maybe-uninitialized)
    endif()
    if(WIN32)
        target_compile_definitions(lodestone_api PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
        target_link_libraries(lodestone_api PUBLIC ws2_32)
    endif()
    add_executable(lodestone_server server/main.cpp)
    target_link_libraries(lodestone_server PRIVATE lodestone_api)
endif()

# The collection benchmark (docs/SERVICE.md section 6). Needs nothing downloaded.
option(LODESTONE_BUILD_SERVICE_BENCH "Build the collection benchmark" OFF)
if(LODESTONE_BUILD_SERVICE_BENCH)
    add_executable(lodestone_bench_service bench/bench_service.cpp)
    target_link_libraries(lodestone_bench_service PRIVATE lodestone_core)
endif()

# The hnswlib comparison (D-040). Off by default: it downloads hnswlib and
# compiles hnswlib's side for the build machine's CPU (-march=native), so the
# binary is a local measurement tool, not something to ship.
option(LODESTONE_BUILD_BENCH "Build the HNSW benchmark against hnswlib" OFF)
if(LODESTONE_BUILD_BENCH)
    include(FetchContent)
    FetchContent_Declare(hnswlib
        GIT_REPOSITORY https://github.com/nmslib/hnswlib.git
        GIT_TAG v0.8.0
        GIT_SHALLOW TRUE
        # Header-only: fetch the sources but don't add hnswlib's own CMake project.
        SOURCE_SUBDIR do-not-add)
    FetchContent_MakeAvailable(hnswlib)
    add_executable(lodestone_bench_hnsw bench/bench_hnsw.cpp bench/hnswlib_adapter.cpp)
    target_link_libraries(lodestone_bench_hnsw PRIVATE lodestone_core)
    # SYSTEM: our warning flags (and -Werror) are not applied to hnswlib's headers.
    target_include_directories(lodestone_bench_hnsw SYSTEM PRIVATE ${hnswlib_SOURCE_DIR})
    # The filtered-search benchmark (docs/FILTERED_SEARCH.md section 5).
    add_executable(lodestone_bench_filter bench/bench_filter.cpp bench/hnswlib_adapter.cpp)
    target_link_libraries(lodestone_bench_filter PRIVATE lodestone_core)
    target_include_directories(lodestone_bench_filter SYSTEM PRIVATE ${hnswlib_SOURCE_DIR})
    if(MSVC)
        set_source_files_properties(bench/hnswlib_adapter.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
        # As hnswlib's Python package is built: tuned for this CPU, compiler's
        # default floating-point contraction.
        set_source_files_properties(bench/hnswlib_adapter.cpp PROPERTIES
            COMPILE_OPTIONS "-march=native;-ffp-contract=fast")
    endif()

    # The ACORN authors' FAISS fork (D-045), built separately from a pinned
    # commit: see docs/FILTERED_SEARCH.md. Off unless its directory is given,
    # so CI and the library never depend on FAISS, BLAS or OpenMP.
    set(LODESTONE_ACORN_DIR "" CACHE PATH "Checkout of stanford-futuredata/ACORN, built in its build/ directory")
    if(LODESTONE_ACORN_DIR)
        find_package(OpenMP REQUIRED)
        # The fork built with FAISS_OPT_LEVEL=avx2, its fastest level, as
        # docs/FILTERED_SEARCH.md describes.
        find_library(LODESTONE_FAISS_LIB faiss_avx2 PATHS "${LODESTONE_ACORN_DIR}/build/faiss" NO_DEFAULT_PATH REQUIRED)
        target_sources(lodestone_bench_filter PRIVATE bench/faiss_adapter.cpp)
        target_compile_definitions(lodestone_bench_filter PRIVATE LODESTONE_WITH_FAISS)
        target_include_directories(lodestone_bench_filter SYSTEM PRIVATE "${LODESTONE_ACORN_DIR}")
        target_link_libraries(lodestone_bench_filter PRIVATE "${LODESTONE_FAISS_LIB}" OpenMP::OpenMP_CXX)
        set_target_properties(lodestone_bench_filter PROPERTIES BUILD_RPATH "${LODESTONE_ACORN_DIR}/build/faiss")
    endif()
endif()

# Python bindings (module lodestone._core, D-057). Off by default so the C++
# builds need neither Python nor pybind11. scikit-build-core turns it on when it
# builds the wheel (pyproject.toml); a development build passes pybind11's CMake
# directory itself, as docs/PYTHON.md shows.
option(LODESTONE_BUILD_PYTHON "Build the pybind11 module lodestone._core" OFF)
if(LODESTONE_BUILD_PYTHON)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    # The core library is linked into a shared module, so it must be position independent.
    set_target_properties(lodestone_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
    pybind11_add_module(_core MODULE src/python/module.cpp)
    target_link_libraries(_core PRIVATE lodestone_core)
    # A development build drops the module next to the Python sources, where
    # `import lodestone._core` finds it (the file is git-ignored).
    set(LODESTONE_PYTHON_OUTPUT_DIR "" CACHE PATH "Directory to place the built module in")
    if(LODESTONE_PYTHON_OUTPUT_DIR)
        set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${LODESTONE_PYTHON_OUTPUT_DIR}")
    endif()
    if(SKBUILD)
        install(TARGETS _core LIBRARY DESTINATION lodestone)
    endif()
endif()

if(LODESTONE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
