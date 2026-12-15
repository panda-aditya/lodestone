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
    src/build_info.cpp
)
target_include_directories(lodestone_core PUBLIC include)
target_link_libraries(lodestone_core PUBLIC lodestone_options)
target_compile_definitions(lodestone_core PRIVATE
    LODESTONE_VERSION="${PROJECT_VERSION}"
    LODESTONE_BUILD_TYPE="$<IF:$<CONFIG:>,unspecified,$<CONFIG>>"
    LODESTONE_SANITIZER_NAME="${LODESTONE_SANITIZER}"
)

if(LODESTONE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
