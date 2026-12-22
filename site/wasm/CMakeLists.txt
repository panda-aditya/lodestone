# Builds Lodestone's core and the browser bindings with Emscripten:
#   emcmake cmake -S site/wasm -B build-wasm -G Ninja
#   cmake --build build-wasm
# The output, lodestone.mjs and lodestone.wasm, goes to site/public/wasm.
cmake_minimum_required(VERSION 3.20)
project(lodestone_wasm LANGUAGES CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "site/wasm is built with Emscripten (emcmake cmake ...)")
endif()

set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
set(LODESTONE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LODESTONE_BUILD_APPS OFF CACHE BOOL "" FORCE)

# The core reports bad input by throwing; the bindings catch it and hand the
# message to the page, so exceptions must work end to end.
add_compile_options(-fexceptions -O3)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. lodestone)

add_executable(lodestone_wasm bindings.cpp)
target_link_libraries(lodestone_wasm PRIVATE lodestone_core)
target_link_options(lodestone_wasm PRIVATE
    -fexceptions -O3 -lembind
    -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createLodestone
    -sALLOW_MEMORY_GROWTH=1
    -sFILESYSTEM=0
    -sENVIRONMENT=web,node)
set_target_properties(lodestone_wasm PROPERTIES
    OUTPUT_NAME lodestone
    SUFFIX .mjs
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../public/wasm)
