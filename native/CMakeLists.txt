# Builds the CPU part of llama.cpp (the ggml library) at one pinned commit, plus our small wrapper:
#   cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build -j
cmake_minimum_required(VERSION 3.18)
project(scapebit_native C CXX)
include(FetchContent)

set(LLAMA_TAG b13743)
set(LLAMA_COMMIT 7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9)

# Same CPU options as a default llama.cpp build, except:
#   OpenMP off: PyTorch loads its own OpenMP, and two copies in one process can crash.
#   Metal and BLAS off: this target tests the CPU kernels only.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
set(GGML_CPU_REPACK ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

FetchContent_Declare(llama_cpp
    URL https://github.com/ggml-org/llama.cpp/archive/${LLAMA_COMMIT}.tar.gz
    SOURCE_SUBDIR ggml)
FetchContent_MakeAvailable(llama_cpp)

add_library(scapebit_ggml SHARED ggml_shim.c)
target_compile_definitions(scapebit_ggml PRIVATE
    SB_VERSION="llama.cpp ${LLAMA_TAG} ${LLAMA_COMMIT}")
target_link_libraries(scapebit_ggml PRIVATE ggml ggml-base ggml-cpu)
set_target_properties(scapebit_ggml PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
