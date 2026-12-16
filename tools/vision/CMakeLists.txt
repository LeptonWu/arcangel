cmake_minimum_required(VERSION 3.24)
project(arcangel_vision LANGUAGES C CXX)

# This standalone build keeps GGML's CPU compiler, flags and OpenMP runtime
# independent of the Intel SYCL toolchain used by libinkling.
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(LLAMA_BUILD_MTMD ON)
set(MTMD_VIDEO OFF CACHE BOOL "Disable ffmpeg in the still-image helper" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Build for generic x86-64 with AVX2")
set(GGML_BLAS OFF)
set(GGML_CCACHE OFF)
set(llama_src "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp")
if(NOT EXISTS "${llama_src}/tools/mtmd/CMakeLists.txt")
    message(FATAL_ERROR "Initialize the llama.cpp submodule with git submodule update --init -- third_party/llama.cpp")
endif()
# Docker omits .git and rsync can leave a gitfile pointing outside the
# sandbox. Only let upstream query build metadata in a real checkout.
if(EXISTS "${llama_src}/.git")
    execute_process(COMMAND git rev-parse --verify HEAD WORKING_DIRECTORY "${llama_src}"
                    RESULT_VARIABLE git_result OUTPUT_QUIET ERROR_QUIET)
endif()
if(NOT "${git_result}" STREQUAL "0")
    set(CMAKE_DISABLE_FIND_PACKAGE_Git TRUE)
    set(GIT_EXECUTABLE OFF)
    set(GIT_EXE OFF)
endif()
add_subdirectory("${llama_src}" llama EXCLUDE_FROM_ALL)
add_library(qwen4_vision SHARED vision.cpp)
target_compile_features(qwen4_vision PRIVATE cxx_std_17)
target_link_libraries(qwen4_vision PRIVATE mtmd)
# Keep the bundled GGML/llama symbols private to this library.
target_link_options(qwen4_vision PRIVATE "LINKER:--exclude-libs,ALL")
