cmake_minimum_required(VERSION 3.16)
project(logit_scorer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_path(LLAMA_INCLUDE_DIR llama.h HINTS /opt/homebrew/opt/llama.cpp/include)
find_path(GGML_INCLUDE_DIR ggml.h HINTS /opt/homebrew/opt/ggml/include)
find_library(LLAMA_LIB llama HINTS /opt/homebrew/opt/llama.cpp/lib)
find_library(GGML_LIB ggml HINTS /opt/homebrew/opt/ggml/lib)

if(NOT LLAMA_INCLUDE_DIR OR NOT LLAMA_LIB)
    message(FATAL_ERROR "Could not locate standalone llama.cpp headers/library")
endif()

add_executable(logit_scorer logit_scorer.cpp)
target_include_directories(logit_scorer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LLAMA_INCLUDE_DIR}
    ${GGML_INCLUDE_DIR}
)
target_link_libraries(logit_scorer PRIVATE ${LLAMA_LIB} ${GGML_LIB})
target_compile_options(logit_scorer PRIVATE -O3 -Wall -Wextra)

get_filename_component(LLAMA_LIB_DIR "${LLAMA_LIB}" DIRECTORY)
get_filename_component(GGML_LIB_DIR "${GGML_LIB}" DIRECTORY)
set_target_properties(logit_scorer PROPERTIES
    BUILD_RPATH "${LLAMA_LIB_DIR};${GGML_LIB_DIR}"
    INSTALL_RPATH "${LLAMA_LIB_DIR};${GGML_LIB_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bin"
)
