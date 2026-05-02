CMAKE_MINIMUM_REQUIRED(VERSION 3.18)

cmake_policy(SET CMP0146 NEW) # Avoid deprecated FindCUDA module

SET(PROJECT_NAME "gpupsat2")

PROJECT(${PROJECT_NAME} LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
FetchContent_Declare(tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)

IF (NOT DEFINED CUDA_COMPUTE_CAPABILITY)
    SET(CUDA_COMPUTE_CAPABILITY "89")
    MESSAGE(STATUS "CUDA compute capability not specified, using default: ${CUDA_COMPUTE_CAPABILITY}")
    MESSAGE(STATUS "Use CMake flag -DCUDA_COMPUTE_CAPABILITY=XX to override.")
ELSE()
    MESSAGE(STATUS "Using specified CUDA compute capability: ${CUDA_COMPUTE_CAPABILITY}")
ENDIF()

set(CMAKE_CUDA_ARCHITECTURES ${CUDA_COMPUTE_CAPABILITY})

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(${PROJECT_NAME}
    src/main.cu
    src/solver.cu
    src/twl.cu
    src/dpll.cu
    src/cnf.cpp
    src/config.cpp
    src/partition.cu
)

target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart_static CUDA::cuda_driver tomlplusplus::tomlplusplus)

set_target_properties(${PROJECT_NAME} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

target_compile_options(${PROJECT_NAME} PRIVATE $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-G>)

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/config.toml
        $<TARGET_FILE_DIR:${PROJECT_NAME}>/config.toml
)
