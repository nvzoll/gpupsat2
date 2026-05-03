CMAKE_MINIMUM_REQUIRED(VERSION 3.18)

SET(PROJECT_NAME "cpupsat")

PROJECT(${PROJECT_NAME} LANGUAGES CXX)

include(FetchContent)
FetchContent_Declare(tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_executable(${PROJECT_NAME}
    src/main.cpp
    src/solver.cpp
    src/dpll.cpp
    src/twl.cpp
    src/cnf.cpp
    src/config.cpp
    src/partition.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

target_link_libraries(${PROJECT_NAME} PRIVATE tomlplusplus::tomlplusplus Threads::Threads)

# Copy config.toml from the repo root next to the binary (mirrors the parent
# project's POST_BUILD step).
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/../config.toml
        $<TARGET_FILE_DIR:${PROJECT_NAME}>/config.toml
)
