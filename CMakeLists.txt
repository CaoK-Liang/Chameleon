cmake_minimum_required(VERSION 3.16)

project(HippoCKKS LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PROJECT_R_LOCAL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/local" CACHE PATH "Local dependency prefix")
list(PREPEND CMAKE_PREFIX_PATH "${PROJECT_R_LOCAL_PREFIX}")

find_package(SEAL 4.3 CONFIG REQUIRED)
find_package(HEXL CONFIG REQUIRED)

add_executable(ckks_smoke src/ckks_smoke.cpp)
target_link_libraries(ckks_smoke PRIVATE SEAL::seal HEXL::hexl)
