cmake_minimum_required(VERSION 3.24)
project(bloodengine_cuda LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Engine 2: NVIDIA DGX Spark GB10 (sm_121a / sm_121f)
set(BE_SPARK_ARCHS "121a" CACHE STRING "CUDA architectures for DGX Spark GB10")
# Engine 3: DGX Station GB300 / B300 (sm_103a), B200 (sm_100a), RTX PRO 6000 Blackwell (sm_120a)
set(BE_BLACKWELL_ARCHS "100a;103a;120a" CACHE STRING "CUDA architectures for Blackwell Datacenter & Workstation")

option(BE_BUILD_SPARK "Build libbloodengine_cuda_spark.so (GB10 sm_121a)" ON)
option(BE_BUILD_BLACKWELL "Build libbloodengine_cuda_blackwell.so (sm_100a/103a/120a)" ON)

find_library(LIBURING_LIBRARY uring)

set(BE_CUDA_COMMON_FLAGS
    -O3
    --use_fast_math
    -Xptxas=-v
    -Werror=all-warnings
)

if(BE_BUILD_SPARK)
    add_library(bloodengine_cuda_spark SHARED
        spark/spark_backend.cu
        spark/spark_io_uring.c
    )
    target_include_directories(bloodengine_cuda_spark PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/spark
    )
    set_target_properties(bloodengine_cuda_spark PROPERTIES
        CUDA_ARCHITECTURES "${BE_SPARK_ARCHS}"
    )
    target_compile_options(bloodengine_cuda_spark PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
        $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra>
    )
    if(LIBURING_LIBRARY)
        target_link_libraries(bloodengine_cuda_spark PRIVATE ${LIBURING_LIBRARY})
    endif()
endif()

if(BE_BUILD_BLACKWELL)
    add_library(bloodengine_cuda_blackwell SHARED
        blackwell/blackwell_backend.cu
    )
    target_include_directories(bloodengine_cuda_blackwell PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/blackwell
    )
    set_target_properties(bloodengine_cuda_blackwell PROPERTIES
        CUDA_ARCHITECTURES "${BE_BLACKWELL_ARCHS}"
    )
    target_compile_options(bloodengine_cuda_blackwell PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${BE_CUDA_COMMON_FLAGS}>
    )
endif()
