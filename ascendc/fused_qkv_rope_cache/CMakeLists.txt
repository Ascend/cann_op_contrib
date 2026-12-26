cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(fused_qk_rope_cache_ascendc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)

if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT ASCEND_HOME_PATH)
    message(FATAL_ERROR "Set ASCEND_HOME_PATH or run ./build.sh in a CANN environment")
endif()
if(NOT ASCEND_INCLUDE_DIR)
    set(ASCEND_INCLUDE_DIR "${ASCEND_HOME_PATH}/include")
endif()

if(EXISTS "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake")
else()
    message(FATAL_ERROR "Cannot find ascendc_kernel_cmake under ${ASCEND_HOME_PATH}")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

find_program(PYTHON_EXECUTABLE NAMES python3 python REQUIRED)
execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" -c
        "import os,sysconfig,torch,torch_npu; print('|'.join((os.path.dirname(torch.__file__),os.path.dirname(torch_npu.__file__),str(torch.compiled_with_cxx11_abi()),sysconfig.get_path('include'))))"
    RESULT_VARIABLE PY_ENV_STATUS
    OUTPUT_VARIABLE PY_ENV
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT PY_ENV_STATUS EQUAL 0)
    message(FATAL_ERROR "${PYTHON_EXECUTABLE} must provide torch and torch_npu")
endif()
string(REPLACE "|" ";" PY_ENV "${PY_ENV}")
list(GET PY_ENV 0 TORCH_DIR)
list(GET PY_ENV 1 TORCH_NPU_DIR)
list(GET PY_ENV 2 TORCH_CXX11_ABI)
list(GET PY_ENV 3 PYTHON_INCLUDE_DIR)

if(TORCH_CXX11_ABI STREQUAL "True")
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
else()
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()
add_compile_options(-O3 -fPIC -fstack-protector-strong)

ascendc_library(fused_qk_rope_cache_device STATIC
    op_kernel/fused_qk_rope_cache.cpp
    op_kernel/fused_qkv_rope_cache.cpp
)

set(PY_PACKAGE_DIR
    "${PROJECT_SOURCE_DIR}/python/fused_qk_rope_cache_ascendc/fused_qk_rope_cache_ascendc")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PY_PACKAGE_DIR}/lib")
add_library(fused_qk_rope_cache_ascendc SHARED
    csrc/fused_qk_rope_cache_host.cpp
    csrc/fused_qkv_rope_cache_host.cpp
)
target_link_libraries(fused_qk_rope_cache_ascendc PRIVATE
    fused_qk_rope_cache_device
    torch_npu ascendcl tiling_api nnopbase opapi register platform ascendalog dl
)
target_link_directories(fused_qk_rope_cache_ascendc PRIVATE
    "${TORCH_DIR}/lib"
    "${TORCH_NPU_DIR}/lib"
)
target_include_directories(fused_qk_rope_cache_ascendc PRIVATE
    "${TORCH_DIR}/include"
    "${TORCH_DIR}/include/torch/csrc/api/include"
    "${TORCH_NPU_DIR}/include"
    "${TORCH_NPU_DIR}/include/third_party/acl/inc"
    "${ASCEND_INCLUDE_DIR}"
    "${ASCEND_INCLUDE_DIR}/external"
    "${ASCEND_INCLUDE_DIR}/experiment/platform"
    "${ASCEND_INCLUDE_DIR}/experiment/runtime"
    "${PYTHON_INCLUDE_DIR}"
)
