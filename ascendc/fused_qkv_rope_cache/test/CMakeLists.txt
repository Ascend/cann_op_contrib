cmake_minimum_required(VERSION 3.16)
project(fused_qk_rope_cache_cpu CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(INSTALL_PATH /usr/local/Ascend/cann CACHE PATH "CANN package path")

list(APPEND CMAKE_PREFIX_PATH "${INSTALL_PATH}/tools/tikicpulib/lib/cmake")
find_package(tikicpulib REQUIRED)

function(add_cpu_test name dtype_dtype qtype extra_defs)
    add_executable(${name}
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/fused_qk_rope_cache.cpp
    )
    target_compile_definitions(${name} PRIVATE DTYPE_QKV=${dtype_dtype} QTYPE=${qtype} ${extra_defs})
    target_include_directories(${name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${INSTALL_PATH}/include
    )
    target_link_libraries(${name} PRIVATE
        tikicpulib::ascend910B1
        ascendcl
    )
    # The tiling data migration uses uint64_t<->uint32_t type-punning via the
    # auto-generated Init function; disable strict aliasing to match the device
    # build and avoid miscompiled reads.
    target_compile_options(${name} PRIVATE -g -fno-strict-aliasing)
endfunction()

add_cpu_test(fused_qk_rope_cache_cpu half half "")
# bf16: the kernel upcasts to fp32 before any vector arithmetic (the vector
# unit has no bf16 Mul/Add/Muls on dav-c220), so bf16 only changes the Cast
# in/out path and is fully supported.
add_cpu_test(fused_qk_rope_cache_cpu_bf16 bfloat16_t bfloat16_t DTYPE_BF16)