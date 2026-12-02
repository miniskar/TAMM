cmake_minimum_required(VERSION ${CMAKE_VERSION})
project(TAMM VERSION ${PROJECT_VERSION} LANGUAGES CXX)
include(TargetMacros) #For cmsb_add_library

if(${PROJECT_NAME}_HAS_CUDA OR ${PROJECT_NAME}_HAS_HIP OR ${PROJECT_NAME}_HAS_DPCPP)
  set(tamm_gpu_INCS
    gpu_streams.hpp
    mr/gpu_memory_resource.hpp
    mr/pinned_memory_resource.hpp
    mr/per_device_resource.hpp
  )

  set(tamm_gpu_SRCS
    kernels/gpu_blas.cpp
    kernels/gpu_lapack.cpp
    kernels/gpu_permute.cpp
  )
  if(${PROJECT_NAME}_HAS_CUDA)
    # gpu_permute.cpp holds __global__ kernels + <<<>>> launches, so nvcc
    # (not the C++ compiler) must compile it even though it is a .cpp file.
    set_source_files_properties(kernels/gpu_permute.cpp PROPERTIES LANGUAGE CUDA)
  endif()
  # NOTE: hipcc compiles .cpp HIP code directly, and icpx compiles the SYCL
  # branch, so no LANGUAGE override is needed for HIP/DPCPP builds.
endif()

# USE_IRIS (top-level CMakeLists.txt, forwarded in TAMM_CXX_FLAGS with
# -DTAMM_IRIS_INCLUDE_DIR=<IRIS include dir>): the GPU permute as an IRIS task in CUDA builds
# (kernels/gpu_permute_iris.hpp).
set(TAMM_IRIS_INCLUDE_DIR)
if(${PROJECT_NAME}_HAS_CUDA AND " ${TAMM_CXX_FLAGS} " MATCHES " -DUSE_IRIS ")
  if(" ${TAMM_CXX_FLAGS} " MATCHES " -DTAMM_IRIS_INCLUDE_DIR=([^ ;]+)")
    set(TAMM_IRIS_INCLUDE_DIR "${CMAKE_MATCH_1}")
  endif()
  if(NOT EXISTS "${TAMM_IRIS_INCLUDE_DIR}/iris/iris_runtime.h")
    message(FATAL_ERROR "USE_IRIS: no iris/iris_runtime.h in TAMM_IRIS_INCLUDE_DIR "
                        "'${TAMM_IRIS_INCLUDE_DIR}' (from TAMM_CXX_FLAGS)")
  endif()
  message(STATUS "TAMM: GPU permute as IRIS tasks (IRIS headers in ${TAMM_IRIS_INCLUDE_DIR})")
  list(APPEND tamm_gpu_SRCS kernels/gpu_permute_iris.cpp)
  set_source_files_properties(kernels/gpu_permute_iris.cpp PROPERTIES
                              INCLUDE_DIRECTORIES "${TAMM_IRIS_INCLUDE_DIR}")
  # nvcc doesn't get TAMM_CXX_FLAGS: gpu_permute.cpp needs USE_IRIS for its hook.
  set_source_files_properties(kernels/gpu_permute.cpp PROPERTIES COMPILE_DEFINITIONS USE_IRIS)
endif()
if(${PROJECT_NAME}_HAS_DPCPP)
  list(APPEND tamm_gpu_INCS sycl_device.hpp)
endif()

#Add the current directory's sources to the list
set(TAMM_SRCS tamm.cpp errors.cpp index_space.cpp execution_context.cpp tensor_base.cpp tamm_linalg.cpp scalapack_grid.cpp kernels/cpu_blas.cpp "${tamm_gpu_SRCS}")

#Add the current directory's header files to the list
set(TAMM_INCLUDES
  rmm_memory_pool.hpp
    mr/device_memory_resource.hpp
    mr/stream_ordered_memory_resource.hpp
    mr/aligned.hpp
    mr/new_delete_resource.hpp
    mr/pool_memory_resource.hpp
    mr/host_memory_resource.hpp
    mr/coalescing_free_list.hpp
    mr/free_list.hpp
    atomic_counter.hpp
    work.hpp
    tamm.hpp
    types.hpp
    errors.hpp
    strong_num.hpp
    proc_grid.hpp
    boundvec.hpp
    index_space.hpp
    tiled_index_space.hpp
    index_space_interface.hpp
    attribute.hpp
    range.hpp
    ops.hpp
    scheduler.hpp
    local_tensor.hpp
    tensor.hpp
    tensor_impl.hpp
    tensor_base.hpp
    tensor_info.hpp
    distribution.hpp
    labeled_tensor.hpp
    execution_context.hpp
    dag_impl.hpp
    proc_group.hpp
    memory_manager.hpp
    memory_manager_ga.hpp
    memory_manager_local.hpp
    index_loop_nest.hpp
    utils.hpp
    tamm_io.hpp
    tamm_utils.hpp
    tamm_linalg.hpp
    scalapack_grid.hpp
    ga_over_upcxx.hpp
    eigen_utils.hpp
    eigen_includes.hpp
    runtime_engine.hpp
    block_buffer.hpp
    block_scratch.hpp
    lru_cache.hpp
    kernels/assign.hpp
    kernels/multiply.hpp
    kernels/tamm_blas.hpp
    kernels/gpu_permute.hpp
    kernels/gpu_permute_kernel.hpp
    kernels/gpu_permute_iris.hpp
    kernels/cpu_permute.hpp
    op_dag.hpp
    interfaces.hpp
    op_profiler.hpp
    mem_profiler.hpp
    op_attributes.hpp
    op_visitors.hpp
    scalar.hpp
    block_plan.hpp
    block_set_plan.hpp
    block_lambda_plan.hpp
    block_assign_plan.hpp
    block_mult_plan.hpp
    block_span.hpp
    blockops_cpu.hpp
    perm.hpp
    iteration.hpp
    index_permute.hpp
    blockops_blas.hpp
    tensor_variant.hpp
    op_executor.hpp
    symbol.hpp
    block_operations.hpp
    setop.hpp
    scanop.hpp
    mapop.hpp
    allocop.hpp
    deallocop.hpp
    addop.hpp
    multop.hpp
    lazy_tensor.hpp
    op_base.hpp
    label_translator.hpp
    opmin.hpp
    "${tamm_gpu_INCS}"
    # spin_tensor.hpp
   )

set(TAMM_CFLAGS )
set(TAMM_LFLAGS )

cmsb_add_library(tamm TAMM_SRCS TAMM_INCLUDES TAMM_CFLAGS TAMM_LFLAGS)

# The IRIS host2cuda launcher library for the permute, <prefix>/lib/tamm_permute.host2cuda.so
# and the block multiply (kernels/gpu_permute_iris.host2cuda.cu; IRIS_KERNEL_HOST2CUDA at run
# time). Hidden visibility:
# only the launchers are exported.
if(TAMM_IRIS_INCLUDE_DIR)
  add_library(tamm_permute_host2cuda SHARED kernels/gpu_permute_iris.host2cuda.cu)
  set_target_properties(tamm_permute_host2cuda PROPERTIES
    OUTPUT_NAME "tamm_permute.host2cuda" PREFIX "" SUFFIX ".so"
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Shared
    CUDA_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)
  target_include_directories(tamm_permute_host2cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${TAMM_IRIS_INCLUDE_DIR} $<TARGET_PROPERTY:tamm,INCLUDE_DIRECTORIES>)
  target_compile_definitions(tamm_permute_host2cuda PRIVATE USE_CUDA USE_IRIS)
  # block_multiply_host2cuda calls cuBLAS.
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(tamm_permute_host2cuda PRIVATE CUDA::cublas)
  add_dependencies(tamm tamm_permute_host2cuda)
  install(TARGETS tamm_permute_host2cuda LIBRARY DESTINATION lib)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/tamm_config.cmake)
