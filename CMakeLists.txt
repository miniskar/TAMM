cmake_minimum_required(VERSION 3.26.0)

include(FetchContent)

project(TAMM VERSION 0.0.0 LANGUAGES C CXX Fortran)
include(${PROJECT_SOURCE_DIR}/cmake/check_user_env.cmake)

find_package( CMakeBuild QUIET )

if( NOT ${CMakeBuild_FOUND} )
  if (NOT CMSB_TAG)
    set(CMSB_TAG main)
    if (ENABLE_DEV_MODE)
      set(CMSB_TAG main)
    endif()
  endif()

  if(ENABLE_OFFLINE_BUILD)
    FetchContent_Declare(
      CMakeBuild
      URL ${DEPS_LOCAL_PATH}/CMakeBuild
    )
  else()
    FetchContent_Declare(
      CMakeBuild
      GIT_REPOSITORY https://github.com/NWChemEx-Project/CMakeBuild.git
      GIT_TAG ${CMSB_TAG}
    )
  endif()

  FetchContent_MakeAvailable( CMakeBuild )
  set(CMSB_MACROS ${CMakeBuild_SOURCE_DIR}/cmake/macros)

  FetchContent_MakeAvailable( linalg-cmake-modules )
  set(CMSB_LAM_PATH ${linalg-cmake-modules_SOURCE_DIR})
endif()

set(CMSB_PROJECTS TAMM)

set(TAMM_DEPENDENCIES NJSON DOCTEST SPDLOG Eigen3)

if(NOT DEFINED USE_HDF5 OR USE_HDF5)
  list(APPEND TAMM_DEPENDENCIES HDF5)
endif()

if("${CMAKE_HOST_SYSTEM_NAME}" STREQUAL "Darwin")
  set (USE_LIBNUMA OFF)
  set (LINALG_VENDOR OpenBLAS)
elseif(NOT DEFINED USE_LIBNUMA OR USE_LIBNUMA)
  list(APPEND TAMM_DEPENDENCIES numactl)
endif()

if(TAMM_ENABLE_ELPA)
  list(APPEND TAMM_DEPENDENCIES ELPA)
endif()

if(USE_NWQSIM)
  list(APPEND TAMM_DEPENDENCIES NWQSim)
endif()

list(APPEND TAMM_DEPENDENCIES GlobalArrays) #BLAS LAPACK

if(TAMM_ENABLE_PYTHON)
  list(APPEND TAMM_DEPENDENCIES pybind11)
endif()

# Libint2, GauXC, FCI
if(DEFINED MODULES AND (NOT "${MODULES}" STREQUAL ""))
  list(TRANSFORM MODULES TOUPPER)
  list(APPEND TAMM_DEPENDENCIES EcpInt LibInt2 GauXC)
  message(STATUS "MODULES specified = ${MODULES}")
  if ("FCI" IN_LIST MODULES)
    list(APPEND TAMM_DEPENDENCIES MACIS)
  endif()
endif()

set(PRE_CONFIGURE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tamm_git.hpp.in")
set(POST_CONFIGURE_FILE "${CMAKE_CURRENT_BINARY_DIR}/stage/${CMAKE_INSTALL_PREFIX}/include/tamm/tamm_git.hpp")
set(GIT_IGNORE_UNTRACKED TRUE)
set(GIT_FAIL_IF_NONZERO_EXIT FALSE)
set(GIT_ONLY_TRACK_DIRS src)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_watcher.cmake)

# IRIS (-DUSE_IRIS=ON -DIRIS_ROOT=<iris install>): in CUDA builds, gpu::permute can run as an IRIS
# task (TAMM_IRIS_PERMUTE=1 at run time; src/tamm/kernels/gpu_permute_iris.hpp). CMakeBuild
# forwards only a fixed set of options to the inner TAMM build, so the define and IRIS's include
# directory travel in MODULE_CXX_FLAGS (-> TAMM_CXX_FLAGS, also exported to TAMM's users) and the
# library in TAMM_EXTRA_LIBS. The include directory goes as -DTAMM_IRIS_INCLUDE_DIR=<dir>, not -I:
# CMakeBuild hands TAMM's compile options to dependent builds as -D cache arguments, where a bare
# -I element corrupts the neighbouring variables. src/tamm/CMakeLists.txt adds it to the IRIS
# sources; TAMM's installed headers don't include IRIS's.
option(USE_IRIS "GPU permute as IRIS tasks (CUDA builds)" OFF)
if(USE_IRIS)
  if(NOT IRIS_ROOT AND DEFINED ENV{IRIS})
    set(IRIS_ROOT $ENV{IRIS})   # exported by <iris-install>/setup.source
  endif()
  if(NOT IRIS_ROOT OR NOT EXISTS "${IRIS_ROOT}/include/iris/iris_runtime.h")
    message(FATAL_ERROR "USE_IRIS=ON: set -DIRIS_ROOT=<iris install prefix> (containing include/iris/iris_runtime.h)")
  endif()
  find_library(IRIS_LIBRARY iris PATHS "${IRIS_ROOT}/lib" "${IRIS_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
  get_filename_component(IRIS_LIBDIR "${IRIS_LIBRARY}" DIRECTORY)
  message(STATUS "IRIS enabled: ${IRIS_ROOT} (${IRIS_LIBRARY})")
  list(APPEND MODULE_CXX_FLAGS -DUSE_IRIS -DTAMM_IRIS_INCLUDE_DIR=${IRIS_ROOT}/include)
  string(STRIP "${TAMM_EXTRA_LIBS} -Wl,-rpath,${IRIS_LIBDIR} ${IRIS_LIBRARY}" TAMM_EXTRA_LIBS)
endif()

set(BUILD_METHODS OFF)
set(TAMM_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/tamm)
set(TAMM_TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/)
set(TAMM_PYTHON_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/python)

if(NOT CMAKE_BUILD_TYPE)
  set (CMAKE_BUILD_TYPE Release)
endif()

build_cmsb_module(${CMAKE_CURRENT_LIST_DIR})
