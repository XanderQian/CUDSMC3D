cmake_minimum_required(VERSION 3.22)
# Set the local default before project() chooses nvcc's compiler default.
# On A100 use -DCMAKE_CUDA_ARCHITECTURES=80 or CUDAARCHS=80.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "70;75")
endif()
project(CUDSMC3D LANGUAGES C CXX CUDA)

# ---------------------------------------------------------------- standards
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Older CMake NVIDIA compiler tables stop at CUDA 17.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
endif()
set(CMAKE_CUDA_STANDARD 20)             # CUDA 12.8 device code max
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------- packages
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)
find_package(yaml-cpp REQUIRED)
set(HDF5_PREFER_PARALLEL TRUE)
# Use the MPI wrapper on PATH even if a serial HDF5 config is also installed.
if(NOT HDF5_DIR)
    set(HDF5_NO_FIND_PACKAGE_CONFIG_FILE TRUE)
endif()
find_package(HDF5 REQUIRED COMPONENTS C)
if(NOT HDF5_IS_PARALLEL)
    message(FATAL_ERROR "HDF5 must be built with parallel (MPI) support")
endif()

# NCCL: optional but expected (conda-forge package in the hpc env)
option(DSMC_WITH_NCCL "use NCCL for intra-node GPU-direct particle exchange" ON)
find_library(NCCL_LIBRARY NAMES nccl)
find_path(NCCL_INCLUDE_DIR NAMES nccl.h)
if(DSMC_WITH_NCCL AND NCCL_LIBRARY AND NCCL_INCLUDE_DIR)
    message(STATUS "NCCL found: ${NCCL_LIBRARY}")
    set(DSMC_NCCL_ENABLED ON)
else()
    message(WARNING "NCCL not found — MPI exchange only")
    set(DSMC_NCCL_ENABLED OFF)
endif()

# ---------------------------------------------------------------- targets
add_library(dsmc_kernels STATIC
    src/cuda/GasDynamicsKernels.cu
    src/cuda/ClusterKineticsKernels.cu
    src/cuda/AxisymmetricKernels.cu)
target_include_directories(dsmc_kernels PUBLIC src)
target_link_libraries(dsmc_kernels PUBLIC CUDA::cudart)
target_compile_options(dsmc_kernels PRIVATE
    $<$<CONFIG:Release>:-O3> -lineinfo --expt-relaxed-constexpr)

add_library(dsmc_io STATIC
    src/axisymmetry/AxisymmetricDomain.cpp
    src/io/SimulationConfig.cpp
    src/io/ParallelHdf5Writer.cpp
    src/geometry/ThermalConductionMesh.cpp)
target_include_directories(dsmc_io PUBLIC src)
target_link_libraries(dsmc_io PUBLIC
    dsmc_kernels yaml-cpp MPI::MPI_CXX ${HDF5_C_LIBRARIES})
target_include_directories(dsmc_io PRIVATE ${HDF5_INCLUDE_DIRS})

add_executable(dsmc src/main.cpp)
target_include_directories(dsmc PRIVATE src ${HDF5_INCLUDE_DIRS})
target_link_libraries(dsmc PRIVATE
    dsmc_kernels dsmc_io yaml-cpp MPI::MPI_CXX CUDA::cudart
    ${HDF5_C_LIBRARIES})
if(DSMC_NCCL_ENABLED)
    target_compile_definitions(dsmc PRIVATE DSMC_WITH_NCCL)
    target_compile_definitions(dsmc_kernels PRIVATE DSMC_WITH_NCCL)
    target_include_directories(dsmc PRIVATE ${NCCL_INCLUDE_DIR})
    target_link_libraries(dsmc PRIVATE ${NCCL_LIBRARY})
endif()

# ---------------------------------------------------------------- tests
include(CTest)
if(NOT BUILD_TESTING)
    return()
endif()
find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
    message(STATUS "Catch2 v3 not found, building the solver only")
    return()
endif()
include(Catch)

add_executable(dsmc_tests
    tests/test_core.cpp tests/test_grid.cpp
    tests/test_config.cpp tests/test_surf.cpp tests/test_gpu.cpp
    tests/test_pp.cpp tests/test_balance.cpp tests/test_cond.cpp
    tests/test_cluster.cpp tests/test_axisymmetric.cpp)
target_include_directories(dsmc_tests PRIVATE src ${HDF5_INCLUDE_DIRS})
target_link_libraries(dsmc_tests PRIVATE
    dsmc_kernels dsmc_io yaml-cpp MPI::MPI_CXX CUDA::cudart
    Catch2::Catch2WithMain)
add_dependencies(dsmc_tests dsmc)
target_compile_definitions(dsmc_tests PRIVATE DSMC_EXECUTABLE="$<TARGET_FILE:dsmc>")
catch_discover_tests(dsmc_tests)

add_executable(dsmc_mpi_tests tests/test_exchange_mpi.cpp)
target_include_directories(dsmc_mpi_tests PRIVATE src)
target_link_libraries(dsmc_mpi_tests PRIVATE
    dsmc_kernels MPI::MPI_CXX CUDA::cudart Catch2::Catch2WithMain)
if(DSMC_NCCL_ENABLED)
    target_compile_definitions(dsmc_mpi_tests PRIVATE DSMC_WITH_NCCL)
    target_include_directories(dsmc_mpi_tests PRIVATE ${NCCL_INCLUDE_DIR})
    target_link_libraries(dsmc_mpi_tests PRIVATE ${NCCL_LIBRARY})
endif()
# OMPI_MCA_opal_cuda_support=1 lets the MpiCuda route test exercise real
# device-pointer Sendrecv; without it the test skips itself.
catch_discover_tests(dsmc_mpi_tests
    PROPERTIES ENVIRONMENT "OMPI_MCA_opal_cuda_support=1")
