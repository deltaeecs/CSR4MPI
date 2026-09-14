set(SRC_LIST
    CSRMatrix.cpp
    Distribution.cpp
    CommPattern.cpp
    MumpsAdapter.cpp
    CSRComm.cpp
    Operations.cpp
    BlasAdapter.cpp
    MatrixMarketLoader.cpp
    DistributedOps.cpp
)

add_library(csr4mpi STATIC ${SRC_LIST})
target_include_directories(csr4mpi PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include)

# CSR4MPI_VALUE_TYPE is no longer needed - all types are templated and compiled into headers
if(CSR4MPI_ENABLE_BLAS)
    target_compile_definitions(csr4mpi PUBLIC CSR4MPI_USE_BLAS)
endif()

find_package(MPI REQUIRED)
target_compile_definitions(csr4mpi PUBLIC CSR4MPI_USE_MPI)
target_link_libraries(csr4mpi PUBLIC MPI::MPI_CXX)

if(CSR4MPI_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(csr4mpi PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(csr4mpi PUBLIC CSR4MPI_USE_OPENMP)
endif()

# Optional PETSc support: native preconditioner/solver integration.
option(CSR4MPI_ENABLE_PETSC "Enable PETSc preconditioner/solver integration" OFF)
if(CSR4MPI_ENABLE_PETSC)
    list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../cmake)
    find_package(PETSc REQUIRED)
    target_include_directories(csr4mpi PUBLIC ${PETSC_INCLUDE_DIRS})
    target_link_directories(csr4mpi PUBLIC ${PETSC_LIBRARY_DIRS})
    target_link_libraries(csr4mpi PUBLIC ${PETSC_LIBRARIES})
    target_compile_definitions(csr4mpi PUBLIC CSR4MPI_USE_PETSC)
endif()