# FindPETSc.cmake — locate PETSc for CSR4MPI.
# Strategies (in order):
#   1. pkg-config (module "PETSc" or "petsc")
#   2. PETSC_DIR / $ENV{PETSC_DIR} with include/petscversion.h
# Sets: PETSC_FOUND, PETSC_INCLUDE_DIRS, PETSC_LIBRARIES, PETSC_VERSION
#
# This is minimal on purpose: CSR4MPI only needs the C API of Mat/Vec/KSP/PC.

find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
    set(_PETSC_MODULES PETSc petsc PETSc3 petsc3
        petsc-dmo petsc-dso petsc-dto petsc-cmo petsc-cso petsc-cto)
    foreach(_mod ${_PETSC_MODULES})
        if(NOT PETSC_FOUND)
            pkg_check_modules(PETSC QUIET ${_mod})
        endif()
    endforeach()
endif()

if(NOT PETSC_FOUND)
    set(_PETSC_HINTS
        ${PETSC_DIR} $ENV{PETSC_DIR}
        ${PETSC_DIR}/lib/petsc $ENV{PETSC_DIR}/lib/petsc
        /usr/lib/petsc /usr/local/petsc)
    find_path(PETSC_INCLUDE_DIR petscversion.h
        HINTS ${_PETSC_HINTS}
        PATH_SUFFIXES include)
    if(PETSC_INCLUDE_DIR)
        set(PETSC_INCLUDE_DIRS ${PETSC_INCLUDE_DIR})
        # PETSc installs libs under $prefix/lib (often lib/petsc/lib on Debian).
        get_filename_component(_PETSC_ROOT "${PETSC_INCLUDE_DIR}/.." ABSOLUTE)
        find_library(PETSC_LIB petsn
            HINTS ${_PETSC_ROOT} ${_PETSC_ROOT}/lib ${_PETSC_ROOT}/lib/petsc ${_PETSC_ROOT}/lib/petsc/lib
            PATH_SUFFIXES lib)
        if(NOT PETSC_LIB)
            find_library(PETSC_LIB petsc
                HINTS ${_PETSC_ROOT}/lib ${_PETSC_ROOT}/lib/petsc ${_PETSC_ROOT}/lib/petsc/lib)
        endif()
        if(PETSC_LIB)
            set(PETSC_LIBRARIES ${PETSC_LIB})
            set(PETSC_FOUND TRUE)
            if(EXISTS "${PETSC_INCLUDE_DIR}/petscversion.h")
                file(STRINGS "${PETSC_INCLUDE_DIR}/petscversion.h" _ver
                    REGEX "#define PETSC_VERSION_MAJOR|#define PETSC_VERSION_MINOR")
                set(PETSC_VERSION "unknown")
            endif()
        endif()
    endif()
endif()

include(FindPackageHandleStandardArgs)
if(PETSC_FOUND)
    find_package_handle_standard_args(PETSc
        REQUIRED_VARS PETSC_LIBRARIES PETSC_INCLUDE_DIRS)
endif()

mark_as_advanced(PETSC_INCLUDE_DIRS PETSC_LIBRARIES)
