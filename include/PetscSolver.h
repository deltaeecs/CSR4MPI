#pragma once

// Native PETSc preconditioner support for CSR4MPI.
//
// cPetscSolver<Scalar> wraps a PETSc KSP whose PC can be ANY preconditioner
// type registered with PETSc (jacobi, bjacobi, sor, ilu, lu, icc, cholesky,
// asm, gasm, gamg, mg, redundant, kaczmarz, hypre/ML if compiled in, ...).
// Types are passed through as strings so no enum needs to track PETSc.

#include <string>
#include <vector>

// Compatibility: the CMake option CSR4MPI_USE_PETSC must activate the legacy
// DCNOVA_USE_PETSC guards in PetscAdapter.h, so define it BEFORE any includes.
#if defined(CSR4MPI_USE_PETSC) && !defined(DCNOVA_USE_PETSC)
#define DCNOVA_USE_PETSC
#endif

// Some packaged PETSc builds (e.g. MSYS2 mingw-w64 3.23) ship petscmacros.h
// that references PETSC_FUNCTION_NAME_CXX and PETSC_CXX_RESTRICT without
// defining either. This must be fixed before the FIRST petsc header is
// included (also via PetscAdapter.h).
#if defined(__cplusplus) && !defined(PETSC_FUNCTION_NAME_CXX)
#if defined(__GNUC__)
#define PETSC_FUNCTION_NAME_CXX __PRETTY_FUNCTION__
#else
#define PETSC_FUNCTION_NAME_CXX __func__
#endif
#endif
#if defined(__cplusplus) && !defined(PETSC_CXX_RESTRICT)
#if defined(__GNUC__)
#define PETSC_CXX_RESTRICT __restrict__
#else
#define PETSC_CXX_RESTRICT
#endif
#endif

#include "CSRMatrix.h"
#include "PetscAdapter.h"

#ifdef DCNOVA_USE_PETSC
#include "petscksp.h"

namespace csr4mpi {

template <typename Scalar>
class cPetscSolver {
#ifdef DCNOVA_USE_PETSC
    // Same width guard as cPetscAdapter: a reinterpret_cast between Scalar and
    // PetscScalar is only valid when their sizes match exactly.
    static bool CheckScalarCompatible()
    {
        if (sizeof(Scalar) != sizeof(PetscScalar)) {
            PetscError(PETSC_COMM_SELF, 1, __func__, __FILE__, PETSC_ERR_ARG_WRONG,
                PETSC_ERROR_INITIAL,
                "cPetscSolver: sizeof(Scalar)=%d != sizeof(PetscScalar)=%d; "
                "this PETSc build cannot represent this scalar type",
                (int)sizeof(Scalar), (int)sizeof(PetscScalar));
            return false;
        }
        return true;
    }
#endif

public:
    struct Options {
        std::string sKspType;   // "" = PETSc default (cg). e.g. "cg", "gmres", "preonly"
        std::string sPcType;    // "" = PETSc default. ANY PETSc PC type string.
        double dRelTol = 1e-8;
        double dAbsTol = 1e-50;
        int iMaxIters = 10000;
        // Additional "-key value" options handed to KSPSetOptions, e.g.
        // "-pc_ilu_levels 2 -pc_gamg_type agg". Keys are prefixed automatically.
        std::string sPrefixOptions;
    };

    cPetscSolver() = default;
    ~cPetscSolver() { Destroy(); }

    cPetscSolver(const cPetscSolver&) = delete;
    cPetscSolver& operator=(const cPetscSolver&) = delete;

    bool IsValid() const { return m_pKsp != nullptr; }
    KSP ksp() const { return m_pKsp; }
    PC pc() const
    {
        PC pPc = nullptr;
        if (m_pKsp)
            KSPGetPC(m_pKsp, &pPc);
        return pPc;
    }
    Mat mat() const { return m_pMat; }

    // Build a KSP for the distributed (or sequential) CSR matrix.
    bool Create(const cCSRMatrix<Scalar>& A, MPI_Comm comm, const Options& o)
    {
        Destroy();
        if (!CheckScalarCompatible())
            return false;

        // Validate type strings up-front on MPI_COMM_SELF so an invalid type
        // fails cleanly at any process count (PCSetType/KSPSetType on the
        // caller's communicator aborts the job when its size is > 1).
        if (!o.sPcType.empty() && !bIsPreconditionerTypeAvailable(o.sPcType))
            return false;
        if (!o.sKspType.empty() && !bIsKspTypeAvailable(o.sKspType))
            return false;

        PetscBool bInitialized = PETSC_FALSE;
        PetscInitialized(&bInitialized);
        if (!bInitialized)
            return false;

        if (!cPetscAdapter<Scalar>::CreateMat(A, &m_pMat, comm))
            return false;

        PetscErrorCode ierr;
        ierr = KSPCreate(comm, &m_pKsp);
        if (ierr)
            return Fail();

        // Extra options first, so explicit types/tolerances below win.
        if (!o.sPrefixOptions.empty()) {
            std::string sOpts = o.sPrefixOptions;
            ierr = PetscOptionsInsertString(nullptr, sOpts.c_str());
            if (ierr)
                return Fail();
        }

        ierr = KSPSetOperators(m_pKsp, m_pMat, m_pMat);
        if (ierr)
            return Fail();

        if (!o.sKspType.empty()) {
            ierr = KSPSetType(m_pKsp, o.sKspType.c_str());
            if (ierr)
                return Fail();
        }

        if (!o.sPcType.empty()) {
            PC pPc = nullptr;
            ierr = KSPGetPC(m_pKsp, &pPc);
            if (ierr)
                return Fail();
            ierr = PCSetType(pPc, o.sPcType.c_str());
            if (ierr)
                return Fail();
        }

        ierr = KSPSetTolerances(m_pKsp, o.dRelTol, o.dAbsTol, PETSC_DEFAULT, o.iMaxIters);
        if (ierr)
            return Fail();

        ierr = KSPSetFromOptions(m_pKsp);
        if (ierr)
            return Fail();
        return true;
    }

    // Factor/preconditioner construction (required before PCApply).
    bool Setup()
    {
        if (!m_pKsp)
            return false;
        return KSPSetUp(m_pKsp) == 0;
    }

    // Full KSP solve. xLocal must be sized to the local row count (or resized).
    bool Solve(std::vector<Scalar>& xLocal, const std::vector<Scalar>& bLocal)
    {
        if (!m_pKsp)
            return false;
        Vec x, b;
        if (!CreateVecs(&x, &b))
            return false;

        PetscScalar* bx;
        PetscErrorCode ierr = VecGetArrayWrite(b, &bx);
        if (!ierr) {
            CopyToPetsc(bLocal, bx);
            VecRestoreArrayWrite(b, &bx);
        }
        ierr = VecSet(x, (PetscScalar)0);
        bool ok = (ierr == 0);
        if (ok) {
            ierr = KSPSolve(m_pKsp, b, x);
            ok = (ierr == 0);
        }
        if (ok) {
            PetscScalar* xx;
            ierr = VecGetArray(x, &xx);
            if (!ierr) {
                xLocal.resize(bLocal.size());
                CopyFromPetsc(xx, xLocal);
                VecRestoreArray(x, &xx);
            } else {
                ok = false;
            }
        }
        VecDestroy(&x);
        VecDestroy(&b);
        return ok;
    }

    // Apply only the preconditioner: x = M^{-1} b. Requires Setup() first.
    bool ApplyPreconditionerOnly(std::vector<Scalar>& xLocal, const std::vector<Scalar>& bLocal)
    {
        if (!m_pKsp)
            return false;
        PC pPc = pc();
        if (!pPc)
            return false;

        Vec x, b;
        if (!CreateVecs(&x, &b))
            return false;

        PetscScalar* bx;
        PetscErrorCode ierr = VecGetArrayWrite(b, &bx);
        if (!ierr) {
            CopyToPetsc(bLocal, bx);
            VecRestoreArrayWrite(b, &bx);
        }
        bool ok = (ierr == 0);
        if (ok) {
            ierr = PCApply(pPc, b, x);
            ok = (ierr == 0);
        }
        if (ok) {
            PetscScalar* xx;
            ierr = VecGetArray(x, &xx);
            if (!ierr) {
                xLocal.resize(bLocal.size());
                CopyFromPetsc(xx, xLocal);
                VecRestoreArray(x, &xx);
            } else {
                ok = false;
            }
        }
        VecDestroy(&x);
        VecDestroy(&b);
        return ok;
    }

    int iIterationCount() const
    {
        PetscInt n = -1;
        if (m_pKsp)
            KSPGetIterationNumber(m_pKsp, &n);
        return (int)n;
    }

    double dResidualNorm() const
    {
        PetscReal r = -1.0;
        if (m_pKsp)
            KSPGetResidualNorm(m_pKsp, &r);
        return (double)r;
    }

    void Destroy()
    {
        if (m_pKsp) {
            KSPDestroy(&m_pKsp);
            m_pKsp = nullptr;
        }
        if (m_pMat) {
            MatDestroy(&m_pMat);
            m_pMat = nullptr;
        }
    }

    // Curated list of the standard PETSc preconditioner types.
    static std::vector<std::string> vStandardPreconditionerTypes()
    {
        return { "none", "jacobi", "bjacobi", "sor", "lu", "shell", "eisenstat", "icc", "cholesky", "ilu", "spooles", "superlu_dist",
            "mumps", "gamg", "asm", "gasm", "mg", "redundant", "kaczmarz", "telescope",
            "pbjacobi", "mat", "hypre", "ml", "python", "pfmg", "syspfmg", "redistribute" };
    }

    // True when PETSc accepts the type string for a PC. Probed by setting the
    // type on a throwaway PC bound to MPI_COMM_SELF, so externally registered
    // types (hypre, ml, user shells) are covered as well. This probe is safe
    // at any process count, unlike PCSetType on a shared communicator (PETSc
    // aborts the job on errors when comm size > 1).
    static bool bIsPreconditionerTypeAvailable(const std::string& sPcType)
    {
        PC pPc = nullptr;
        if (PCCreate(MPI_COMM_SELF, &pPc))
            return false;
        PetscErrorCode ierr = PCSetType(pPc, sPcType.c_str());
        PCDestroy(&pPc);
        return ierr == 0;
    }

    // Same probe for KSP types (cg, gmres, preonly, ...).
    static bool bIsKspTypeAvailable(const std::string& sKspType)
    {
        KSP pKsp = nullptr;
        if (KSPCreate(MPI_COMM_SELF, &pKsp))
            return false;
        PetscErrorCode ierr = KSPSetType(pKsp, sKspType.c_str());
        KSPDestroy(&pKsp);
        return ierr == 0;
    }

    // True when this PETSc build actually contains the named Hypre backend
    // ("boomeramg", "euclid", "parasails", "ams", "pilut", "pfmg", ...).
    // PC type "hypre" registers in every build, but some builds (e.g. MSYS2
    // without hypre) do not even export PCHYPRESetType, so the probe sets the
    // backend through the options database on a prefixed throwaway solver
    // bound to MPI_COMM_SELF — no compile-time Hypre symbols required.
    static bool bIsHypreBackendAvailable(const std::string& sHypreType)
    {
        if (!bIsPreconditionerTypeAvailable("hypre"))
            return false;

        // 2x2 SPD sequential matrix.
        PetscInt vIdx[2] = { 0, 1 };
        PetscScalar vVal[4] = { 4, -1, -1, 4 };
        Mat pMat = nullptr;
        if (MatCreate(MPI_COMM_SELF, &pMat))
            return false;
        MatSetSizes(pMat, 2, 2, 2, 2);
        MatSetType(pMat, MATSEQAIJ);
        MatSeqAIJSetPreallocation(pMat, 2, nullptr);
        MatSetOption(pMat, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
        MatSetValues(pMat, 2, vIdx, 2, vIdx, vVal, INSERT_VALUES);
        MatAssemblyBegin(pMat, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(pMat, MAT_FINAL_ASSEMBLY);

        KSP pKsp = nullptr;
        PetscErrorCode ierr = KSPCreate(MPI_COMM_SELF, &pKsp);
        if (!ierr) {
            ierr |= KSPSetOptionsPrefix(pKsp, "csr4mpi_probe_");
            ierr |= KSPSetOperators(pKsp, pMat, pMat);
        }
        if (!ierr) {
            const std::string sOpts = "-csr4mpi_probe_pc_type hypre -csr4mpi_probe_pc_hypre_type "
                + sHypreType;
            ierr |= PetscOptionsInsertString(nullptr, sOpts.c_str());
            ierr |= KSPSetFromOptions(pKsp);
        }
        if (!ierr)
            ierr = KSPSetUp(pKsp);
        if (pKsp)
            KSPDestroy(&pKsp);
        MatDestroy(&pMat);
        // Clean the probe options out of the global database so they can never
        // leak into user solvers.
        PetscOptionsClearValue(nullptr, "-csr4mpi_probe_pc_type");
        PetscOptionsClearValue(nullptr, "-csr4mpi_probe_pc_hypre_type");
        return ierr == 0;
    }

private:
    bool CreateVecs(Vec* x, Vec* b)
    {
        return MatCreateVecs(m_pMat, x, b) == 0; // x: columns, b: rows
    }

    static void CopyToPetsc(const std::vector<Scalar>& src, PetscScalar* dst)
    {
        for (size_t i = 0; i < src.size(); ++i)
            dst[i] = (PetscScalar)src[i];
    }

    static void CopyFromPetsc(const PetscScalar* src, std::vector<Scalar>& dst)
    {
        for (size_t i = 0; i < dst.size(); ++i)
            dst[i] = (Scalar)src[i];
    }

    bool Fail()
    {
        Destroy();
        return false;
    }

    KSP m_pKsp = nullptr;
    Mat m_pMat = nullptr;
};

} // namespace csr4mpi

#endif // DCNOVA_USE_PETSC
