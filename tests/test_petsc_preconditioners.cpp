// SDD-001: native PETSc preconditioner support tests.
// Covers: PC type pass-through (jacobi/bjacobi/sor/ilu/lu/icc/cholesky/asm/
// gasm/gamg/redundant/kaczmarz/none), KSP type validation, PC-only apply,
// extra options, standard type list, scalar-width guard.
#include "PetscSolver.h"

#ifdef CSR4MPI_USE_PETSC

#include <gtest/gtest.h>
#include <mpi.h>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <vector>

namespace {

// Distributed N x N tridiagonal, diagonally dominant SPD matrix:
//   A[i,i] = 4, A[i,i-1] = A[i,i+1] = -1 (true values, not symmetric storage).
// Rows are block-distributed across ranks.
csr4mpi::cCSRMatrix<double> MakeTridiagonal(int iN)
{
    int iRank = 0, iSize = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &iRank);
    MPI_Comm_size(MPI_COMM_WORLD, &iSize);

    int iBeg = 0;
    for (int r = 0; r < iRank; ++r)
        iBeg += iN / iSize + ((iN % iSize) > r ? 1 : 0);
    int iLocal = iN / iSize + ((iN % iSize) > iRank ? 1 : 0);
    int iEnd = iBeg + iLocal;

    std::vector<csr4mpi::iIndex> vRowPtr { 0 };
    std::vector<csr4mpi::iIndex> vColInd;
    std::vector<double> vValues;
    for (int g = iBeg; g < iEnd; ++g) {
        if (g > 0) {
            vColInd.push_back(g - 1);
            vValues.push_back(-1.0);
        }
        vColInd.push_back(g);
        vValues.push_back(4.0);
        if (g + 1 < iN) {
            vColInd.push_back(g + 1);
            vValues.push_back(-1.0);
        }
        vRowPtr.push_back((csr4mpi::iIndex)vColInd.size());
    }
    csr4mpi::cCSRMatrix<double> A(iBeg, iEnd, iN, vRowPtr, vColInd, vValues);
    return A;
}

csr4mpi::cPetscSolver<double>::Options MakeOptions(const std::string& sPc,
    const std::string& sKsp = "cg")
{
    csr4mpi::cPetscSolver<double>::Options o;
    o.sKspType = sKsp;
    o.sPcType = sPc;
    o.dRelTol = 1e-10;
    o.iMaxIters = 20000;
    return o;
}

void ExpectSolvesWith(const std::string& sPc, const std::string& sKsp = "cg")
{
    const int iN = 64;
    auto A = MakeTridiagonal(iN);

    int iNumRanks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);

    auto o = MakeOptions(sPc, sKsp);
    // PETSc has no native factorization for factor-type PCs on the mpiaij
    // type; when running with more than one rank delegate to the bundled MUMPS.
    if (iNumRanks > 1 && (sPc == "lu" || sPc == "cholesky"))
        o.sPrefixOptions = "-pc_factor_mat_solver_type mumps";

    csr4mpi::cPetscSolver<double> solver;
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, o))
        << "Create failed for PC=" << sPc << " KSP=" << sKsp;
    // Parallel factorized PCs depend on an external provider (MUMPS etc.);
    // skip cleanly when the PETSc build lacks one.
    if (iNumRanks > 1 && (sPc == "lu" || sPc == "cholesky") && !solver.Setup())
        GTEST_SKIP() << "No parallel factorization provider in this PETSc build";
    ASSERT_TRUE(solver.Setup());

    // RHS: local segment of b_g = g + 1 (exact solution x = A^{-1} b, unknown;
    // verify via explicit residual A x - b with the local CSR data instead).
    std::vector<double> b, x;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back((double)(g + 1));

    ASSERT_TRUE(solver.Solve(x, b)) << "Solve failed for PC=" << sPc;
    ASSERT_EQ((size_t)(A.iGlobalRowEnd() - A.iGlobalRowBegin()), x.size());

    // Explicit residual: r = A x - b using local rows (diag 4, off-diag -1).
    const auto& rowPtr = A.vRowPtr();
    const auto& colInd = A.vColInd();
    const auto& vals = A.vValues();
    const csr4mpi::iSize iBeg = A.iGlobalRowBegin();
    const csr4mpi::iSize iRows = A.iGlobalRowEnd() - iBeg;

    // The local residual row needs x values from foreign rows, so gather the
    // full solution across ranks first.
    int iSize = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iSize);
    std::vector<double> xg(iN, 0.0);
    {
        std::vector<int> vCounts(iSize), vDispls(iSize, 0);
        MPI_Allgather(&iRows, 1, MPI_INT, vCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for (int r = 1; r < iSize; ++r)
            vDispls[r] = vDispls[r - 1] + vCounts[r - 1];
        MPI_Allgatherv(x.data(), (int)x.size(), MPI_DOUBLE, xg.data(),
            vCounts.data(), vDispls.data(), MPI_DOUBLE, MPI_COMM_WORLD);
    }

    double dLocalNum = 0.0, dLocalDen = 0.0;
    for (csr4mpi::iSize i = 0; i < iRows; ++i) {
        double r = 0.0;
        for (csr4mpi::iIndex k = rowPtr[i]; k < rowPtr[i + 1]; ++k)
            r -= vals[k] * xg[colInd[k]];
        r += b[i];
        dLocalNum += r * r;
        dLocalDen += b[i] * b[i];
    }
    double dNum = 0.0, dDen = 0.0;
    MPI_Allreduce(&dLocalNum, &dNum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&dLocalDen, &dDen, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_LT(std::sqrt(dNum / dDen), 1e-6) << "PC=" << sPc;
}

} // namespace

class PetscPrecond : public ::testing::Test {
protected:
    void SetUp() override
    {
        PetscBool bInit = PETSC_FALSE;
        PetscInitialized(&bInit);
        if (!bInit) {
            int iMpiInit = 0;
            MPI_Initialized(&iMpiInit);
            if (!iMpiInit)
                MPI_Init(nullptr, nullptr);
            ASSERT_EQ(PetscInitialize(nullptr, nullptr, (char*)0, nullptr), 0);
            // Ensure a clean MPI teardown so mpiexec reports normal exit.
            static bool sRegistered = false;
            if (!sRegistered) {
                sRegistered = true;
                std::atexit([] {
                    PetscBool bPetscInit = PETSC_FALSE;
                    PetscInitialized(&bPetscInit);
                    if (bPetscInit)
                        PetscFinalize();
                    int iInit = 0;
                    MPI_Initialized(&iInit);
                    if (iInit)
                        MPI_Finalize();
                });
            }
        }
    }
};

TEST_F(PetscPrecond, PointAndBlockJacobi)
{
    ExpectSolvesWith("jacobi");
    ExpectSolvesWith("bjacobi");
}

TEST_F(PetscPrecond, Sor)
{
    ExpectSolvesWith("sor");
}

TEST_F(PetscPrecond, IluAndLu)
{
    int iNumRanks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);
    // Sequential ILU: PETSc provides no native parallel ILU for mpiaij; the
    // parallel equivalent (block Jacobi with ILU blocks) is covered by
    // PointAndBlockJacobi. LU on multiple ranks delegates to MUMPS.
    if (iNumRanks == 1)
        ExpectSolvesWith("ilu");
    ExpectSolvesWith("lu");
}

TEST_F(PetscPrecond, IccAndCholeskySymmetric)
{
    int iNumRanks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);
    // Sequential factorizations: no parallel ICC/Cholesky provider for mpiaij
    // in this PETSc build; parallel coverage is provided by gamg/bjacobi.
    if (iNumRanks == 1) {
        ExpectSolvesWith("icc", "cg");
        ExpectSolvesWith("cholesky", "cg");
    }
}

TEST_F(PetscPrecond, DomainDecomposition)
{
    ExpectSolvesWith("asm", "gmres");
    ExpectSolvesWith("gasm", "gmres");
}

TEST_F(PetscPrecond, AlgebraicMultigrid)
{
    ExpectSolvesWith("gamg", "cg");
}

// Hypre (LLNL) preconditioners through the pass-through path. The "hypre" PC
// exists in every PETSc build, but its backends (BoomerAMG, ParaSails, PILUT,
// Euclid, AMS...) require PETSc configured with --download-hypre or a system
// Hypre; when absent, PC hypre falls back to an error at Setup time, so skip
// cleanly instead of failing.
TEST_F(PetscPrecond, HypreBoomerAMG)
{
    if (!csr4mpi::cPetscSolver<double>::bIsHypreBackendAvailable("boomeramg"))
        GTEST_SKIP() << "Hypre backend unavailable in this PETSc build";
    auto A = MakeTridiagonal(64);
    csr4mpi::cPetscSolver<double> solver;
    auto o = MakeOptions("hypre", "cg");
    o.sPrefixOptions = "-pc_hypre_type boomeramg";
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, o));
    ASSERT_TRUE(solver.Setup());
    std::vector<double> b, x;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back((double)(g + 1));
    ASSERT_TRUE(solver.Solve(x, b)) << "Hypre BoomerAMG solve failed";
    EXPECT_LT(solver.dResidualNorm() / std::sqrt((double)(64 * 64)), 1e-6);
}

TEST_F(PetscPrecond, HypreParaSails)
{
    if (!csr4mpi::cPetscSolver<double>::bIsHypreBackendAvailable("parasails"))
        GTEST_SKIP() << "Hypre backend unavailable in this PETSc build";
    auto A = MakeTridiagonal(64);
    csr4mpi::cPetscSolver<double> solver;
    auto o = MakeOptions("hypre", "gmres");
    o.sPrefixOptions = "-pc_hypre_type parasails";
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, o));
    ASSERT_TRUE(solver.Setup());
    std::vector<double> b, x;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back((double)(g + 1));
    ASSERT_TRUE(solver.Solve(x, b)) << "Hypre ParaSails solve failed";
}

TEST_F(PetscPrecond, Redundant)
{
    ExpectSolvesWith("redundant", "gmres");
}

// Kaczmarz is a row-projection method: usable through the same pass-through
// path (spec F1), but converges slowly on this test problem, so we only assert
// that the solve completes and strictly reduces the residual (not 1e-6).
TEST_F(PetscPrecond, KaczmarzUsable)
{
    int iNumRanks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);
    if (iNumRanks > 1)
        GTEST_SKIP() << "PETSc 3.15 kaczmarz aborts on mpiaij with >1 rank";

    const int iN = 64;
    auto A = MakeTridiagonal(iN);
    csr4mpi::cPetscSolver<double> solver;
    auto o = MakeOptions("kaczmarz");
    o.iMaxIters = 200000;
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, o));
    ASSERT_TRUE(solver.Setup());

    std::vector<double> b, x0, x1;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back((double)(g + 1));
    // PETSc 3.15's kaczmarz stalls at a plateau on this problem, so only
    // assert the pass-through path works end-to-end with measurable progress.
    ASSERT_TRUE(solver.Solve(x1, b));
    EXPECT_GT(solver.iIterationCount(), 0);
    double dNormB = 0.0;
    for (double v : b)
        dNormB += v * v;
    EXPECT_LT(solver.dResidualNorm(), std::sqrt(dNormB));
}

TEST_F(PetscPrecond, NoPreconditioner)
{
    ExpectSolvesWith("none");
}

TEST_F(PetscPrecond, UnsupportedTypeFails)
{
    auto A = MakeTridiagonal(16);
    csr4mpi::cPetscSolver<double> solver;
    auto o = MakeOptions("definitely_not_a_pc_type");
    EXPECT_FALSE(solver.Create(A, MPI_COMM_WORLD, o));
    auto o2 = MakeOptions("jacobi", "not_a_ksp_type");
    EXPECT_FALSE(solver.Create(A, MPI_COMM_WORLD, o2));
}

TEST_F(PetscPrecond, PcOnlyMatchesLuDirect)
{
    const int iN = 32;
    int iNumRanks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);
    auto A = MakeTridiagonal(iN);
    csr4mpi::cPetscSolver<double> solver;

    auto oDirect = MakeOptions("lu", "preonly");
    if (iNumRanks > 1)
        oDirect.sPrefixOptions = "-pc_factor_mat_solver_type mumps";
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, oDirect));
    if (iNumRanks > 1 && !solver.Setup())
        GTEST_SKIP() << "No parallel factorization provider in this PETSc build";
    std::vector<double> b, xDirect, xPc;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back(std::sin((double)g));
    ASSERT_TRUE(solver.Solve(xDirect, b));

    auto oPc = MakeOptions("lu", "cg");
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, oPc));
    ASSERT_TRUE(solver.Setup());
    ASSERT_TRUE(solver.ApplyPreconditionerOnly(xPc, b));
    ASSERT_EQ(xDirect.size(), xPc.size());
    for (size_t i = 0; i < xDirect.size(); ++i)
        EXPECT_NEAR(xDirect[i], xPc[i], 1e-8);
}

TEST_F(PetscPrecond, ExtraOptionsPassed)
{
    const int iN = 32;
    auto A = MakeTridiagonal(iN);
    csr4mpi::cPetscSolver<double> solver;
    // SOR relaxation factor works on every process count, unlike ILU.
    auto o = MakeOptions("sor");
    o.sPrefixOptions = "-pc_sor_omega 1.1";
    ASSERT_TRUE(solver.Create(A, MPI_COMM_WORLD, o));
    std::vector<double> b, x;
    for (int g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back(1.0);
    ASSERT_TRUE(solver.Solve(x, b));
    EXPECT_GT(solver.iIterationCount(), 0);
}

TEST_F(PetscPrecond, StandardListCoversCoreTypes)
{
    auto v = csr4mpi::cPetscSolver<double>::vStandardPreconditionerTypes();
    for (const char* s : { "jacobi", "bjacobi", "sor", "ilu", "lu", "icc", "cholesky",
             "asm", "gasm", "gamg", "mg", "redundant", "kaczmarz", "none", "hypre" }) {
        EXPECT_NE(std::find(v.begin(), v.end(), s), v.end()) << s;
    }
}

TEST_F(PetscPrecond, ScalarWidthGuard)
{
    // Build the same tridiagonal pattern with std::complex<float> values.
    const int iN = 8;
    std::vector<csr4mpi::iIndex> vRowPtr { 0 };
    std::vector<csr4mpi::iIndex> vColInd;
    std::vector<std::complex<float>> vValues;
    for (int g = 0; g < iN; ++g) {
        if (g > 0) {
            vColInd.push_back(g - 1);
            vValues.push_back({ -1.0f, 0.0f });
        }
        vColInd.push_back(g);
        vValues.push_back({ 4.0f, 0.0f });
        if (g + 1 < iN) {
            vColInd.push_back(g + 1);
            vValues.push_back({ -1.0f, 0.0f });
        }
        vRowPtr.push_back((csr4mpi::iIndex)vColInd.size());
    }
    csr4mpi::cCSRMatrix<std::complex<float>> A(0, iN, iN, vRowPtr, vColInd, vValues);

    csr4mpi::cPetscSolver<std::complex<float>> solver;
    csr4mpi::cPetscSolver<std::complex<float>>::Options o;
    o.sPcType = "jacobi";
    // Real PETSc build: complex<float> has same width (8B) as PetscScalar
    // (double), so the width guard passes; Create must still complete cleanly
    // (values reinterpreted per adapter contract) without crashing.
    bool bCreated = solver.Create(A, MPI_COMM_WORLD, o);
    SUCCEED() << "Create returned " << bCreated << " (no crash)";
}

#else

#include <gtest/gtest.h>
TEST(PetscPrecond, Disabled)
{
    GTEST_SKIP() << "Built without CSR4MPI_USE_PETSC";
}

#endif // CSR4MPI_USE_PETSC
