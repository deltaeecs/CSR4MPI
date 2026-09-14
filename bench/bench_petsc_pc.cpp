// SDD-001 companion benchmark: PETSc preconditioner comparison under MPI.
// Builds a distributed 3D-ish (tridiagonal 2D-laplacian style) SPD matrix and
// times Solve() for a set of PC types, reporting wall time and iterations.
//
// Build with -DCSR4MPI_ENABLE_PETSC=ON. Run: mpiexec -n 4 csr4mpi_bench_petsc_pc [N]
#include "PetscSolver.h"

#ifdef CSR4MPI_USE_PETSC

#include <mpi.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using csr4mpi::cCSRMatrix;
using csr4mpi::cPetscSolver;
using csr4mpi::iIndex;
using csr4mpi::iSize;

// 5-point 2D Laplacian on a kGrid x kGrid domain, natural ordering,
// diagonally scaled to be well conditioned.
static cCSRMatrix<double> MakeLaplacian2D(iSize kGrid)
{
    int iRank = 0, iNumRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &iRank);
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);
    const iSize iN = kGrid * kGrid;

    iSize iBeg = 0;
    for (int r = 0; r < iRank; ++r)
        iBeg += iN / iNumRanks + ((iN % iNumRanks) > r ? 1 : 0);
    iSize iEnd = iBeg + iN / iNumRanks + ((iN % iNumRanks) > iRank ? 1 : 0);

    std::vector<iIndex> vRowPtr { 0 };
    std::vector<iIndex> vColInd;
    std::vector<double> vValues;
    vColInd.reserve((size_t)(iEnd - iBeg) * 5);
    for (iSize g = iBeg; g < iEnd; ++g) {
        iSize ix = g % kGrid, iy = g / kGrid;
        double dDiag = 4.0;
        // MatCreateMPIAIJWithArrays requires ascending column indices per row.
        const iSize vCand[5] = { g - kGrid, g - 1, g, g + 1, g + kGrid };
        for (int c = 0; c < 5; ++c) {
            iSize j = vCand[c];
            bool bValid = (j >= 0 && j < iN)
                && (c == 2 || (j == g - kGrid && iy > 0) || (j == g - 1 && ix > 0)
                    || (j == g + 1 && ix + 1 < kGrid) || (j == g + kGrid && iy + 1 < kGrid));
            if (!bValid)
                continue;
            vColInd.push_back(j);
            vValues.push_back(j == g ? dDiag : -1.0);
        }
        vRowPtr.push_back((iIndex)vColInd.size());
    }
    return cCSRMatrix<double>(iBeg, iEnd, iN, vRowPtr, vColInd, vValues);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    PetscInitialize(&argc, &argv, (char*)0, nullptr);

    int iRank = 0, iNumRanks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &iRank);
    MPI_Comm_size(MPI_COMM_WORLD, &iNumRanks);

    iSize kGrid = (argc > 1) ? (iSize)atoi(argv[1]) : 512; // N = kGrid^2
    const iSize iN = kGrid * kGrid;

    auto A = MakeLaplacian2D(kGrid);
    std::vector<double> b, x;
    for (iSize g = A.iGlobalRowBegin(); g < A.iGlobalRowEnd(); ++g)
        b.push_back(1.0);

    struct Case { const char* sPc; const char* sKsp; const char* sExtra; };
    const Case vCases[] = {
        { "jacobi", "cg", nullptr },
        { "bjacobi", "cg", nullptr },
        { "sor", "cg", nullptr },
        { "ilu", "cg", nullptr },
        { "lu", "preonly", nullptr },
        { "asm", "cg", "-pc_asm_overlap 1" },
        { "gasm", "cg", nullptr },
        { "gamg", "cg", "-pc_gamg_type agg" },
        { "hypre", "cg", "-pc_hypre_type boomeramg" },
        { "none", "cg", nullptr },
    };

    if (iRank == 0)
        std::printf("PETSc PC benchmark: N=%zu (%zux%zu grid), ranks=%d\n\n",
            (size_t)iN, (size_t)kGrid, (size_t)kGrid, iNumRanks);
    if (iRank == 0)
        std::printf("%-10s %-8s %12s %10s %14s\n", "PC", "KSP", "time_s", "iters", "rel_resid");

    for (const auto& c : vCases) {
        // PETSc has no native parallel ILU for mpiaij (bjacobi covers the
        // parallel use case); parallel LU needs an external provider.
        if (iNumRanks > 1 && std::string(c.sPc) == "ilu")
            continue;
        cPetscSolver<double>::Options o;
        o.sKspType = c.sKsp;
        o.sPcType = c.sPc;
        o.dRelTol = 1e-8;
        o.iMaxIters = 20000;
        std::string sExtra = c.sExtra ? c.sExtra : "";
        if (iNumRanks > 1 && std::string(c.sPc) == "lu")
            sExtra += " -pc_factor_mat_solver_type mumps";
        o.sPrefixOptions = sExtra;

        cPetscSolver<double> solver;
        if (!solver.Create(A, MPI_COMM_WORLD, o)) {
            if (iRank == 0) std::printf("%-10s %-8s %12s %10s %14s\n", c.sPc, c.sKsp, "Create-fail", "-", "-");
            continue;
        }
        if (!solver.Setup()) {
            if (iRank == 0) std::printf("%-10s %-8s %12s %10s %14s\n", c.sPc, c.sKsp, "Setup-n/a", "-", "-");
            continue;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        auto t0 = std::chrono::steady_clock::now();
        bool bOk = solver.Solve(x, b);
        MPI_Barrier(MPI_COMM_WORLD);
        double dSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!bOk) {
            if (iRank == 0) std::printf("%-10s %-8s %12s %10s %14s\n", c.sPc, c.sKsp, "Solve-fail", "-", "-");
            continue;
        }
        // Verify with explicit residual (gather full solution).
        std::vector<double> xg(iN, 0.0);
        {
            iSize iRows = A.iGlobalRowEnd() - A.iGlobalRowBegin();
            std::vector<int> vCounts(iNumRanks), vDispls(iNumRanks, 0);
            MPI_Allgather(&iRows, 1, MPI_INT, vCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);
            for (int r = 1; r < iNumRanks; ++r)
                vDispls[r] = vDispls[r - 1] + vCounts[r - 1];
            MPI_Allgatherv(x.data(), (int)x.size(), MPI_DOUBLE, xg.data(),
                vCounts.data(), vDispls.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        }
        const auto& rowPtr = A.vRowPtr();
        const auto& colInd = A.vColInd();
        const auto& vals = A.vValues();
        double dNum = 0.0, dDen = 0.0;
        for (iSize i = 0; i < A.iGlobalRowEnd() - A.iGlobalRowBegin(); ++i) {
            double r = 0.0;
            for (iIndex k = rowPtr[i]; k < rowPtr[i + 1]; ++k)
                r -= vals[k] * xg[colInd[k]];
            r += b[i];
            dNum += r * r;
            dDen += b[i] * b[i];
        }
        double dTot[2];
        MPI_Allreduce(&dNum, &dTot[0], 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&dDen, &dTot[1], 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double dRel = std::sqrt(dTot[0] / dTot[1]);
        if (iRank == 0)
            std::printf("%-10s %-8s %12.4f %10d %14.3e\n", c.sPc, c.sKsp, dSecs,
                solver.iIterationCount(), dRel);
    }

    PetscBool bInit = PETSC_FALSE;
    PetscInitialized(&bInit);
    if (bInit)
        PetscFinalize();
    int iFin = 0;
    MPI_Initialized(&iFin);
    if (iFin)
        MPI_Finalize();
    return 0;
}

#else

#include <cstdio>
int main()
{
    std::printf("Built without CSR4MPI_USE_PETSC.\n");
    return 1;
}

#endif // CSR4MPI_USE_PETSC
