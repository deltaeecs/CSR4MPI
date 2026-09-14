#!/bin/bash
# SDD-001 follow-up: advanced distributed preconditioner comparison, 4 ranks.
cd /mnt/c/Users/12253/OneDrive/projects/c++/CSR4MPI/build_wsl
run_case() {
    local label="$1"; shift
    echo "=== $label ==="
    PETSC_OPTIONS="$* -ksp_type cg" mpiexec -n 4 ./bench/csr4mpi_bench_petsc_pc 512 2>/dev/null \
        | grep -aE 'jacobi .*cg' | head -1
}
run_case "hypre-boomeramg"      -pc_type hypre -pc_hypre_type boomeramg
run_case "gamg-nonsym-thresh0"  -pc_type gamg -pc_gamg_threshold 0
run_case "bjacobi-ilu2"         -pc_type bjacobi -sub_pc_type ilu -sub_pc_factor_levels 2
run_case "asm-ilu-overlap2"     -pc_type asm -sub_pc_type ilu -pc_asm_overlap 2 -ksp_type gmres
run_case "superlu_dist-lu"      -pc_type lu -pc_factor_mat_solver_type superlu_dist
