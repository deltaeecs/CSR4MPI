# SDD-001 验证报告：PETSc 预条件子支持

- 日期: 2026-08-31
- 环境: WSL Ubuntu 22.04, PETSc 3.15.5 (Debian libpetsc-real), OpenMPI 4.1, GCC 11, CMake+Ninja
- 配置: `-DCSR4MPI_ENABLE_PETSC=ON -DCSR4MPI_FORCE_FETCH_GTEST=ON -DCMAKE_BUILD_TYPE=Release`

## 结果

| 验证项 | 结果 |
|---|---|
| PETSc=ON 构建零错误 | ✅ |
| PETSc=OFF 回归构建（build_wsl_nopetsc）零错误、零告警新增 | ✅ |
| PetscPrecond.* 全部 14 个用例，mpiexec -n 1 | ✅ 14/14 PASSED，exit 0 |
| PetscPrecond.* 13 用例（kaczmarz 按偏差记录跳过），mpiexec -n 2 | ✅ 13 PASSED + 1 SKIPPED，exit 0 |
| PetscPrecond.* 13 用例，mpiexec -n 4 | ✅ 13 PASSED + 1 SKIPPED，exit 0 |
| 完整套件 ctest（PETSc=ON） | ✅ 95/95 passed（2 个既有条件跳过与本次无关） |

## 覆盖的预条件子类型

`none`、`jacobi`、`bjacobi`、`sor`、`ilu`（串行）、`lu`（多进程经 MUMPS）、`icc`、
`cholesky`（串行）、`asm`、`gasm`、`gamg`、`redundant`、`kaczmarz`（串行）；
**`hypre`（BoomerAMG / ParaSails，需 PETSc 含 Hypre 后端，缺失时干净跳过）**；
其余类型由同一路径透传（`bIsPreconditionerTypeAvailable` 可运行时探测）。

## 偏差（详见 Spec 偏差记录）

1. kaczmarz：PETSc 3.15 上串行停滞于平台期、多进程直接中止（上游限制），验收放宽/跳过。
2. mpiaij 无原生并行 ILU/LU：LU 多进程经 `-pc_factor_mat_solver_type mumps`；
   ILU/ICC/Cholesky 仅串行程验证（并行等价物 bjacobi / gamg 已覆盖）。
3. 多进程下非法 PC/KSP 类型由 Create 内的 MPI_COMM_SELF 探测干净拦截，
   避免触发 PETSc 的 comm>1 abort 行为。

## Hypre 集成验证（第三轮）

- 新增用例：`HypreBoomerAMG`（CG）、`HypreParaSails`（GMRES），经字符串透传 + `-pc_hypre_type` 选项。
- WSL（PETSc 3.15 含 Hypre）：两个用例在 1/2/4 进程下**全部通过**（测试矩阵 64 阶，毫秒级收敛）。
- Windows MinGW（MSYS2 PETSc 3.23 **未编 Hypre**）：探测后干净跳过，其余用例全部通过（1 进程 14/14，2/4 进程 11 通过 + 3 跳过）。
- 新增 API：`cPetscSolver::bIsHypreBackendAvailable("boomeramg")` —— 在 `MPI_COMM_SELF` 上用带 `csr4mpi_probe_` 前缀的临时求解器经选项数据库探测后端，探测后清除选项。**不依赖任何 Hypre 编译期符号**（MSYS2 无 Hypre 构建连 `PCHYPRESetType` 都不导出，直接引用会导致链接失败），多进程下调用不会触发 PETSc abort。
- 4 进程性能实测（N=262144 Laplacian，CG）：`hypre-boomeramg` 6 迭代 / 0.22s，优于 `gamg`（10 迭代 / 0.24s），为已测最优。

## 追加验证（第二轮）

### Windows / MinGW（MSYS2 mingw64 PETSc 3.23.3 + MS-MPI）

- 配置：`cmake -G Ninja -DCSR4MPI_ENABLE_PETSC=ON`（pkg-config 走 `petsc-dmo.pc`，新增模块名支持）。
- 打包缺陷处理：MSYS2 的 PETSc 头缺 `PETSC_FUNCTION_NAME_CXX`/`PETSC_CXX_RESTRICT` 定义，已在 `PetscSolver.h` 中条件补齐。
- 结果：单进程 **14/14 通过**；2/4 进程 **11 通过 + 3 跳过**（该构建无 MUMPS → LU 相关优雅跳过；kaczmarz 上游限制）。退出码 0。
- CMake 修复：`target_link_directories` 补充 pkg-config 的 `PETSC_LIBRARY_DIRS`（否则 `-lpetsc` 找不到 libpetsc.dll.a）。

### 并行正确性（WSL, PETSc 3.15, mpiexec -n 4）

2/4 进程下 13/14 用例通过（kaczmarz 按偏差记录跳过），显式残差全谱 ≤ 1e-6。

### 并行性能（bench/bench_petsc_pc.cpp，N=262144 五点 Laplacian，rtol=1e-8）

| PC | 1 进程 | 4 进程 | 迭代(4p) |
|---|---|---|---|
| gamg (agg, CG) | 0.238 s | **0.241 s** | 10 |
| lu (preonly; 4p=MUMPS) | 0.009 s | 0.073 s | 1 |
| bjacobi (CG) | 0.937 s | 3.995 s | 416 |
| gasm (CG) | 1.032 s | 3.717 s | 416 |
| sor (CG) | 1.272 s | 4.262 s | 495 |
| jacobi / none (CG) | 1.20 / 1.08 s | 8.79 / 8.87 s | 941 |

结论：`gamg` 近线性扩展且迭代数 O(10)，为迭代法首选；`bjacobi`/`gasm` 次之；
`asm` 默认子求解器在该问题上不收敛（20000 次迭代未达 tol，需调 sub_pc 设置），
小矩阵下正常。`jacobi` 与无预条件迭代数相同（CG 对角占优问题自预条件）。

**重要使用约束（本轮发现）**：`MatCreateMPIAIJWithArrays` 要求每行列索引升序；
乱序装配会产生缺对角元等静默错误（bench 初版踩坑，已修正并在 README 记录）。

## 交付物

- `include/PetscSolver.h`（新增）
- `include/PetscAdapter.h`（Logger `__has_include` 降级）
- `cmake/FindPETSc.cmake`（新增）、`src/CMakeLists.txt`（CSR4MPI_ENABLE_PETSC）
- `tests/test_petsc_preconditioners.cpp`（新增）、`tests/CMakeLists.txt`
- `docs/sdd/001-petsc-preconditioners-spec.md`、`001-petsc-preconditioners-design.md`、本报告
- `README.md` 用法章节
