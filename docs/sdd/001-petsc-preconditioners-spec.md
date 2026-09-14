# SDD Spec：原生支持 PETSc 各类预条件子（001）

- ID: SDD-001
- 状态: approved (goal-driven)
- 日期: 2026-08-31
- 需求来源: 「使当前工程原生支持 PETSc 中的各类预条件」

## 1. 需求描述

CSR4MPI 已有 `cPetscAdapter<Scalar>::CreateMat`（CSR → PETSc Mat 零拷贝/拷贝双路径），
但尚未提供任何**求解/预条件能力**。本需求要求工程**原生支持 PETSc 中的各类预条件子**
（PC），即：用户以 PETSc 官方 PC 类型字符串（如 `jacobi`、`bjacobi`、`sor`、`ilu`、`lu`、
`icc`、`cholesky`、`asm`、`gasm`、`gamg`、`mg`、`redundant`、`kaczmarz`、`none` 等）
指定预条件方式，由 PETSc 完成构造与应用，CSR4MPI 负责矩阵传递、向量布局与生命周期。

## 2. 用户故事

- 作为使用者，我可以用 `cPetscSolver<double>` 从分布式 `cCSRMatrix<double>` 一行创建
  KSP 求解器，指定 PC 类型后 `Solve` 得到本地解向量。
- 作为使用者，我可以只应用预条件子（`ApplyPreconditionerOnly`），把 PC 当作外部迭代
  框架（如我自己的 GMGR 循环）的光滑器/预条件器。
- 作为使用者，对任意 PETSc PC 类型字符串（含未来版本新增类型），接口不需改代码即可
  透传使用；不支持的类型返回 `false` 并可通过 `PetscErrorHandler` 拿到错误信息。

## 3. 功能需求（验收标准）

| # | 需求 | 验收标准 |
|---|------|----------|
| F1 | 类型透传 | `Options::sPcType` 接受任意 PETSc 注册的 PC 类型字符串，经 `PCSetType` 设置；非法类型 `Create` 返回 false |
| F2 | 求解 | `Solve(x,b)` 对 1/2/4 进程的 SPD 对角占优矩阵，标准 PC（jacobi/bjacobi/sor/ilu/lu/icc/cholesky*/asm/gasm/gamg/hypre/redundant/none）下相对残差 ≤ 1e-6（*icc/cholesky 仅对称矩阵；**hypre** 需 PETSc 含 Hypre 后端，缺失时 `Setup()` 返回 false、测试干净跳过）。**偏差记录（实现轮）**：`kaczmarz` 为行投影法，在该问题上收敛极慢，验收改为「求解成功、迭代数>0、残差范数 < 初始‖b‖」；类型透传（F1）验证不变（PETSc 3.15 的 kaczmarz 在该问题上停滞于平台期）。
  **偏差记录 2（验证轮）**：PETSc 原生不提供 mpiaij 矩阵的并行 ILU/LU 分解——多进程下 `lu` 通过 `-pc_factor_mat_solver_type mumps` 委托 MUMPS 验证；`ilu` 仅单进程序验证，其并行等价物 bjacobi+ILU 已由 bjacobi 用例覆盖。
  **偏差记录 3（验证轮）**：PETSc 3.15 的 kaczmarz 在多进程下直接中止（上游实现限制），该用例仅单进程序验证；接口侧不需改动 |
| F3 | PC-only | `ApplyPreconditionerOnly` 结果 = PETSc `PCApply`，可通过与 `Solve`（KSP=preonly+lu）等价性验证 |
| F4 | KSP 类型 | `Options::sKspType` 支持 cg/gmres/preonly 等，非法类型返回 false |
| F5 | 容差/迭代 | `dRelTol/dAbsTol/iMaxIters` 映射到 `KSPSetTolerances` |
| F6 | 额外选项 | `Options::sPrefixOptions`（如 `"-pc_ilu_levels 2 -pc_gamg_type agg"`）经 `KSPSetOptions` 透传 |
| F7 | 标量类型 | 与 PETSc scalar width 匹配的模板实参可用；不匹配返回 false（复用 `CheckScalarCompatible` 语义） |
| F8 | 生命周期 | 析构释放 KSP/PC/Mat/Vec；重复 `Create` 幂等 |
| F9 | 可枚举 | `vStandardPreconditionerTypes()` 返回标准 PC 类型清单，供文档/UI |
| F10 | 构建 | 新增 CMake 选项 `CSR4MPI_ENABLE_PETSC`，开启时定义 `CSR4MPI_USE_PETSC` 并链接 PETSc；关闭时全部新代码不参与编译，默认行为不变 |

## 4. 非目标

- 不实现 CSR4MPI 自有的预条件算法（全部委托 PETSc）。
- 不支持 PETSc field-split 等需要 DM/多矩阵上下文的 PC（接口预留 `sPrefixOptions` 即可透传，不作为验收项）。
- 不改变现有 `cPetscAdapter::CreateMat` 的对外行为。

## 5. 依赖与假设

- 假设目标平台存在 PETSc ≥ 3.13（验证环境：WSL Ubuntu 22.04, libpetsc-real 3.15）。
- `MPI_Comm` 由调用方提供，且 PETSc 与库使用同一 MPI 世界（单 Bin）。

## 6. 风险

- PETSc scalar 类型与模板实参 width 不匹配 → 已有 `CheckScalarCompatible` 防护。
- `core/Logger.h` 不在本工程 → 需以 `__has_include` 降级为 no-op 宏，保持 `PetscAdapter.h` 可独立编译。
