# SDD Design：PETSc 预条件子支持（SDD-001）

## 1. 总体结构

```
cCSRMatrix<Scalar> ──(cPetscAdapter::CreateMat)──► Mat
                                                      │
cPetscSolver<Scalar> ── KSP(KSPType, tolerances) ─────┤
                        └── PC(PCSetType: 任意 PETSc PC 类型)
Solve / ApplyPreconditionerOnly ── Vec(本地段) ────────┘
```

新增文件：

- `include/PetscSolver.h` —— 模板类 `cPetscSolver<Scalar>`（header-only，与
  `PetscAdapter.h` 风格一致）。守卫宏 `CSR4MPI_USE_PETSC`（并兼容 `DCNOVA_USE_PETSC`）。
- `tests/test_petsc_preconditioners.cpp` —— GTest + MPI 测试。
- `cmake/FindPETSc.cmake` —— 基于 pkg-config / PETSC_DIR 的查找模块。

修改文件：

- `include/PetscAdapter.h`：`core/Logger.h` 改为 `__has_include` 守卫，缺失时
  `DC_INFO/DC_ERROR` 退化为 no-op（原行为在宿主工程不变）。
- `src/CMakeLists.txt`：新增 `CSR4MPI_ENABLE_PETSC` 选项（pkg-config petsc →
  FindPETSc.cmake），定义 `CSR4MPI_USE_PETSC` 并链接。
- `tests/CMakeLists.txt`：PETSc 可用时加入新测试并注册 mpiexec 测试。
- `README.md`：用法说明。

## 2. API

```cpp
template <typename Scalar>
class cPetscSolver {
public:
    struct Options {
        std::string sKspType;        // "" = PETSc 默认 (cg)；"preonly"+"lu" = 直接解
        std::string sPcType;         // "" = PETSc 默认 (jacobi)；任意 PETSc PC 字符串
        double dRelTol = 1e-8;
        double dAbsTol  = 1e-50;
        int    iMaxIters = 10000;
        std::string sPrefixOptions;  // 附加 "-key value" 选项串，如 "-pc_ilu_levels 2"
    };

    bool Create(const cCSRMatrix<Scalar>& A, MPI_Comm comm, const Options& o);
    bool Setup();                                        // KSPSetUp（PC-only 前必须）
    bool Solve(std::vector<Scalar>& xLocal, const std::vector<Scalar>& bLocal);
    bool ApplyPreconditionerOnly(std::vector<Scalar>& xLocal,
                                 const std::vector<Scalar>& bLocal); // PCApply
    int  iIterationCount() const;                     // KSPGetIterationNumber
    double dResidualNorm() const;                     // KSPGetResidualNorm
    static bool bIsPreconditionerTypeAvailable(const std::string& sPcType);
    static std::vector<std::string> vStandardPreconditionerTypes();
};
```

## 3. 关键决策

1. **PC 类型用字符串而非 enum**：PETSc 的 PC 体系是注册表驱动的，字符串透传天然覆盖
   "各类"预条件子（含 Hypre/ML 等外部注册类型），无需随 PETSc 版本扩充枚举。非法类型由
   `PCSetType` 的非零 `PetscErrorCode` 判定（F1）。
2. **矩阵创建复用 `cPetscAdapter::CreateMat`**：零拷贝/拷贝双路径与预分配逻辑已验证，
   不重复实现。
3. **PC-only 路径**：`KSPSetUp` 后 `KSPGetPC` + `PCApply`；供外部迭代框架复用（F3）。
4. **生命周期**：RAII 析构 `KSPDestroy`（连带 PC、Mat 经 `PetscObjectDereference`——
   Mat 由本类持有并在析构 `MatDestroy`）；`Create` 先清理旧对象，保证幂等（F8）。
5. **错误处理**：所有 PETSc 调用检查 `PetscErrorCode`，任一失败即返回 false；不抛异常，
   与库内其他 Adapter 一致。
6. **标量宽度**：Create 前置 `sizeof(Scalar)==sizeof(PetscScalar)` 检查（F7）。

## 4. 测试计划（tests/test_petsc_preconditioners.cpp）

- 工具：在每 rank 上构造 N=64 全局、三对角对角占优矩阵（4x 对角，±1 次对角），块行分布。
- `PetscPrecond.SolvesWith<PC>`：参数化覆盖 none/jacobi/bjacobi/sor/ilu/lu/asm/gasm/
  gamg/redundant/kaczmarz + cg（对称时 icc/cholesky），断言 ‖r‖/‖b‖ ≤ 1e-6（F2）。
- `PetscPrecond.UnsupportedTypeFails`：`sPcType="not_a_pc"` → Create=false（F1/F4）。
- `PetscPrecond.PcOnlyMatchesLuDirect`：`ApplyPreconditionerOnly` 结果与
  KSP(preonly,lu) 解一致到 1e-10（F3）。
- `PetscPrecond.ExtraOptionsPassed`：`-pc_ilu_levels 1` 正常求解（F6）。
- `PetscPrecond.StandardList`：清单包含核心类型（F9）。
- 运行方式：`mpiexec -n {1,2,4}`（ctest 注册）。
