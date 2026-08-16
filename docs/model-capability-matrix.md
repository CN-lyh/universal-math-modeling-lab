# 模型能力矩阵

机器可读版自动生成于 `modeling/capabilities.json`
（`python -c "import modeling; modeling.import_adapters(); "
`modeling.registry.REGISTRY.dump_capabilities()`），本文档与其逐项对应。
**只有真实求解算法 + 校验 + 示例 + 测试 + 结果解释 + 正确区间定义 + 前端展示
的模型才标记 `implemented`。**

## 已实现（12 类，第一优先级全部完成）

| model_type | 显示名 | 求解算法 | 区间 | plot 类型 |
|---|---|---|---|---|
| `equation.univariate` | 一元方程 | scipy brentq/Newton + sympy 闭式 | 误差界 + 敏感性 | curve |
| `equation.nonlinear` | 非线性方程组 | scipy root(hybr) 多初值 | 误差界 + 多解范围 | curve |
| `ode.ivp` | ODE 初值问题 | scipy solve_ivp(RK45) | 误差界 + 参数扰动 | curve |
| `optimization.linear` | 线性规划 | scipy linprog(highs) | gap（强对偶）+ 影子价格 | lp2d |
| `optimization.milp` | 整数规划/MILP | scipy milp | mip_gap（无敏感性） | none |
| `optimization.nonlinear` | 非线性优化 | scipy minimize(SLSQP/trust-constr) | gap（一阶条件）+ 扰动 | curve |
| `regression.linear` | 线性/多元回归 | statsmodels OLS | t-CI + 预测区间（+Bootstrap） | scatter_line/residuals |
| `regression.logistic` | Logistic 回归 | statsmodels Logit | z-CI + OR | bar_ci |
| `statistics.inference` | 假设检验 | scipy.stats t/z/χ² | t-CI + 效应量 | none/curve |
| `statistics.anova` | 方差分析 | scipy f_oneway + Tukey HSD | Tukey CI | bar_ci |
| `simulation.bootstrap` | Bootstrap/置换/MC | numpy 手写重采样（n≥500） | 分位数 CI | hist |
| `geometry.monte_carlo` | 几何随机模拟 | generic_kernel 引擎（不重写） | Wilson/正态 CI | geometry_engine |

## 验证状态

| 模型 | 数值验证（测试断言） | 已知答案 |
|---|---|---|
| equation.univariate | √2≈1.41421（5 位）、二次两根、符号闭式 x³=8→2、x²+1 无实根→error | ✓ |
| equation.nonlinear | 单位圆×直线交点 (1/√2,1/√2)、矛盾系统→error | ✓ |
| ode.ivp | dx/dt=0.3x → x(10)=e³≈20.0855（3 位）、双状态系统 | ✓ |
| optimization.linear | max 3x+2y → z*=12 at (4,0)、gap=0、影子价格 3.0/0.0、不可行→error | ✓ |
| optimization.milp | 0-1 背包 → z*=220 x*=[0,1,1]、gap=0、无敏感性 | ✓ |
| optimization.nonlinear | 原点 z<1e-8、约束切点 (√2,√2) | ✓ |
| regression.linear | y≈2x 斜率 2.0（r²>0.9）、Bootstrap 复验 | ✓ |
| regression.logistic | OR>0、伪 R²、完全分离→error/警告 | ✓ |
| statistics.inference | 单样本 t 显著、χ²=15.367 dof=2、均匀骰子不显著 | ✓ |
| statistics.anova | F>10、η²≈0.887、Tukey 3 对、单观测组→error | ✓ |
| simulation.bootstrap | CI 含均值、置换 p∈[0,1]、n<500 拒绝、同种子可复现 | ✓ |
| geometry.monte_carlo | 引擎结果（n_mc≥500）、Wilson CI、n<500 拒绝 | ✓ |

## 测试覆盖

- `tests/test_adapters_registry.py`：12 模型 ×（示例求解 / ResultSpec 契约 /
  可复现 / 摘要报告 / plot 契约 / 非法输入拒绝）
- `tests/test_adapters_numeric.py`：方程/ODE/优化数值与边界
- `tests/test_adapters_stats.py`：回归/检验/ANOVA/Bootstrap/geometry
- `tests/test_web_api.py`：API 端到端（路由/模型建议/运行/下载白名单）
- 引擎回归：`verify/compare_generic.py 200 20260816`（41 项 0 分歧）+ 对抗 11 项

## 依赖

`numpy scipy sympy pandas matplotlib scikit-learn statsmodels networkx openpyxl pytest`
（statsmodels 仅 anova/logistic/regression 需要；全部模型在本机 Python 3.10
+ 上述版本验证通过）。
