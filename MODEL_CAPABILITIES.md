# 模型能力矩阵（Model Capabilities）

本文件是**真实的**模型能力声明。所有标记为 `stable` 的模型均满足以下全部条件：

1. 真实求解算法（scipy / statsmodels / numpy 或验证过的通用内核），非模板、非空函数
2. 有公开示例（`examples/` 或 `modeling/skeletons.py`）
3. 有自动化测试（`tests/`）
4. 有结果解释输出（`summarize()` / `report()`，含区间语义说明）
5. 在网页工作台（`web/`）中可展示

状态定义：

| 状态 | 含义 |
|---|---|
| `stable` | 满足上述全部条件，已通过回归验证 |
| `experimental` | 有实现但未达到验证门槛，或依赖外部配置 |
| `unsupported` | 未实现（如实标注，不做宣传） |

## 区间类型（严格区分，禁止统一称为「答案置信区间」）

| 区间类型 | 数学含义 | 产生模型 |
|---|---|---|
| `confidence_interval` | **统计推断区间**：样本统计量的抽样分布置信区间（回归 t/z-CI、Tukey 配对 CI、Bootstrap 百分位 CI、几何模拟 Wilson/正态近似 CI） | 统计/随机类 |
| `prediction_interval` | **预测区间**：回归模型对新观测 y 的区间（含残差方差，比 CI 宽） | regression.linear |
| `numerical_error_bound` | **数值误差界**：确定性求解器的残差/收敛容差上界（非概率区间） | 方程/ODE |
| `sensitivity_range` | **敏感性范围**：参数/常量确定性扰动下的输出变化范围（非置信区间） | 数值类/优化类 |
| `optimality_gap` | **最优性间隙**：对偶间隙（强对偶）、MIP gap、一阶最优性（KKT 残差） | 优化类 |

## 模型矩阵

| 模型类型 | 状态 | 求解器 | 依赖 | 输入格式 | 输出指标 | 区间类型 | 示例 | 测试 | 已知限制 |
|---|---|---|---|---|---|---|---|---|---|
| `geometry.monte_carlo` | stable | generic_kernel（验证过的 MC 内核，bounded 分桶 + 并查集） | numpy | 引擎原生 spec（entities/periodic/delta/box/n_mc≥500/seed） | 导通概率/覆盖率估计、标准差、±2σ | confidence_interval | examples/01-05 | tests/test_web_api.py + verify/ | n_mc<500 被拒；网格点枚举在大 box 下计算量大 |
| `equation.univariate` | stable | scipy brentq / Newton 多初值 + sympy 符号兜底 | scipy, sympy | parameters.f / x0 / bracket / tolerance | 解 x*、残差 \|f(x*)\|、全部根、敏感性区间 | numerical_error_bound, sensitivity_range | skeletons | tests/test_adapters_numeric.py | 表达式必须单变量；无 bracket 时多初值可能漏根 |
| `equation.nonlinear` | stable | scipy root(hybr) 多初值 | scipy, sympy | parameters.F 表达式数组 / x0 | 解集、残差范数、找到解数 | numerical_error_bound, sensitivity_range | skeletons | tests/test_adapters_numeric.py | 至少 2 个自由变量；多解收集受初值覆盖限制 |
| `ode.ivp` | stable | scipy solve_ivp(RK45) 自适应步长 | scipy, sympy | parameters.rhs / t0 / t1 / x0 / params | 终点解、容差、参数 ±10% 扰动范围 | numerical_error_bound, sensitivity_range | skeletons | tests/test_adapters_numeric.py | 刚性问题建议换 LSODA（未自动切换）；敏感性仅扫描用户声明参数 |
| `optimization.linear` | stable | scipy linprog(highs) | scipy, sympy | objective(vars/c/dirn) + constraints(≤/≥/==) | 最优值、解、对偶影子价格、gap | optimality_gap, sensitivity_range | skeletons | tests/test_adapters_numeric.py | 影子价格仅在最优基不变区间有效；无退化处理报告 |
| `optimization.milp` | stable | scipy.optimize.milp | scipy | objective + integrality + constraints | 最优值、解、mip_gap | optimality_gap | skeletons | tests/test_adapters_numeric.py | 无敏感性（如实缺失）；大规模问题求解时间无界 |
| `optimization.nonlinear` | stable | scipy minimize(SLSQP/trust-constr) + sympy 自动微分 | scipy, sympy | objective(f_expr/vars/type) + x0 + constraints/bounds | 最优解/值、KKT 残差、约束违反 | optimality_gap, sensitivity_range | skeletons | tests/test_adapters_numeric.py | 非凸问题最优性为局部；试探过程可能在域外求值 |
| `regression.linear` | stable | statsmodels OLS + 可选 Bootstrap(≥500) 复验 | statsmodels, pandas | data.X / data.y（数值数组） | 系数、R²、t 值、p 值、t-CI、预测区间 | confidence_interval, prediction_interval | skeletons + tests/fixtures | tests/test_adapters_stats.py | 线性假设/独立性/方差齐性未自动诊断（需人工确认） |
| `regression.logistic` | stable | statsmodels Logit(MLE) | statsmodels, pandas | data.X / data.y（0/1） | 系数、z 值、p 值、优势比、z-CI | confidence_interval | skeletons + tests/fixtures | tests/test_adapters_stats.py | 完全分离数据触发警告或 LinAlgError（已捕获并报错）；样本量小时 MLE 不稳健 |
| `statistics.inference` | stable | scipy.stats（t/z/χ²） | scipy | data.x / data.y + parameters.test | 统计量、p 值、均值差、效应量、t-CI | confidence_interval | skeletons | tests/test_adapters_stats.py | 正态性/方差齐性假设未自动检验 |
| `statistics.anova` | stable | scipy f_oneway + Tukey HSD | scipy | data.groups（每组合法样本 ≥2） | F 统计量、p 值、组间/内方差、配对差异 CI | confidence_interval | skeletons | tests/test_adapters_stats.py | 单观测组拒绝（无法估计方差）；Tukey 需方差齐性近似 |
| `simulation.bootstrap` | stable | numpy 重采样（n≥500 默认 1000，种子固定） | numpy | data.x + parameters.statistic / n / seed | 点估计、百分位 CI、标准误 | confidence_interval | skeletons | tests/test_adapters_stats.py | 置换检验仅支持双样本；Bootstrap 对偏态分布偏差需人工评估 |

## 实验性（experimental）

| 模块 | 状态说明 |
|---|---|
| LLM 增强路由 | `MODEL_PROVIDER != local` 时走外部模型（需环境变量 MODEL_API_KEY/MODEL_ENDPOINT）；**默认 local 关键词规则路由，无需外部 API**。未配置外部模型时该路径未验证 |
| `run_problem.py` CLI | 命令行入口，仅支持引擎原生 spec（geometry 类）；不支持统一 ModelSpec。有实现有测试需求但覆盖窄 |

## 暂不支持（unsupported）

如实列出，不宣传：

- 时间序列模型（ARIMA/GARCH 等）
- 分类树/随机森林/GBDT 等机器学习模型
- 偏微分方程（PDE）
- 图网络模型（networkx 已列入可选依赖，但**无已实现模型**）
- 多目标优化（当前仅单目标）
- 随机规划/鲁棒优化

## 500 次规则

随机类模型（geometry MC / Bootstrap / 置换检验）：`simulation.n` 最小 **500**，默认 **1000**，`seed` 固定可复现；低于 500 的请求被拒绝（`MIN_N_MC = 500`）。确定性数值模型（方程/ODE/优化）不需要也不返回统计置信区间。
