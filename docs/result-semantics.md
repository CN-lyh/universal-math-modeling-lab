# ResultSpec：结果语义（区间类型严格区分）

统一输出 `ResultSpec`。**核心原则：不是所有模型都返回 95% 置信区间。**
每类区间字段有严格数学含义，只出现在具备其推断依据的模型上；
未声明区间一律不得出现（`tests/test_adapters_registry.py` 契约测试强制）。

## 状态

| status | 含义 |
|---|---|
| `solved` | 求解成功，estimate 有效 |
| `error` | 求解失败（无解/不可行/奇异/参数发散），`error.message` 说明原因 |

## 区间字段

### confidence_interval —— 统计置信区间

- **含义**：抽样分布下的区间估计，以 95% 概率覆盖真实参数。
- **模型**：统计推断类——回归（t/z 理论值）、Logistic（z-CI + OR）、
  假设检验（t-CI + 效应量）、ANOVA（Tukey 均值差）、Bootstrap（分位数）、
  geometry MC（Wilson / 正态近似）。
- **不是**：数值误差界、敏感性范围、最优性 gap——这些不是置信区间。

### prediction_interval —— 预测区间（仅 regression.linear）

- **含义**：新个体观测 y 的预测区间，比系数 CI 宽（含残差 σ），
  覆盖「个体观测」而非「均值」。

### numerical_error_bound —— 数值误差界

- **含义**：数值求解的残差范数 / 收敛容差（如 `max|F(x*)| ≤ tol`），
  反映**求根/积分精度**，不反映统计不确定性。
- **模型**：一元/多元方程、ODE。

### sensitivity_range —— 敏感性范围

- **含义**：参数扰动下解/目标值的变化范围——方程参数 ±1% 扰动、
  ODE 参数 ±10% 扰动、NLP 系数扰动、LP 约束**影子价格**（b 变化 1 单位
  时目标变化率，来自 hiGHS 对偶变量）。
- **不是**：置信区间（没有概率覆盖声明）。

### optimality_gap —— 最优性 gap

- **含义**：与最优解的差距——LP 用**强对偶**（HS 求解器状态确认，
  成功求解即 gap=0）；MILP 用 **mip_gap**；NLP 用一阶最优性条件残差。
- MILP **无敏感性**（整数解无边际信息），如实不报。

## 其他字段

| 字段 | 说明 |
|---|---|
| `estimate` | 估计值（标量/向量/字典）+ `label` + `unit` |
| `diagnostics` | 模型专属诊断（r²、F、p、残差、n_mc、收敛信息等） |
| `assumptions` | 模型假设（显示给用户确认） |
| `warnings` | 如实警告（分离数据、未收敛、跳过项等），不静默 |
| `evidence` | 复现证据（输入回显、算法、`reproduce` 命令/文件） |
| `error` | 失败详情 `{kind, message}`（status=error 时） |

## 复现性

- 随机模拟（MC/Bootstrap/置换）全部固定种子：`simulation.seed`（默认 20260816），
  同输入两次求解 estimate 与区间逐位一致（契约测试强制）。
- 数值求解器（scipy）为确定性算法，天然可复现。
- 每个结果附 `evidence.reproduce` 复现提示。

## 反例清单（什么不是区间）

| 易混淆写法 | 拒绝原因 |
|---|---|
| 方程求根返回「95% CI」 | 数值残差不是抽样分布，无概率语义 |
| LP 返回「最优解 CI」 | 确定性优化无随机性；只能报 gap 与影子价格 |
| MILP 返回「敏感性」 | 整数解无对偶边际信息，如实不报 |
| ODE 扰动范围称「CI」 | 是确定性参数扰动，不是置信区间 |
| Bootstrap 不足 500 次 | 违反 500 次规则（`validation.validate_simulation` 拒绝） |
| 不可行 LP 报「最优值」 | 必须 status=error 如实报告 |
