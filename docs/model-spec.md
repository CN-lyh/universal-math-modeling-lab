# ModelSpec：统一输入规范（schema v1.0）

所有模型（包括几何随机模拟）经统一输入结构描述。求解前由
`ModelSpec.validate()`（结构校验）与各适配器 `validate()`（模型专属校验）双重把关，
非法输入抛 `ModelSpecError`（中文信息），**不会静默出错**。

## 顶层字段

```json
{
  "schema_version": "1.0",
  "model_type": "optimization.linear",
  "question": "max 3x+2y s.t. x+y<=4, x+3y<=6",
  "variables": [],
  "parameters": {"n_var": 2},
  "data": {},
  "objective": {"type": "max", "coeffs": [3, 2]},
  "constraints": [
    {"type": "<=", "coeffs": [1, 1], "rhs": 4},
    {"type": "bounds", "lo": [0, 0], "hi": [null, null]}
  ],
  "simulation": {"enabled": false, "n": 1000, "seed": 20260816},
  "target": null
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `schema_version` | str | ✅ | 固定 `"1.0"` |
| `model_type` | str | ✅ | 注册表模型标识（见能力矩阵） |
| `question` | str | ✅ | 自然语言问题描述（展示/路由/默认模型名） |
| `variables` | list | ✅ | 变量说明列表（可为空数组） |
| `parameters` | object | 模型相关 | 模型专属参数（表达式、初值、模式等） |
| `data` | object | 模型相关 | 输入数据（样本数组、表格、矩阵） |
| `objective` | object | 优化模型 | `{type: min/max, coeffs或f_expr, vars}` |
| `constraints` | list | 优化模型 | `{type, coeffs/rhs 或 f_expr}` 数组 |
| `simulation` | object | 随机模拟 | `{enabled, n, seed}`（n≥500） |
| `target` | object | geometry | 引擎 target（cond/coverage/cluster） |

## 500 次规则

随机模拟类模型（`geometry.monte_carlo`、`simulation.bootstrap`）必须启用
`simulation.enabled`，且 `n` 在 `[500, 1_000_000]`，默认 1000。确定性模型
（方程/ODE/优化）**拒绝**重复模拟（`check_no_simulation`）。

## 各模型 parameters / data 约定

### geometry.monte_carlo（包装引擎，不重写）

- `parameters.name/dim/box/periodic/entities/grid` → 引擎字段
- `target.type` ∈ `cond`（需 `faces.A/B`）/ `coverage`（需 `K`）/ `cluster`
- `simulation.n/seed` → 引擎 `mc.n/seed`
- 引擎 `parse_spec` 完成全部校验（含回填默认值）

### equation.univariate

- `parameters.f`：单变量表达式字符串（sympy 安全解析，非 eval）
- `parameters.x0`：初值数组；`bracket`：可选求根区间
- 示例：`{"f": "x**2 - 2", "x0": [1.0]}`

### equation.nonlinear

- `parameters.F`：表达式数组（自由变量数 ≥ 2）
- `parameters.x0`：初值（长度 = 自由变量数）
- 示例：`{"F": ["x**2 + y**2 - 1", "x - y"], "x0": [0.5, 0.5]}`

### ode.ivp

- `parameters.rhs`：右侧表达式（`"0.3*x"` 或 `["-2*x1+x2", "x1-2*x2"]`）
- `parameters.t0/t1/x0`：时间区间与初值；`params`：可扰动参数
  （`{"p": 0.3}` + `rhs="p*x"`，用于 ±10% 敏感性）

### optimization.linear / milp

- `objective`：`{"type": "min|max", "coeffs": [...]}`
- `constraints`：`{"type": "<=|>=|==", "coeffs": [...], "rhs": b}` +
  可选 `{"type": "bounds", "lo": [...], "hi": [...]}`
- MILP 另需 `parameters.integrality`（0/1 数组，1=整数变量）

### optimization.nonlinear

- `objective`：`{"type": "min|max", "f_expr": "...", "vars": [...]}`
- `constraints`：`{"type": "<=|>=|==", "f_expr": "..."}`（可选）

### regression.linear / logistic

- `data.X`（矩阵）/ `data.y`（因变量）；linear 可选 `data.x_new`（预测点）
- 可选 `simulation.enabled=True`：线性回归做 Bootstrap 复验（n≥500）

### statistics.inference

- `parameters.test`：`t_one / z_one（需 sigma）/ t_ind / chi2_indep / chi2_goodness`
- `data.x / data.y / data.table / data.observed`

### statistics.anova

- `data.groups`：分组样本数组（≥2 组，每组 ≥2 个观测）

### simulation.bootstrap

- `parameters.mode`：`bootstrap / permutation（需 data.x、data.y）/ mc_estimate`
- `parameters.statistic`：`mean / median / prop / std`

## 校验与错误

- `ModelSpec.validate()`：结构（必填字段、类型、schema_version、simulation 规则）
- 适配器 `validate()`：模型专属（表达式解析、长度、值域、数据一致性）
- 求解失败（无解/不可行/奇异）返回 `status="error"` 的 ResultSpec，**如实报告**，
  不伪装成有解；错误在 `result.error.message`。

## 自动建模（问题 → ModelSpec）

1. 用户输入自然语言问题
2. `modeling/router.py` 路由分类（关键词得分 + 排除词机制，返回置信度）
3. 高置信度：以对应模型 skeleton 示例为模板生成 ModelSpec + 假设/警告，
   `question` 覆盖为用户原话
4. 低置信度：返回候选模型列表，**由用户手动选择**——不编造数据/约束/目标函数
5. 用户确认或编辑 ModelSpec → 校验 → 求解

骨架示例即每个模型的合法最小输入，见 `modeling/skeletons.py` 与
`modeling/capabilities.json`（`example` 字段）。
