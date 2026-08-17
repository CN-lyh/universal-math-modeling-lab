---
title: Universal Math Modeling Lab
emoji: 🧮
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
short_description: An extensible reproducible mathematical modeling workbench.
---

# 通用数学建模平台（math-model-runner）

一个本地可运行的通用数学建模工作台：输入一个结构化的模型定义（ModelSpec），自动路由到
真实求解算法（scipy / statsmodels / numpy），输出带**严格区间语义**的结果（估计值、
置信区间、误差界、敏感性范围、最优性 gap），并提供建模实验台网页（模型类型选择、
能力矩阵、ModelSpec 编辑器、结果可视化与导出）。

> 英文版文档见 [README_EN.md](README_EN.md)。

## 项目截图

| 建模实验台主页 | 一元方程求解结果页 |
|---|---|
| ![主页](docs/screenshot-home.png) | ![结果页](docs/screenshot-result.png) |

截图在本机本地运行生成（`python web_app.py` 后浏览器访问）。

## 核心设计

1. **统一输入**：`ModelSpec`（schema v1.0）——`model_type / question / variables /
   parameters / data / objective / constraints / simulation`，结构见
   [docs/model-spec.md](docs/model-spec.md)。
2. **统一输出**：`ResultSpec`——`estimate / confidence_interval /
   prediction_interval / numerical_error_bound / sensitivity_range /
   optimality_gap / diagnostics / assumptions / warnings / evidence`，
   语义见 [docs/result-semantics.md](docs/result-semantics.md)。
   **禁止所有模型都返回泛化的 95% CI**：只有统计推断模型返回置信区间，
   数值求解模型返回误差界与敏感性，优化模型返回最优性 gap。
3. **真实算法**：每个已实现模型都是真实求解（scipy / statsmodels / numpy 手写），
   禁止空函数、伪造数据、伪造区间。
4. **500 次规则**：随机模拟类模型（MC / Bootstrap / 置换检验）重采样次数
   最小 500、默认 1000、支持种子复现（`validation.validate_simulation` 强制）。
5. **自动建模**：输入自然语言问题 → 路由分类（`modeling/router.py`）→ 生成
   ModelSpec + 假设 → **用户确认或编辑** → 校验 → 求解。分类置信度低时让用户
   手动选择，**不编造数据/约束/目标函数**。
6. **不重写已验证内核**：`geometry.monte_carlo` 包装现有引擎
   （`generic_kernel.py` 的 `parse_spec` / `run_solver`），0 分歧验证承诺不变。

## 已实现模型（12 类，第一优先级全部完成）

自动生成的能力矩阵：`modeling/capabilities.json`；人读版见
[MODEL_CAPABILITIES.md](MODEL_CAPABILITIES.md)（完整的三态状态表与区间语义）和
[docs/model-capability-matrix.md](docs/model-capability-matrix.md)。

| model_type | 显示名 | 状态 | 求解算法 | 区间（真实含义） |
|---|---|---|---|---|
| `geometry.monte_carlo` | 几何随机模拟 | stable | generic_kernel 引擎（分桶+并查集，MC） | Wilson/正态近似 95% CI |
| `equation.univariate` | 一元方程 | stable | scipy brentq/Newton + sympy 闭式 | 数值误差界 + 参数 ±1% 敏感性 |
| `equation.nonlinear` | 非线性方程组 | stable | scipy root(hybr)，多初值 | 残差误差界 + 多解范围 |
| `ode.ivp` | 常微分方程初值问题 | stable | scipy solve_ivp(RK45) | 容差误差界 + 参数 ±10% 扰动 |
| `optimization.linear` | 线性规划 | stable | scipy linprog(highs) | 最优性 gap（强对偶）+ 影子价格 |
| `optimization.milp` | 整数规划/MILP | stable | scipy milp | mip_gap（无敏感性，如实不报） |
| `optimization.nonlinear` | 非线性优化 | stable | scipy minimize(SLSQP/trust-constr) | 一阶最优性 gap + 系数扰动 |
| `regression.linear` | 线性/多元回归 | stable | statsmodels OLS | 系数 t-CI + 预测区间（+可选 Bootstrap） |
| `regression.logistic` | Logistic 回归 | stable | statsmodels Logit（最大似然） | 系数 z-CI + OR |
| `statistics.inference` | 假设检验（t/z/χ²） | stable | scipy.stats | 统计量 t-CI + 效应量 |
| `statistics.anova` | 方差分析 | stable | scipy f_oneway + Tukey HSD | 均值差 Tukey CI |
| `simulation.bootstrap` | Bootstrap/置换/MC | stable | numpy 手写重采样 | 分位数 95% CI |

### 实验性（experimental）

- **LLM 增强路由**：`MODEL_PROVIDER != local` 时走外部模型（需设置
  `MODEL_API_KEY` / `MODEL_ENDPOINT` 环境变量）。**默认 `local` 关键词规则路由，
  无需任何外部 API**；未配置外部模型时该路径未验证。
- **`run_problem.py` CLI**：命令行入口，**仅支持引擎原生 spec（geometry 类）**，
  不支持统一 ModelSpec（统一模型请用 Python API 或网页）。

### 暂不支持（unsupported，如实列出）

- 时间序列模型（ARIMA/GARCH 等）
- 分类树 / 随机森林 / GBDT 等机器学习模型
- 偏微分方程（PDE）
- 图网络模型（networkx 已列入可选依赖，但无已实现模型）
- 多目标优化（当前仅单目标）；随机规划 / 鲁棒优化

需要新模型请提 [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md)。

## 快速开始

### 安装（Python ≥ 3.10）

```bash
# 方式一：克隆后以可编辑模式安装（推荐，网页静态资源从仓库根读取）
git clone https://github.com/CN-lyh/universal-math-modeling-lab.git
cd universal-math-modeling-lab
pip install -e ".[stats]"        # 基础 + 统计（回归/ANOVA 需要 statsmodels）
# 或全量：pip install -e ".[all]"
# 开发：pip install -e ".[dev]"
```

### 一键启动（无需命令行）

克隆仓库后，**双击** `start.bat`（Windows）或运行 `./start.sh`（Linux/macOS）：

- 自动检查 Python 与依赖，首次运行自动安装（含统计组）
- 自动启动服务并打开浏览器 http://127.0.0.1:8000/
- 关闭窗口即停止服务

```bash
# Linux/macOS 首次需要执行权限
chmod +x start.sh && ./start.sh
```

### 在线部署（别人打开网址即用，免安装）

仓库内置 `Dockerfile`，可一键部署到任意 Docker 平台
（HuggingFace Spaces / Render / Railway 等），别人打开网址即可使用，
无需安装 Python。

#### 免费部署到 Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/CN-lyh/universal-math-modeling-lab)

点击按钮后登录 Render，确认使用免费 Web Service。仓库中的 `render.yaml` 和 `Dockerfile` 会自动配置构建与 `/api/health` 健康检查。部署完成后，Render 会提供一个形如 `https://项目名.onrender.com` 的公网地址。

免费实例长时间无访问后会休眠，首次访问可能需要等待几十秒唤醒。需要访问口令时，在 Render 的 Environment 中设置 `MMR_PASSWORD`；不设置时为公开访问。口令不要写入代码或提交到 Git。

```bash
# 构建并运行（本机装有 Docker 时）
docker build -t math-workbench .
docker run -p 8000:7860 -e MMR_PASSWORD='你的口令' math-workbench
# 浏览器打开 http://127.0.0.1:8000/（先输口令）
```

**部署要求（务必遵守）：**

1. **必须设置 `MMR_PASSWORD` 环境变量**——服务默认无认证，暴露到公网后
   任何人都能调用求解服务（消耗配额、滥用算力）。设置后访问任意页面
   会先跳转 `/login` 输入口令；不设置则口令门关闭（仅适合本机/信任局域网）。
2. 平台通过 `$PORT` 注入端口（HuggingFace Spaces 默认 7860），无需手动配置。
3. 镜像已内置中文字体（Noto Sans CJK）与运行产物可写目录处理
   （HF Spaces 的 `/data`、`/cache` 布局），开箱即用。

HuggingFace Spaces 部署（免费、24/7 不休眠）：注册账号 → New Space →
选 **Docker** 类型 → 关联本 GitHub 仓库（或上传代码）→ 在 Settings →
Variables and secrets 添加 `MMR_PASSWORD` → 部署完成后得到
`https://<用户名>-<space名>.space.huggingface.co` 公开网址。

```bash
# 方式二：仅安装运行时依赖（不从 PyPI 发布，等价于方式一）
pip install -r requirements.txt
```

依赖分组（`pyproject.toml` 如实声明）：

| 组 | 内容 | 说明 |
|---|---|---|
| base（默认） | numpy、scipy、sympy、pandas、matplotlib | 全部模型的求解基础 |
| stats | scikit-learn、statsmodels | 回归/统计推断真实依赖（statsmodels） |
| network | networkx | 预留给图模型扩展（当前无模型使用） |
| optimization | pulp、ortools | 可选第三方求解器（当前 LP/MILP 由 scipy 实现） |
| spreadsheet | openpyxl | 可选电子表格导出 |
| dev | pytest、pytest-cov、ruff | 测试与开发 |

> **缺失依赖行为**：可选依赖缺失时，`/api/model-types` 对应模型状态显示
> `missing_dependency`，求解返回显式错误（`MissingDependencyError`），
> **不会静默返回虚假结果**。

### 启动建模实验台

```bash
python web_app.py --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

默认只绑定 `127.0.0.1`（仅本机可访问）；如需局域网访问，自行显式指定
`--host 0.0.0.0` 并自行承担安全责任（服务默认无认证）。

### CLI 使用方式

```bash
# 几何随机模拟（引擎原生 spec，保留既有 CLI）
python run_problem.py examples/01_球导电.json -o output/

# 统一 ModelSpec（任意模型）走 Python API 或网页
```

### 求解一个模型（Python API）

```python
import modeling
modeling.import_adapters()
from modeling.skeletons import skeleton
from modeling.schema import ModelSpec
from modeling.registry import REGISTRY

spec = ModelSpec.from_dict(skeleton('equation.univariate')['example'])
spec.validate()
res = REGISTRY.resolve('equation.univariate').solve(spec)
print(res.estimate['value'])      # 1.4142135623…
print(res.numerical_error_bound)  # 残差误差界
```

### 输入数据格式

- `parameters`：数值求解参数（表达式字符串、初值数组、容差等），各模型的
  约定见 [docs/model-spec.md](docs/model-spec.md)。
- `data`：统计模型数据。格式：
  - 回归：`{"X": [[x11, x12], ...], "y": [y1, ...]}`（数值二维/一维数组）
  - 检验/ANOVA：`{"x": [..]}` / `{"x": [..], "y": [..]}` / `{"groups": [[..], [..]]}`
  - Bootstrap：`{"x": [..]}`
- `simulation`：`{"enabled": true, "n": 1000, "seed": 20260816}`——随机类模型
  `n ≥ 500`（`MIN_N_MC` 强制），同种子可复现；确定性模型必须
  `{"enabled": false}`（不需要也不会得到置信区间）。

### HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务状态、模型数量（12 implemented） |
| GET | `/api/model-types` | 能力矩阵（含 intervals/status/dependencies） |
| POST | `/api/model` | 问题 → 路由分类 + ModelSpec + 假设（低置信度返回候选） |
| POST | `/api/run` | 提交 ModelSpec 求解（异步，返回 job_id） |
| GET | `/api/job/<id>` | 轮询求解结果（ResultSpec + 图表 + 报告文本） |
| GET | `/api/job/<id>/file?name=result.json` | 下载 JSON/报告/PNG（白名单） |

## 结果区间语义（摘要）

| 区间字段 | 数学含义 | 出现在 |
|---|---|---|
| `confidence_interval` | 统计置信区间（t/z/χ²/Tukey/Wilson/分位数） | 统计推断类模型 |
| `prediction_interval` | 个体观测预测区间（含残差 σ） | regression.linear |
| `numerical_error_bound` | 数值求解残差/收敛容差 | 方程/ODE |
| `sensitivity_range` | 参数扰动下的解/目标变化范围 | 方程/ODE/NLP/LP 影子价格 |
| `optimality_gap` | 最优性差距（强对偶 / mip_gap / 一阶条件） | 优化类模型 |

完整语义与公式见 [docs/result-semantics.md](docs/result-semantics.md)。

## 测试与验证

```bash
python -m compileall .                        # 语法
python -m pytest tests/ -q                    # 72 passed + 72 subtests
python verify/compare_generic.py 200 20260816 # 引擎 0 分歧矩阵（41 项）
python verify/adversarial_check.py            # 引擎对抗套件（11 项）
```

- 适配器测试（`tests/test_adapters_*.py`）：每个模型有已知数值答案（√2、e³、
  LP z*=12、MILP 220、回归 r²、χ²=15.367…）、边界示例、非法输入拒绝、
  同种子可复现、ResultSpec 契约（未声明区间不得出现）。
- 引擎验证：几何随机模拟沿用「同种子同构型逐次 0 分歧」承诺，
  `verify_kernel.py` 与上游 workbench 逐字节同步。

## 目录

```
generic_kernel.py       几何随机模拟引擎（parse_spec/run_solver，不重写）
verify_kernel.py        内核数学库副本（与 workbench 上游同步）
run_problem.py          CLI 入口
web_app.py              建模实验台 HTTP 服务（本地）
modeling/
  schema.py             ModelSpec / ResultSpec（统一输入输出）
  registry.py           适配器注册表 + capabilities.json 生成
  router.py             自然语言 → 模型路由（排除词机制）
  validation.py         校验（500 次规则等）
  skeletons.py          每个模型的示例 ModelSpec
  adapters/             12 个适配器（validate/solve/summarize/plot/report）
  capabilities.json     自动生成的能力矩阵
web/                    前端（建模实验台）
tests/                  pytest（72 passed）
verify/                 引擎 0 分歧验证矩阵 + 对抗套件
examples/               示例问题
docs/                   规范文档（model-spec / result-semantics / capability-matrix）
```

## 常见错误

| 现象 | 原因与解决 |
|---|---|
| `MC 次数必须 ≥ 500` / 400 错误 | 随机类模型 `simulation.n < 500`；改为 `n ≥ 500`（默认 1000） |
| `ModelSpecError: 缺少参数...` | ModelSpec 校验失败；错误消息会指出缺失/非法字段，按 [docs/model-spec.md](docs/model-spec.md) 修正 |
| 回归模型报「完全可分 / Singular matrix」 | Logistic 数据完全分离导致 MLE 不收敛；属数据问题，非 bug（已捕获并给出错误） |
| ANOVA 报「只有一个观测」 | 某组样本数 < 2，无法估计组内方差；每组至少 2 个观测 |
| `MissingDependencyError: 需要可选依赖 statsmodels` | 未安装统计组依赖；执行 `pip install -e ".[stats]"` 或 `pip install statsmodels` |
| 网页打不开 | 服务未启动或端口被占用（`netstat -ano \| grep 8000` 检查后重启） |
| 结果里没有置信区间 | 该模型是确定性数值模型（方程/ODE/优化），按设计只返回误差界/敏感性——见 [docs/result-semantics.md](docs/result-semantics.md) |

## 安全说明

- 服务默认绑定 `127.0.0.1`，无认证；不要直接暴露到公网。
- **公网部署必须设置 `MMR_PASSWORD` 环境变量**启用访问口令门
  （`/login` 登录后使用，HMAC 签名 cookie，有效期 7 天）；
  无口令的公网服务任何人都可调用求解接口。
- 表达式用 **sympy 解析（非 eval）**，用户输入不能执行任意 Python。
- 请求体上限 2MB；下载接口有文件名白名单 + `os.path.basename` 防路径穿越。
- 对外错误消息经清洗，不包含本机绝对路径；完整 traceback 仅保存在服务端
  `jobs/` 目录。
- 临时任务自动清理：超过 7 天的 `jobs/` 产物在启动时删除，内存任务上限 200。
- `.env` 不入库；LLM 密钥只从环境变量读取；**默认 local 模式无任何外部 API 调用，
  用户数据不出本机**。
- 完整安全细节见 [SECURITY.md](SECURITY.md)。

## 贡献

欢迎贡献新模型、修复与文档。请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)
（含核验优先流程与「禁止宣传未实现模型」要求）和 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
PR 模板见 [.github/pull_request_template.md](.github/pull_request_template.md)。

## 合规声明

本仓库为工具性数学建模平台，**不含任何竞赛题目原文、附件数据或答案链**。
示例问题均为自构造的抽象问题。比赛期间请遵守所在赛事的 AI 使用规则与保密要求
（详见各赛事官方文件）；开源发布前请确认仓库零竞赛材料。
