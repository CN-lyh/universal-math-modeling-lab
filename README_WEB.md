# 建模实验台（Web 版）

本地运行的数学建模实验网页：用中文描述一个问题 → 自动转成结构化 JSON → 引擎跑每档 ≥500 次蒙特卡洛 → 展示答案区间、置信曲线、阈值反解，并给出完整可核验信息（最终 JSON、假设、种子、复现命令）。

**零第三方依赖**：后端只用 Python 标准库（http.server），前端原生 JS + SVG（无 CDN）。核心算法完全复用 `generic_kernel.py`，未重写。

## 启动

```bash
python web_app.py --host 127.0.0.1 --port 8000
```

浏览器访问 http://127.0.0.1:8000/

## API

| 接口 | 说明 |
|---|---|
| `GET /api/health` | 引擎状态、MC 下限（500）、模型提供方式 |
| `GET /api/examples` | 内置示例列表（完整 spec） |
| `POST /api/model` | `{"question": "中文问题"}` → `{supported, spec, assumptions, warnings, reason}` |
| `POST /api/run` | `{"spec": {...}}` → `{job_id}`；**mc.n < 500 直接拒绝（400 中文错误）**；先 `parse_spec` 同步校验；后台线程跑 `run_solver` |
| `GET /api/job/<id>` | 轮询状态：`queued / running / done / error` + `progress` + `result` |
| `GET /api/job/<id>/file?name=` | 下载产物：`result.json` / `report.txt` / `report.png` |

- 错误一律返回中文、可操作的信息（JSON 解析失败指出行列、`parse_spec` 校验信息透传、引擎异常带错误类型）。
- 不支持的题型（方程/优化/回归等）返回 `supported: false` + 说明 + 可编辑 JSON 骨架，**不伪造答案**。

## 自动建模（本地规则解析，无外部 API）

- 目标：`贯通/导电/通路/连通/渗流 → cond`；`覆盖/覆盖率 → coverage`；`最大簇/孤立/连通簇 → cluster`
- 实体：`球/颗粒/圆盘/传感器 → sph`；`圆柱/纤维/线段/棒/针 → seg`；两者都出现 → 混合填充
- 维度：`二维/平面/正方形 → dim=2`；`三维/空间/立方体 → dim=3`；默认 3
- 数字：半径、长度、盒长（`边长 X` / `X×X×X`）、数量（`N 个/颗/根`）、体积分数（`体积分数 X`）
- **原则：不默默编造关键参数**——每个默认值（盒长 500、r=30、delta=1.8、周期轴、网格范围、种子等）都在「模型假设」区列出；不确定的判断进「解析提醒」（珊瑚橙）。

### LLM 适配预留

`MODEL_PROVIDER=local`（默认，本地规则，零网络调用）。预留环境变量
`MODEL_PROVIDER` / `MODEL_API_KEY` / `MODEL_ENDPOINT`——接入真实 LLM 时只需在
`web_app.py` 的 `build_from_question` 加一个 provider 分支，API 契约不变。

## 结果区

- **答案区间**：目标类型 / 参数点数量 / MC 次数 / 估计值 / 95% CI / 命中次数 / 阈值反解 x* / 种子 / 复现命令
- **曲线**（网格结果）：均值点 + CI 误差线 + 阈值水平线 + x* 竖线（SVG 手绘，无依赖）；单次实验显示区间条
- **逐档明细表**：每档 φ/数量、实体数、均值、CI、命中（binary）
- **可核验区**：最终 JSON（规范化后）/ 模型假设 / 引擎路径 / MC 次数 / 种子 / 运行时间 / 产物目录；一键复制 JSON、下载 problem.json、下载报告、复制复现命令

## 测试

```bash
python -m unittest tests.test_web_api -v
```

覆盖：health、examples、自动建模（支持/不支持/默认值列出）、run 强制 n≥500、
非法 JSON → 400 中文、`parse_spec` 校验错误 → 400、任务轮询到 done、产物下载、任务不存在 → 404。

## 合规

本 Web 应用为通用建模工具，仅在本地运行，不含任何竞赛题目原文或附件数据；
内置示例均为抽象渗透/覆盖问题（见 `examples/`）。
