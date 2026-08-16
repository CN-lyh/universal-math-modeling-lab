# Changelog

所有重要变更均记录在此文件。格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- 初始开源发布准备（v0.1.0 之前）：
  - `pyproject.toml` 可安装包结构（`pip install -e .` / `.[all]` / `.[dev]`）
  - `MODEL_CAPABILITIES.md` 真实能力矩阵（stable / experimental / unsupported 三态）
  - `verify/verify_kernel_ref.py` 纳入本仓库（0 分歧验证的独立参考实现）
  - CI 矩阵覆盖 Python 3.10 / 3.11 / 3.12

### Changed

- `verify/compare_generic.py`、`verify/adversarial_check.py`：移除本机兄弟项目路径引用，
  参考实现改为仓库内 `verify/verify_kernel_ref.py`
- `web_app.py`：
  - API 错误响应不再返回 traceback（防止本机绝对路径泄露），新增 `_sanitize_error` 清洗
  - 请求体大小上限 2MB（`MAX_JSON_BYTES`）
  - 启动时自动清理超过 7 天的 `jobs/` 产物，内存任务上限 200（`_cleanup_old_jobs`）

### Security

- 错误信息路径清洗；下载接口白名单（`os.path.basename`）；默认绑定 `127.0.0.1`；
  表达式解析用 sympy（非 eval）；`.env` 不入库；默认 local 模式无需外部 API

## [0.1.0] - 2026-08-16

首个可发布版本：通用数学建模平台（12 个已实现模型 + 网页工作台 + 统一 ModelSpec/ResultSpec）。

### Added

- 统一建模架构 `modeling/`：`schema.py`（ModelSpec/ResultSpec）、`registry.py`、
  `router.py`（自然语言路由）、`adapters/`（12 个模型适配器）、`capabilities.json`
- 12 个已实现模型：geometry.monte_carlo / equation.univariate / equation.nonlinear /
  ode.ivp / optimization.linear / optimization.milp / optimization.nonlinear /
  regression.linear / regression.logistic / statistics.inference / statistics.anova /
  simulation.bootstrap
- 统一输入输出协议与 5 类区间语义（confidence / prediction / error bound /
  sensitivity / optimality gap），禁止泛化 95% CI
- 网页工作台 `web/`（模型选择器、能力矩阵、ModelSpec 编辑器、假设确认、
  结果类型标签、SVG 图元渲染、下载）
- 验证体系：`verify/compare_generic.py`（41 项 0 分歧）、`verify/adversarial_check.py`（11 项）
- 测试套件：`tests/`（72 passed + 72 subtests）
- 文档：README / README_EN / docs/（model-spec、result-semantics、model-capability-matrix）
- 合规：MIT LICENSE、CONTRIBUTING、SECURITY、CODE_OF_CONDUCT、GitHub Actions CI
