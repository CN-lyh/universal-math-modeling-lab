# 贡献指南

感谢你愿意为 math-model-runner 贡献代码。请先阅读 [README.md](README.md)
与 [docs/](docs/) 下的规范，并遵守以下约定。

## 新模型适配器的要求（硬性门槛）

新增 `implemented` 模型必须同时满足：

1. **真实求解算法**：scipy / statsmodels / numpy 等真实求解，
   禁止空函数、伪造数据、伪造区间。
2. **统一协议**：在 `modeling/adapters/` 下实现
   `validate(spec) / solve(spec) / summarize(result) / diagnostics(result) /
   plot(result) / report(result)`，并注册进 `adapters/__init__.py` 的
   `register_all()`（幂等）。
3. **正确区间语义**：只声明并有依据地返回自己的区间类型
   （见 [docs/result-semantics.md](docs/result-semantics.md)）。
   统计推断模型才返回置信区间；确定性模型不得返回 CI。
4. **示例 + 测试**：在 `modeling/skeletons.py` 提供可求解示例；
   在 `tests/` 提供已知数值答案、边界、非法输入、可复现性测试。
5. **500 次规则**：随机模拟类模型 n ≥ 500 默认 1000，种子复现。
6. **能力矩阵**：运行
   `python -c "import modeling; modeling.import_adapters(); from modeling.registry import REGISTRY; REGISTRY.dump_capabilities()"`
   刷新 `modeling/capabilities.json`，并同步
   [docs/model-capability-matrix.md](docs/model-capability-matrix.md)。
7. **前端展示**：结果页能按模型类型渲染（plot 图元协议见
   [docs/frontend-contract.md](docs/frontend-contract.md)）。

## 提交前检查

```bash
python -m compileall .
python -m pytest tests/ -q                    # 必须全绿
python verify/compare_generic.py 200 20260816 # 引擎 0 分歧矩阵（改动引擎时）
python verify/adversarial_check.py            # 对抗套件（改动引擎时）
```

## 代码约定

- Python 3.10+，中文注释与错误信息（面向中文用户）。
- 区间字段的数学含义必须在适配器 docstring 与报告里写明。
- 求解失败必须 `status="error"` 如实报告，不得伪装成有解。
- 不重写 `generic_kernel.py` / `verify_kernel.py` 的已验证数学；
  需要新几何能力时先加 0 分歧验证再接入。

## 合规红线

- 仓库（含测试与文档）不得包含任何竞赛题目原文、附件数据或答案链。
- 比赛期间（如 CUMCM）禁止在任何平台发布/讨论题目相关内容；验证他人答案
  属于违规行为。开源发布前请自查零竞赛材料。

## 提交信息

遵循 Conventional Commits：`feat:` / `fix:` / `docs:` / `test:` / `refactor:`。
