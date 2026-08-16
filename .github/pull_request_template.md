## 变更内容（Summary）

<!-- 一句话说明本次 PR 做什么 -->

## 关联 issue（Related issues）

Fixes #

## 检查清单（Checklist）

- [ ] 未重写已验证的数学核心（generic_kernel / verify_kernel / geometry.monte_carlo 适配器）
- [ ] 新增/修改的模型如实更新 `MODEL_CAPABILITIES.md`（stable / experimental / unsupported 三态）
- [ ] 区间类型符合 `docs/result-semantics.md` 语义（未引入泛化 95% CI）
- [ ] 有对应测试（`tests/`），且 `pytest -q` 全绿
- [ ] 如涉及引擎改动，`python verify/compare_generic.py 200 20260816` 保持 ALL PASS 0 分歧
- [ ] 无本机绝对路径、无密钥、无竞赛题目内容
- [ ] 依赖变更同步更新 `pyproject.toml` / `requirements*.txt`

## 测试结果（Test evidence）

```text
# 粘贴关键测试输出
```

## 核验说明（Verification notes）

<!-- 按核验优先流程：事实/推测/观点标注；未核实内容如实说明 -->
