# 安全说明

## 模型设计与本地运行

- **表达式解析**：`sympy.sympify` 安全解析，**不使用 eval**——用户提供的
  表达式不会执行任意 Python 代码。
- **本地服务**：`web_app.py` 默认绑定 `127.0.0.1`，仅本机可访问。
  如暴露到局域网/公网，请自行评估：上传/提交的内容按不可信输入处理，
  且服务无认证（不建议公网部署）。
- **下载白名单**：`/api/jobs/<id>/download` 只允许 `result.json`、
  `report.txt`、`report.png` 及结果 `files` 列表内的文件名，且必须为
  `os.path.basename`（拒绝路径穿越）。
- **输入校验**：所有 ModelSpec 经 `ModelSpec.validate()` 与适配器
  `validate()` 双重校验；非法输入抛 `ModelSpecError`，不静默出错。

## 报告问题

发现安全问题（含表达式解析绕过、路径穿越、注入等），请**不要**公开讨论，
直接联系仓库维护者并附最小复现。修复后欢迎通过 PR 提交回归测试。
