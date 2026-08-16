# 前端改造契约（建模实验台 v2）

## 任务

改造 `web/index.html`、`web/app.js`、`web/styles.css` 三个文件，把「随机模拟专用」的建模实验台升级为**通用数学建模平台**前端。**保留既有 geometry 随机模拟的全部功能**（曲线/区间条/逐档表），在其上增加统一 ModelSpec 模式。

技术约束：原生 JS + SVG，**零外部依赖**（无框架、无 CDN）。文件编码 UTF-8。中文界面。

## 后端 API 契约（已实现并验证，勿改后端）

### GET /api/health
```json
{"ok":true,"app":"建模实验台","mc_min":500,"default_seed":20260816,
 "model_count":12,"status_count":{"implemented":12},
 "model_provider":"local","engine_file":"C:\\...\\generic_kernel.py"}
```

### GET /api/model-types
```json
{"ok":true,"schema_version":"1.0","model_provider":"local",
 "status_count":{"implemented":12},
 "models":[{"model_type":"equation.univariate","display_name":"一元方程求根",
   "category":"equation","status":"implemented",
   "intervals":["numerical_error_bound","sensitivity_range"],
   "dependencies":[],"description":"…",
   "example":{...真实可运行的 ModelSpec...},
   "fields":{"parameters.f":"方程表达式 f(x)（支持 x**2、sin(x)、exp(x)、pi、e）",...}}]}
```
status 取值：`implemented` / `experimental` / `missing_dependency` / `unsupported`。

### POST /api/model  请求 `{"question":"一句话问题"}`
```json
// 成功（supported=true）：
{"ok":true,"supported":true,"model_type":"equation.univariate",
 "confidence":0.7,"matched":["方程","的根"],
 "spec":{...统一 ModelSpec 草稿（skeleton 示例，question 已覆盖）...},
 "assumptions":["自动识别为模型类型：…（置信度 0.70）","模型假设与参数请在确认区核对后运行"],
 "warnings":["自动建模结果需人工确认：自然语言生成的模型不是数学证明"]}
// geometry 特殊：额外返回 legacy_spec（旧字段结构，含 entities/grid/target/connect/mc）
// 未识别（supported=false）：
{"ok":true,"supported":false,"model_type":null,"confidence":0.0,
 "candidates":["equation.univariate",...],"message":"未能高置信度识别问题类型…",
 "spec":null}
```
**前端必须展示 assumptions 与 warnings（人工确认区），supported=false 时让用户手动选择模型类型。**

### POST /api/run  请求 `{"spec":{统一ModelSpec或旧geometry spec},"assumptions":[],"warnings":[]}`
```json
{"ok":true,"job_id":"3a178acaa24e","model_type":"equation.univariate",
 "spec":{...回显完整 spec 含默认值...}}   // geometry 模式另有 n_mc 字段
```

### GET /api/job/<id>  轮询
```json
{"ok":true,"id":"...","status":"queued|running|done|error","progress":5,
 "result":{...见下...}}   // done/error 时才有 result
```

**result（建模模式，有 model_type 字段）**：
```json
{"model_type":"equation.univariate","model_name":"求方程 x²-2=0 的根（黄金数验证）",
 "summarize":{"title":"…","items":[["解 x*","1.4142"],["残差","0"],...]},
 "diagnostics":{"expression":"x**2 - 2","n_roots":1,"method":"brentq（区间二分）",...},
 "plot":{...图元，见下...},
 "result":{
   "model_name":"…","status":"solved","error":null,
   "estimate":{"value":1.4142135623731364,"unit":null,"label":"解 x*"},
   "confidence_interval":{"lower":…,"upper":…,"level":0.95,"method":"…"},   // 可选
   "prediction_interval":{...},          // 可选（回归预测）
   "numerical_error_bound":{"value":1e-10,"method":"…","tolerance":1e-10},  // 可选
   "sensitivity_range":{"variable":"解 x*","lower":…,"upper":…,"method":"数值常量 ±1% 扰动","note":"…"},  // 可选
   "optimality_gap":{"value":0.0,"method":"…"},   // 可选（优化）
   "diagnostics":{...},
   "assumptions":["..."],"warnings":["..."],
   "evidence":{...}},
 "report_text":"…","engine":"modeling/adapters/equation_univariate.py",
 "elapsed_sec":0.03,"job_dir":"C:\\...\\jobs\\3a178acaa24e",
 "files":["求方程 x² - 2 = 0 的根（黄金数验证）_report.txt","result.json","result_summary.csv"]}
```
注意：`confidence_interval`/`prediction_interval` 的 lower/upper 可能是**数值**（标量）或**数组**（如 logistic 每系数一组，此时格式 `{"lower":[0.1,0.2],"upper":[0.3,0.4]}`）。渲染时按类型处理。

**result（geometry 模式，无 model_type）**：旧结构
```json
{"result":{"points":[{x,n_entities,stats:{kind:'binary',p_hat,ci95,n_hit,n_mc},iso?}...],
  "grid":{"var":"phi","values":[...]},"target":{"type":"cond","faces":{...}},
  "threshold":{"x_star":0.23,"target":0.5,"x_name":"phi"}?},
 "spec":{旧 geometry spec},"assumptions":[...],"warnings":[...],
 "engine":"generic_kernel.py","n_mc":500,"seed":20260816,
 "elapsed_sec":1.2,"job_dir":"...","files":["report.txt","report.png","result.json","result_summary.csv"]}
```
geometry 模式兼容：顶层也有 points/grid/threshold/target/n_mc/seed/name/dim/box/periodic（旧前端 app.js 直接读 result.result.points 也行）。

### GET /api/job/<id>/file?name=<files 中的文件名>
下载任务产物（文件名必须来自 result.files 列表）。`report.png` 仅 geometry 模式存在。

## plot 图元协议（渲染器按 kind 分派）

| kind | 字段 | 说明 |
|---|---|---|
| `curve` | `{x_label,y_label,zero?,series:[{label,xs:[],ys:[]}],sens_range?}` | 一元方程：f(x) 曲线 + zero 零点竖线 + sens_range 竖线；ODE：y(t) 多序列轨迹 |
| `scatter_line` | `{x_label,y_label,series:[{label,xs,ys}]}` | 一元回归：数据散点（残差不用画） |
| `residuals` | `{x_label,y_label,ys:[]}` | 多元回归残差散点（x=索引） |
| `bar_ci` | `{labels:[],values:[],lower:[],upper:[],x_label,y_label}` | 系数/组均值 ±95% CI 误差棒 |
| `hist` | `{x_label,y_label,sample:[]}` | Bootstrap 分布直方图（~40 bins） |
| `lp2d` | `{x_star:[x1,x2],z_star,objective:{type,coeffs},constraints:[{type:'<=',coeffs,rhs},...]}` | 2 变量优化：画可行域（约束半平面交集）+ 目标等高线 + 最优解点 |
| `geometry_engine` | — | geometry：沿用现有 renderChart/renderTable（读 result.points 等旧结构） |
| `none` | — | 不显示图表（显示占位文本） |

SVG 尺寸参考现有 drawCurve：viewBox 660×320，深色风格，样式复用 styles.css 里现有类（grid-line/curve-line/curve-dot/ci-line/axis-tick/axis-label/thr-line/xstar-line 等）。

## 区间类型徽标（结果区必须区分，禁止混用）

每个区间字段渲染为带标签的「结果类型标签」卡，附数学含义（不许写错）：
- `confidence_interval`：统计置信区间——参数估计的 95% 置信区间（频率学派：重复采样覆盖参数的概率约 95%）
- `prediction_interval`：预测区间——新观测值所在区间（比 CI 宽，含个体误差）
- `numerical_error_bound`：数值误差界——求解器残差/收敛容差上界（如 |f(x*)| 与 brentq 容差取大），非统计区间
- `sensitivity_range`：敏感性范围——参数扰动下结果的波动范围（确定性传播，非置信区间）
- `optimality_gap`：最优性间隙——解与最优值的差距上界（LP 对偶/MILP mip_gap）
- `diagnostics`：诊断指标
- `assumptions` / `warnings` / `evidence`：假设清单 / 警告 / 证据

## 功能清单（全部实现）

1. **模型类型选择器**（输入区顶部卡片）：
   - 下拉：`/api/model-types` 动态渲染全部 models。implemented 正常可选；experimental 橙色标 `实验性`；missing_dependency 禁选（disabled）标 `缺依赖`；unsupported 禁选标 `未支持`
   - 选中后显示：display_name + status 徽标 + description + intervals 列表 + dependencies
   - 「载入示例」：把该模型 example 填充到编辑器
2. **能力矩阵**：卡片/网格显示全部模型（model_type / display_name / category / status 颜色 / intervals），点击某行即选中该模型
3. **自动建模增强**：POST /api/model 成功后
   - supported=true：spec 填入编辑器；assumptions/warnings 渲染到假设确认区；顶部选择器同步选中 model_type；显示 confidence
   - geometry：还显示「几何参数已自动解析」（可用 legacy_spec 展示旧字段，但编辑器内容用统一 spec）
   - supported=false：显示 candidates 按钮列表（点击即选中该模型并载入示例），不阻塞
4. **ModelSpec 编辑器 + 字段帮助**：编辑器保持 JSON 文本编辑。新增「字段说明」面板：解析当前 JSON（结构合法时），对 example/fields 中已知字段（key 形如 `parameters.f`、`data.X`、`constraints[].type`）在面板列出中文说明。JSON 非法时面板显示解析错误。
5. **运行策略**：保持 MC 次数输入（geometry 模式用）；建模模式中若 spec.simulation.enabled，读 spec.simulation 的 n/seed 并允许编辑（提交时写回 spec.simulation.n/seed），提示「n ≥ 500」；确定性模型（simulation.enabled=false）不显示 MC 输入框
6. **结果区按模型类型动态渲染**：
   - 答案网格（answer-grid）：建模模式用 summarize.items（title + 键值列表）；geometry 用现有 renderAnswerGrid
   - 结果类型标签区（新卡片）：按 result 里存在的区间字段渲染徽标卡（含数学含义与 method）
   - 图表卡：按 plot.kind 分派渲染
   - 逐档明细（geometry）或「诊断指标」卡（建模模式）：diagnostics 键值表 + report_text 折叠（<details>）
   - 复现命令：建模模式 `python -m modeling.cli <name>.json` 或现有 run_problem（用现有文案即可）；geometry 保持现有
   - 下载：JSON（result.json）、CSV（result_summary.csv）、报告（files 里 *_report.txt 或 report.txt）、PNG（仅 geometry files 含 report.png 时显示）
7. **假设确认区**：运行前把 /api/model 返回的 assumptions/warnings 展示；「运行」按钮点击时若存在未确认假设，弹出确认提示（简单 confirm() 即可）
8. **健康区**：health-text 显示 `引擎就绪 · MC ≥ 500 · 12 个模型 · local`
9. **「支持的题型」帮助卡**：改为动态能力矩阵 + 说明「自动建模不是数学证明，运行前请确认模型假设」；删除「方程求解等暂不支持」的旧文案

## 保留项（勿破坏）

- geometry 全流程：autoModel → spec-editor → 运行 → drawCurve/drawIntervalBar/renderTable/renderVerify
- 现有 DOM id 全部保留：question/spec-editor/mc-n/btn-model/btn-run/example-select/model-status/run-status/assumptions/warnings-box/result-empty/result-box/answer-grid/chart-box/chart-title/points-table/verify-meta/final-json/final-assumptions/btn-copy-json/btn-copy-cmd/btn-download-problem/btn-download-report/health-dot/health-text/engine-path
- 新 DOM id 命名加前缀避免冲突：model-select/capability-grid/field-help/result-type-labels/diagnostics-table/report-text/btn-download-csv/btn-download-json/confirm-hint 等

## 验证方式

- 改完后用 `node --check web/app.js` 检查语法（本机有 node）
- 后端在 http://127.0.0.1:8000 已运行（服务勿动），可 curl 验证 API
- 完成后报告：改了哪些文件、新增了哪些 DOM id、语法检查结果
