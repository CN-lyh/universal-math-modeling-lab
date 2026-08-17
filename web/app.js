/* 建模实验台 —— 通用数学建模平台前端
   原生 JS + SVG，零外部依赖。
   双模式：
   - 建模模式（result.model_type 存在且 plot.kind !== 'geometry_engine'）
   - geometry 模式（旧随机模拟：无 model_type，或 plot.kind === 'geometry_engine'） */
'use strict';

const $ = (id) => document.getElementById(id);
const TARGET_NAMES = {
  cond: '导通概率 (cond)',
  coverage: '覆盖率 (coverage)',
  cluster: '连通簇统计 (cluster)',
};

/* ---------------- 常量：状态 / 区间类型 / 图元 / 诊断 ---------------- */
const STATUS_META = {
  implemented: { label: '已实现', cls: 'ok' },
  experimental: { label: '实验性', cls: 'exp' },
  missing_dependency: { label: '缺依赖', cls: 'dep' },
  unsupported: { label: '未支持', cls: 'dep' },
};

// 区间类型徽标：标签 + 数学含义（与后端语义严格对应）
const INTERVAL_META = {
  confidence_interval: {
    label: '置信区间',
    key: 'confidence_interval',
    meaning: '统计置信区间——参数估计的 95% 置信区间（频率学派：重复采样覆盖参数的概率约 95%）',
  },
  prediction_interval: {
    label: '预测区间',
    key: 'prediction_interval',
    meaning: '预测区间——新观测值所在区间（比 CI 宽，含个体误差）',
  },
  numerical_error_bound: {
    label: '数值误差界',
    key: 'numerical_error_bound',
    meaning: '数值误差界——求解器残差/收敛容差上界（如 |f(x*)| 与 brentq 容差取大），非统计区间',
  },
  sensitivity_range: {
    label: '敏感性范围',
    key: 'sensitivity_range',
    meaning: '敏感性范围——参数扰动下结果的波动范围（确定性传播，非置信区间）',
  },
  optimality_gap: {
    label: '最优性间隙',
    key: 'optimality_gap',
    meaning: '最优性间隙——解与最优值的差距上界（LP 对偶/MILP mip_gap）',
  },
};

const SERIES_COLORS = ['#2dd4bf', '#ff8a65', '#7f9cf5', '#f6ad55', '#a78bfa', '#f472b6'];

const PLOT_KIND_NAMES = {
  curve: '函数曲线 / 轨迹',
  scatter_line: '数据散点',
  residuals: '残差散点',
  bar_ci: '系数 / 组均值 ±95% CI',
  hist: 'Bootstrap 分布直方图',
  lp2d: '二维线性规划可行域',
  geometry_engine: '结果曲线',
  none: '（无图表）',
};

const DIAG_LABELS = {
  r2: 'R²', r2_adj: '调整 R²', f: 'F 统计量', f_p: 'F 检验 p 值',
  aic: 'AIC', mse: '均方误差', n: '样本数', k: '参数个数',
  residual: '残差', method: '方法', solutions: '全部解',
  n_roots: '解的个数', expression: '表达式',
  tvalues: 't 值', pvalues: 'p 值',
};

const CATEGORY_LABELS = {
  equation: '方程',
  geometry: '几何模拟',
  ode: '常微分方程',
  optimization: '优化',
  regression: '回归',
  simulation: '模拟',
  statistics: '统计',
};

const state = {
  health: null,
  jobId: null,
  pollTimer: null,
  lastResult: null,   // {result, spec, assumptions, warnings, elapsed_sec, engine, job_dir, files}
  question: '',
  submittedSpec: null, // /api/run 回显的完整 spec（建模模式 result 顶层不含 spec）
  models: [],          // /api/model-types 列表
  modelsByType: {},    // model_type -> model
  selectedModelType: null,
  pendingAssumptions: [],
  pendingWarnings: [],
  assumptionsConfirmed: false,
};

/* ---------------- 基础请求 ---------------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  // 服务启用口令但登录失效/未登录：跳转登录页（登录成功后回首页）
  if (res.status === 401 && !location.pathname.startsWith('/login')) {
    location.href = '/login';
    return { status: res.status, body: null };
  }
  let body;
  try { body = await res.json(); } catch { body = null; }
  return { status: res.status, body };
}

function showStatus(el, text, cls) {
  el.hidden = false;
  el.textContent = text;
  el.className = 'status-line' + (cls ? ' ' + cls : '');
}

/* ---------------- 初始化 ---------------- */
async function init() {
  bindEvents();
  await checkHealth();
  await loadModelTypes();
  await loadExamples();
  try {
    const q = document.querySelector('#sample-question');
    $('question').value = q.textContent;
    await autoModel();
  } catch (e) { /* 首次自动建模失败不阻塞 */ }
}

function bindEvents() {
  $('btn-model').addEventListener('click', autoModel);
  $('sample-question').addEventListener('click', async () => {
    $('question').value = $('sample-question').textContent;
    await autoModel();
  });
  $('model-select').addEventListener('change', (e) => {
    if (e.target.value) selectModel(e.target.value);
    else clearModelInfo();
  });
  $('btn-load-example').addEventListener('click', loadModelExample);
  $('capability-grid').addEventListener('click', (e) => {
    const item = e.target.closest('.cap-item');
    if (!item || item.classList.contains('cap-disabled')) return;
    selectModel(item.dataset.mt);
  });
  $('example-select').addEventListener('change', (e) => {
    const idx = e.target.value;
    if (!idx) return;
    const spec = state.examples[parseInt(idx, 10)].spec;
    clearPendingAssumptions();
    $('spec-editor').value = JSON.stringify(spec, null, 2);
    $('btn-run').disabled = false;
    syncEditorUi();
    hideResult();
  });
  $('btn-format').addEventListener('click', formatEditor);
  $('btn-run').addEventListener('click', runSimulation);
  // 用户手动编辑 spec：旧的自动解析假设不再适用，清空待确认状态
  $('spec-editor').addEventListener('input', () => {
    clearPendingAssumptions();
    syncEditorUi();
  });
  $('btn-copy-json').addEventListener('click', () => {
    const s = (state.lastResult && (state.lastResult.spec || state.submittedSpec)) || {};
    copyText(JSON.stringify(s, null, 2), 'JSON 已复制');
  });
  $('btn-copy-cmd').addEventListener('click', () =>
    copyText('python run_problem.py problem.json -o output/', '复现命令已复制'));
  $('btn-download-problem').addEventListener('click', downloadProblemJson);
  $('btn-download-json').addEventListener('click', () =>
    downloadJobFile('result.json', '已开始下载 result.json'));
  $('btn-download-csv').addEventListener('click', () =>
    downloadJobFile('result_summary.csv', '已开始下载 result_summary.csv'));
  // 注意：btn-download-report / btn-download-png 在 renderVerify() 里按 job 产物动态绑定
}

async function checkHealth() {
  try {
    const { body } = await api('/api/health');
    if (body && body.ok) {
      state.health = body;
      $('health-dot').className = 'dot ok';
      $('health-text').textContent =
        '引擎就绪 · MC ≥ ' + body.mc_min + ' · ' +
        (body.model_count || 0) + ' 个模型 · ' + body.model_provider;
      $('engine-path').textContent = body.engine_file;
    } else {
      throw new Error('health 异常');
    }
  } catch (e) {
    $('health-dot').className = 'dot err';
    $('health-text').textContent = '无法连接后端服务';
  }
}

async function loadExamples() {
  try {
    const { body } = await api('/api/examples');
    if (!body || !body.ok) return;
    state.examples = body.examples;
    const sel = $('example-select');
    body.examples.forEach((ex, i) => {
      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = (ex.spec && ex.spec.name) || ex.file;
      sel.appendChild(opt);
    });
  } catch (e) { /* 示例加载失败不阻塞主流程 */ }
}

/* ---------------- 模型类型选择器 / 能力矩阵 ---------------- */
async function loadModelTypes() {
  try {
    const { body } = await api('/api/model-types');
    if (!body || !body.ok) return;
    state.models = body.models || [];
    state.modelsByType = {};
    state.models.forEach((m) => { state.modelsByType[m.model_type] = m; });
    renderModelSelect();
    renderCapabilityGrid();
  } catch (e) {
    $('model-select').innerHTML =
      '<option value="">— 模型列表加载失败 —</option>';
  }
}

function renderModelSelect() {
  const sel = $('model-select');
  sel.innerHTML = '<option value="">— 选择模型类型 —</option>';
  state.models.forEach((m) => {
    const opt = document.createElement('option');
    opt.value = m.model_type;
    const dis = STATUS_META[m.status] || { label: m.status };
    let txt = m.display_name + '（' + m.model_type + '）';
    if (m.status === 'experimental') txt += ' · 实验性';
    if (m.status === 'missing_dependency') { opt.disabled = true; txt += ' · 缺依赖'; }
    if (m.status === 'unsupported') { opt.disabled = true; txt += ' · 未支持'; }
    opt.textContent = txt;
    sel.appendChild(opt);
  });
}

function selectModel(mt) {
  const m = state.modelsByType[mt];
  if (!m) return;
  state.selectedModelType = mt;
  $('model-select').value = mt;
  showModelInfo(m);
  $('candidates-box').hidden = true;
  $('capability-grid').querySelectorAll('.cap-item').forEach((el) => {
    el.classList.toggle('cap-selected', el.dataset.mt === mt);
  });
}

function clearModelInfo() {
  state.selectedModelType = null;
  $('model-info').hidden = true;
  $('btn-load-example').disabled = true;
}

function showModelInfo(m) {
  const st = STATUS_META[m.status] || { label: m.status, cls: '' };
  $('model-info').hidden = false;
  $('model-display-name').textContent = m.display_name;
  const badge = $('model-status-badge');
  badge.className = 'badge ' + st.cls;
  badge.textContent = st.label;
  $('model-description').textContent = m.description || '';
  const intervals = (m.intervals || []).map((i) => {
    const meta = INTERVAL_META[i];
    return '<span class="chip">' + escapeHtml(meta ? meta.label : i) + '</span>';
  });
  $('model-intervals').innerHTML = intervals.length
    ? '区间类型：' + intervals.join('')
    : '区间类型：—';
  const deps = $('model-dependencies');
  if (m.dependencies && m.dependencies.length) {
    deps.hidden = false;
    deps.textContent = '依赖：' + m.dependencies.join(', ');
  } else {
    deps.hidden = true;
  }
  $('btn-load-example').disabled = false;
}

function clearPendingAssumptions() {
  state.pendingAssumptions = [];
  state.pendingWarnings = [];
  state.assumptionsConfirmed = false;
  $('confirm-hint').hidden = true;
}

function loadModelExample() {
  const m = state.modelsByType[state.selectedModelType];
  if (!m || !m.example) return;
  clearPendingAssumptions();
  $('spec-editor').value = JSON.stringify(m.example, null, 2);
  $('btn-run').disabled = false;
  syncEditorUi();
  showStatus($('model-status'),
    '已载入「' + m.display_name + '」示例模板，可编辑后运行', 'ok');
  hideResult();
}

function renderCapabilityGrid() {
  $('capability-grid').innerHTML = state.models.map((m) => {
    const st = STATUS_META[m.status] || { label: m.status, cls: '' };
    const dis = m.status === 'missing_dependency' || m.status === 'unsupported';
    return '<div class="cap-item' + (dis ? ' cap-disabled' : '') +
      '" data-mt="' + m.model_type + '" title="' +
      escapeHtml(m.description || '') + '">' +
      '<div class="cap-top"><span class="cap-name">' +
      escapeHtml(m.display_name) + '</span>' +
      '<span class="badge ' + st.cls + '">' + st.label + '</span></div>' +
      '<div class="cap-mt">' + m.model_type + '</div>' +
      '<div class="cap-cat">' + escapeHtml(categoryLabel(m.category)) +
      ' · ' + (m.intervals || []).map((i) => {
        const meta = INTERVAL_META[i];
        return '<span class="chip">' + escapeHtml(meta ? meta.label : i) + '</span>';
      }).join('') + '</div>' +
      '</div>';
  }).join('');
}

function categoryLabel(cat) {
  return CATEGORY_LABELS[cat] || cat || '—';
}

function renderCandidates(candidates) {
  const box = $('candidates-box');
  if (!candidates || !candidates.length) { box.hidden = true; return; }
  box.hidden = false;
  $('candidates-list').innerHTML = candidates.map((mt) => {
    const m = state.modelsByType[mt];
    return '<button class="btn ghost" type="button" data-mt="' + mt + '">' +
      escapeHtml(m ? m.display_name : mt) + '</button>';
  }).join('');
  $('candidates-list').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      selectModel(b.dataset.mt);
      loadModelExample();
    });
  });
}

/* ---------------- 自动建模 ---------------- */
async function autoModel() {
  const q = $('question').value.trim();
  if (!q) {
    showStatus($('model-status'), '请先输入问题描述', 'error');
    return;
  }
  state.question = q;
  const btn = $('btn-model');
  btn.disabled = true;
  showStatus($('model-status'), '正在解析…');
  try {
    const { body } = await api('/api/model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
    });
    if (!body || !body.ok) {
      showStatus($('model-status'),
        (body && body.error) || '解析失败，请重试', 'error');
      return;
    }
    state.pendingAssumptions = body.assumptions || [];
    state.pendingWarnings = body.warnings || [];
    state.assumptionsConfirmed = false;
    $('confirm-hint').hidden = true;
    if (!body.supported) {
      showStatus($('model-status'),
        '⚠ ' + (body.message ||
          ((body.warnings || [])[0]) || '未能识别到明确模型类型'), 'error');
      renderCandidates(body.candidates || []);
      $('assumptions').hidden = true;
      hideResult();
      return;
    }
    $('spec-editor').value = JSON.stringify(body.spec, null, 2);
    $('btn-run').disabled = false;
    syncEditorUi();
    selectModel(body.model_type);
    renderAssumptions(body.assumptions, body.warnings);
    if (body.model_type === 'geometry.monte_carlo') {
      showStatus($('model-status'),
        '几何参数已自动解析（统一 ModelSpec），请核对假设后运行', 'ok');
    } else {
      const m = state.modelsByType[body.model_type];
      showStatus($('model-status'),
        '自动识别为「' + (m ? m.display_name : body.model_type) +
        '」（置信度 ' + (body.confidence || 0).toFixed(2) +
        '），请核对假设与参数后运行', 'ok');
    }
    hideResult();
  } catch (e) {
    showStatus($('model-status'), '请求失败：' + e.message, 'error');
  } finally {
    btn.disabled = false;
  }
}

function renderAssumptions(assumptions, warnings) {
  const box = $('assumptions');
  box.hidden = false;
  $('assumptions-list').innerHTML =
    assumptions.map((a) => '<li>' + escapeHtml(a) + '</li>').join('');
  const wb = $('warnings-box');
  if (warnings && warnings.length) {
    wb.hidden = false;
    $('warnings-list').innerHTML =
      warnings.map((w) => '<li>' + escapeHtml(w) + '</li>').join('');
  } else {
    wb.hidden = true;
  }
}

/* ---------------- 编辑器同步：字段帮助 / MC 输入 ---------------- */
function syncEditorUi() {
  $('btn-run').disabled = !$('spec-editor').value.trim();
  renderFieldHelp();
  syncMcInput();
}

function syncMcInput() {
  let spec = null;
  try { spec = JSON.parse($('spec-editor').value); } catch (e) { /* 保持现状 */ }
  const mcBox = $('mc-label-box');
  const note = $('mc-note');
  if (spec && typeof spec === 'object' && spec.model_type) {
    // 建模模式：按 spec.simulation.enabled 决定是否显示 MC 输入
    const sim = spec.simulation;
    const enabled = !sim || sim.enabled !== false;
    if (enabled) {
      mcBox.hidden = false;
      note.hidden = true;
      const n = sim && sim.n;
      if (n && Number.isFinite(n)) $('mc-n').value = n;
    } else {
      mcBox.hidden = true;
      note.hidden = false;
      note.textContent = '确定性模型（simulation.enabled=false），无需 MC 次数。';
    }
  } else {
    // 旧 geometry spec
    mcBox.hidden = false;
    note.hidden = true;
  }
}

function renderFieldHelp() {
  const box = $('field-help');
  const list = $('field-help-list');
  let spec = null;
  try {
    spec = JSON.parse($('spec-editor').value);
  } catch (e) {
    box.hidden = false;
    list.innerHTML = '<div class="fh-err">JSON 解析错误：' +
      escapeHtml(e.message) + '</div>';
    return;
  }
  if (!spec || typeof spec !== 'object') { box.hidden = true; return; }
  const model = state.modelsByType[spec.model_type];
  if (!model || !model.fields) { box.hidden = true; return; }
  const keys = Object.keys(model.fields);
  const rows = keys
    .filter((k) => hasFieldPath(spec, k))
    .map((k) => '<div class="fh-item"><span class="fh-key">' +
      escapeHtml(k) + '</span><span class="fh-desc">' +
      escapeHtml(model.fields[k]) + '</span></div>');
  if (!rows.length) { box.hidden = true; return; }
  list.innerHTML = rows.join('');
  box.hidden = false;
}

function hasFieldPath(spec, path) {
  const parts = path.split('.');
  let node = spec;
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    const m = p.match(/^([^\[]+)\[\]$/);
    if (m) {
      const arr = node && node[m[1]];
      return Array.isArray(arr) && arr.length > 0;
    }
    if (node == null || typeof node !== 'object') return false;
    node = node[p];
  }
  return node !== undefined && node !== null;
}

/* ---------------- 运行 ---------------- */
function formatEditor() {
  try {
    const spec = JSON.parse($('spec-editor').value);
    $('spec-editor').value = JSON.stringify(spec, null, 2);
    showStatus($('model-status'), 'JSON 已格式化', 'ok');
  } catch (e) {
    showStatus($('model-status'), 'JSON 格式错误：' + e.message, 'error');
  }
}

function parseEditorSpec() {
  try {
    return JSON.parse($('spec-editor').value);
  } catch (e) {
    showStatus($('run-status'), 'JSON 格式错误：' + e.message +
      '。请检查括号与逗号，或点击「格式化」查看具体位置。', 'error');
    return null;
  }
}

async function runSimulation() {
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
  // 假设确认：存在未确认假设时弹确认提示
  if (state.pendingAssumptions.length && !state.assumptionsConfirmed) {
    const list = state.pendingAssumptions.map((a) => '· ' + a).join('\n');
    const warn = state.pendingWarnings.length
      ? '\n另有 ' + state.pendingWarnings.length + ' 条解析提醒（见假设区）。'
      : '';
    const ok = window.confirm('以下模型假设尚未确认：\n\n' + list +
      '\n' + warn + '\n\n是否确认假设并继续运行？');
    if (!ok) {
      showStatus($('run-status'), '已取消：请先核对假设区（上方「模型假设与默认值」）', 'info');
      return;
    }
    state.assumptionsConfirmed = true;
    const hint = $('confirm-hint');
    hint.hidden = false;
    hint.textContent = '✓ 假设已确认';
    hint.className = 'status-line ok';
  }
  const spec = parseEditorSpec();
  if (!spec) return;
  const n = parseInt($('mc-n').value, 10);
  const mcVisible = !$('mc-label-box').hidden;
  if (mcVisible && (!n || n < 500)) {
    showStatus($('run-status'),
      'MC 次数必须 ≥ 500（当前 ' + n + '）。次数过少结果不可信。', 'error');
    return;
  }
  // MC 输入框为权威值：建模模式写回 spec.simulation，geometry 写回 spec.mc
  if (spec.model_type && !spec.mc) {
    if (spec.simulation && spec.simulation.enabled !== false) {
      if (mcVisible) spec.simulation.n = n;
      if (!spec.simulation.seed) spec.simulation.seed = (state.health || {}).default_seed || 20260816;
    }
  } else {
    if (!spec.mc) spec.mc = {};
    if (mcVisible) spec.mc.n = n;
  }
  const btn = $('btn-run');
  btn.disabled = true;
  btn.textContent = '⏳ 运行中…';
  showStatus($('run-status'), '正在提交任务…', 'info');
  hideResult();
  try {
    // 当前问题的假设（autoModel 产出）优先；否则回退到上次运行回显
    const submitAssumptions = state.pendingAssumptions.length
      ? state.pendingAssumptions
      : (state.lastAssumptions || []);
    const submitWarnings = state.pendingWarnings.length
      ? state.pendingWarnings
      : (state.lastWarnings || []);
    const { status, body } = await api('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        spec,
        assumptions: submitAssumptions,
        warnings: submitWarnings,
      }),
    });
    if (status !== 200 || !body || !body.ok) {
      showStatus($('run-status'),
        (body && body.error) || '提交失败（HTTP ' + status + '）', 'error');
      return;
    }
    state.jobId = body.job_id;
    state.submittedSpec = body.spec || spec;
    const mcInfo = body.n_mc ? ('（' + body.n_mc + ' 次/档）') : '';
    showStatus($('run-status'), '任务 ' + body.job_id + ' 已提交' + mcInfo + '…', 'info');
    state.pollTimer = setInterval(pollJob, 800);
  } catch (e) {
    showStatus($('run-status'), '请求失败：' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = '▶ 运行模拟';
  }
}

async function pollJob() {
  if (!state.jobId) return;
  const { body } = await api('/api/job/' + state.jobId).catch(() => null);
  if (!body || !body.ok) {
    if (body && body.status === 404) {
      clearInterval(state.pollTimer);
      showStatus($('run-status'), '任务不存在或服务已重启，请重新提交', 'error');
    }
    return;
  }
  if (body.status === 'queued') {
    showStatus($('run-status'), '排队中…', 'info');
  } else if (body.status === 'running') {
    showStatus($('run-status'), '计算运行中（约 ' +
      (body.result ? '完成' : '…') + '）…', 'info');
  } else if (body.status === 'done') {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
    state.lastResult = body.result;
    state.lastAssumptions = body.result.assumptions;
    state.lastWarnings = body.result.warnings;
    if (isModelingResult(body.result)) {
      showStatus($('run-status'), '完成：' + body.result.elapsed_sec +
        ' 秒（' + (body.result.model_name || body.result.model_type) + '）', 'ok');
    } else {
      const pts = geoPoints(body.result).length;
      showStatus($('run-status'), '完成：' + body.result.elapsed_sec +
        ' 秒（' + body.result.n_mc + ' 次/档 × ' + pts +
        ' 档，种子 ' + body.result.seed + '）', 'ok');
    }
    renderResult(body.result);
  } else if (body.status === 'error') {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
    const trace = body.traceback
      ? '\n' + body.traceback.split('\n').slice(-6).join('\n') : '';
    showStatus($('run-status'),
      '运行失败：' + (body.error || '未知错误') + trace, 'error');
  }
}

/* ---------------- 结果渲染：模式分流 ---------------- */
function isModelingResult(p) {
  return !!(p && p.model_type) &&
    !(p.plot && p.plot.kind === 'geometry_engine');
}

function geoPoints(p) {
  if (!p) return [];
  const top = Array.isArray(p.points) && p.points.length ? p.points : null;
  const sub = (p.result && Array.isArray(p.result.points)) ? p.result.points : null;
  return top || sub || [];
}

// 归一化 geometry 数据源：统一 spec 提交（顶层）与旧 spec 提交（result.result）两种结构
function normalizeGeo(p) {
  const top = p || {};
  const sub = (top.result && typeof top.result === 'object') ? top.result : {};
  return {
    points: geoPoints(top),
    grid: top.grid || sub.grid || null,
    target: top.target || sub.target || null,
    threshold: top.threshold || sub.threshold || null,
  };
}

function hideResult() {
  $('result-empty').hidden = false;
  $('result-box').hidden = true;
}

function renderResult(p) {
  state.lastResult = p;
  $('result-empty').hidden = true;
  $('result-box').hidden = false;
  if (isModelingResult(p)) {
    renderModelingResult(p);
  } else {
    renderGeometryResult(p);
  }
  if (window.innerWidth <= 900) {
    $('result-box').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

/* ---------- 建模模式渲染 ---------- */
function renderModelingResult(p) {
  const res = p.result || {};
  // 答案网格：summarize.items
  $('answer-title').textContent =
    (p.summarize && p.summarize.title) || '答案区间';
  renderModelingAnswerGrid(p.summarize);
  // 结果类型标签区
  $('labels-card').hidden = false;
  renderResultTypeLabels(res);
  // 图表：按 plot.kind 分派
  $('chart-title').textContent = p.plot
    ? (PLOT_KIND_NAMES[p.plot.kind] || p.plot.kind)
    : '结果曲线';
  renderPlot(p.plot, $('chart-box'));
  // 诊断指标 + 报告文本
  const diag = p.diagnostics || res.diagnostics || null;
  if (diag && Object.keys(diag).length) {
    $('table-title').textContent = '诊断指标';
    $('diagnostics-block').hidden = false;
    $('diagnostics-table').innerHTML = renderDiagnosticsTable(diag);
    $('report-text').textContent = p.report_text || '';
    $('points-table').innerHTML = '';
  } else {
    $('diagnostics-block').hidden = true;
  }
  // 可核验区
  renderVerify(p);
}

function renderModelingAnswerGrid(summarize) {
  const items = (summarize && summarize.items) || [];
  $('answer-grid').innerHTML = items.map((row, i) => {
    const k = row[0], v = row[1];
    return '<div class="answer-item' + (i === 0 ? ' hl' : '') + '">' +
      '<span class="k">' + escapeHtml(k) + '</span>' +
      '<span class="v">' + escapeHtml(v == null ? '—' : v) + '</span>' +
      '</div>';
  }).join('') || '<p class="hint">本次结果无摘要数据。</p>';
}

/* ---------- 结果类型标签区（区间语义严格区分） ---------- */
function renderResultTypeLabels(res) {
  const box = $('result-type-labels');
  const cards = [];
  Object.keys(INTERVAL_META).forEach((k) => {
    const v = res[k];
    if (v == null) return;
    cards.push(typeLabelCard(k, INTERVAL_META[k], v));
  });
  box.innerHTML = cards.join('') ||
    '<p class="hint">本次结果无区间/误差字段。</p>';
}

function typeLabelCard(k, meta, v) {
  return '<div class="type-label-card">' +
    '<div class="tl-head"><span class="tl-label">' + meta.label +
    '</span><span class="tl-key">' + k + '</span></div>' +
    '<div class="tl-meaning">' + meta.meaning + '</div>' +
    '<div class="tl-value">' + formatIntervalValue(v) + '</div>' +
    (v.method ? '<div class="tl-method">方法：' +
      escapeHtml(String(v.method).replace(/%%/g, '%')) + '</div>' : '') +
    (v.note ? '<div class="tl-note">' + escapeHtml(v.note) + '</div>' : '') +
    '</div>';
}

function formatIntervalValue(v) {
  if (v && (v.lower !== undefined || v.upper !== undefined)) {
    const lo = v.lower, up = v.upper;
    const loArr = Array.isArray(lo) ? lo : (lo == null ? [] : [lo]);
    const upArr = Array.isArray(up) ? up : (up == null ? [] : [up]);
    const n = Math.max(loArr.length, upArr.length);
    if (n > 1 || Array.isArray(lo) || Array.isArray(up)) {
      const rows = [];
      for (let i = 0; i < n; i++) {
        rows.push('<div>系数 ' + (i + 1) + '：[' + fmtNum(loArr[i]) + ', ' +
          fmtNum(upArr[i]) + ']</div>');
      }
      if (v.level) rows.push('<div>置信水平：' + fmtNum(v.level) + '</div>');
      return rows.join('');
    }
    return '[' + fmtNum(lo) + ', ' + fmtNum(up) + ']' +
      (v.level ? '（' + fmtNum(v.level) + '）' : '');
  }
  if (v && v.value !== undefined) {
    return fmtNum(v.value) +
      (v.tolerance !== undefined ? '（容差 ' + fmtNum(v.tolerance) + '）' : '') +
      (v.bound !== undefined ? '（对偶界 ' + fmtNum(v.bound) + '）' : '');
  }
  return '—';
}

function fmtNum(x) {
  if (x === null || x === undefined) return '—';
  if (typeof x === 'object') return JSON.stringify(x);
  const n = Number(x);
  if (!Number.isFinite(n)) return String(x);
  if (n === 0) return '0';
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(6).replace(/\.?0+e/, 'e');
  return String(Number(n.toPrecision(8)));
}

/* ---------- 诊断指标表 ---------- */
function renderDiagnosticsTable(diag) {
  const rows = Object.keys(diag).map((k) => {
    const label = DIAG_LABELS[k] || k;
    let v = diag[k];
    if (Array.isArray(v)) v = v.map(fmtNum).join(', ');
    else if (typeof v === 'object') v = JSON.stringify(v);
    else v = fmtNum(v);
    return '<tr><td>' + escapeHtml(label) + '</td><td>' +
      escapeHtml(String(v)) + '</td></tr>';
  });
  return '<table><thead><tr><th>指标</th><th>值</th></tr></thead><tbody>' +
    rows.join('') + '</tbody></table>';
}

/* ---------- 图元渲染器（按 kind 分派） ---------- */
function renderPlot(plot, box) {
  if (!plot || !plot.kind || plot.kind === 'none') {
    box.innerHTML = '<p class="hint">该模型无图表输出。</p>';
    return;
  }
  const kind = plot.kind;
  if (kind === 'curve') box.innerHTML = drawCurvePlot(plot);
  else if (kind === 'scatter_line') box.innerHTML = drawScatterLinePlot(plot);
  else if (kind === 'residuals') box.innerHTML = drawResidualsPlot(plot);
  else if (kind === 'bar_ci') box.innerHTML = drawBarCIPlot(plot);
  else if (kind === 'hist') box.innerHTML = drawHistPlot(plot);
  else if (kind === 'lp2d') box.innerHTML = drawLP2DPlot(plot);
  else box.innerHTML = '<p class="hint">未知图元类型：' +
    escapeHtml(kind) + '</p>';
}

// 通用坐标轴框架：返回 {s, sx, sy}
function axisFrame(W, H, L, R, T, B, x0, x1, y0, y1, xLabel, yLabel) {
  const sx = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (y) => T + (1 - (y - y0) / (y1 - y0 || 1)) * (H - T - B);
  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="图表">';
  for (let i = 0; i <= 5; i++) {
    const yv = y0 + (y1 - y0) * i / 5, y = sy(yv);
    s += '<line class="grid-line" x1="' + L + '" y1="' + y + '" x2="' +
      (W - R) + '" y2="' + y + '"/>';
    s += '<text class="axis-tick" x="' + (L - 6) + '" y="' + (y + 3.5) +
      '" text-anchor="end">' + fmtTick(yv) + '</text>';
  }
  for (let i = 0; i <= 5; i++) {
    const xv = x0 + (x1 - x0) * i / 5, x = sx(xv);
    s += '<text class="axis-tick" x="' + x + '" y="' + (H - B + 16) +
      '" text-anchor="middle">' + fmtTick(xv) + '</text>';
  }
  if (xLabel) s += '<text class="axis-label" x="' +
    (L + (W - L - R) / 2) + '" y="' + (H - 6) + '" text-anchor="middle">' +
    escapeHtml(xLabel) + '</text>';
  if (yLabel) s += '<text class="axis-label" transform="rotate(-90)" x="' +
    (-(T + (H - T - B) / 2)) + '" y="18" text-anchor="middle">' +
    escapeHtml(yLabel) + '</text>';
  return { s, sx, sy };
}

function fmtTick(x) {
  const n = Number(x);
  if (!Number.isFinite(n)) return String(x);
  const a = Math.abs(n);
  if (a >= 1000) return String(Math.round(n));
  if (a >= 10) return String(Number(n.toFixed(1)));
  if (a >= 0.1) return String(Number(n.toFixed(2)));
  if (a >= 0.001) return String(Number(n.toFixed(4)));
  return n.toExponential(2);
}

function rangeOf(values) {
  const nums = values.filter((v) => Number.isFinite(Number(v))).map(Number);
  if (!nums.length) return [0, 1];
  return [Math.min.apply(null, nums), Math.max.apply(null, nums)];
}

function paddedRange(lo, hi) {
  if (lo === hi) return [lo - 1, hi + 1];
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

/* curve：f(x) 曲线 + zero 零点竖线 + sens_range/vspan 竖线；ODE 多序列轨迹 */
function drawCurvePlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const series = p.series || [];
  let allX = [], allY = [];
  series.forEach((ser) => {
    allX = allX.concat(ser.xs || []);
    allY = allY.concat(ser.ys || []);
  });
  const [x0, x1] = paddedRange.apply(null, rangeOf(allX));
  const [y0, y1] = paddedRange.apply(null, rangeOf(allY));
  const f = axisFrame(W, H, L, R, T, B, x0, x1, y0, y1,
    p.x_label || 'x', p.y_label || 'y');
  let s = f.s;
  const { sx, sy } = f;
  // y=0 参考线
  if (y0 < 0 && y1 > 0) {
    s += '<line class="thr-line" x1="' + L + '" y1="' + sy(0) + '" x2="' +
      (W - R) + '" y2="' + sy(0) + '"/>';
  }
  // 敏感性范围 / vspan 竖线（兼容后端两种字段名）
  const sr = p.sens_range || p.vspan || null;
  if (sr && sr.length === 2 && Number.isFinite(sr[0]) && Number.isFinite(sr[1])) {
    const xA = sx(Math.max(x0, Math.min(x1, sr[0])));
    const xB = sx(Math.max(x0, Math.min(x1, sr[1])));
    s += '<rect x="' + xA + '" y="' + T + '" width="' + (xB - xA) +
      '" height="' + (H - T - B) + '" fill="rgba(255,138,101,0.10)"/>';
    s += '<line class="thr-line" x1="' + xA + '" y1="' + T + '" x2="' + xA +
      '" y2="' + (H - B) + '"/>';
    s += '<line class="thr-line" x1="' + xB + '" y1="' + T + '" x2="' + xB +
      '" y2="' + (H - B) + '"/>';
    s += '<text class="thr-label" x="' + ((xA + xB) / 2) + '" y="' + (T + 12) +
      '" text-anchor="middle">敏感性范围</text>';
  }
  // zero 零点竖线
  if (p.zero !== undefined && p.zero !== null && Number.isFinite(Number(p.zero))) {
    const xz = sx(Number(p.zero));
    s += '<line class="xstar-line" x1="' + xz + '" y1="' + T + '" x2="' + xz +
      '" y2="' + (H - B) + '"/>';
    s += '<text class="xstar-label" x="' + xz + '" y="' + (T + 28) +
      '" text-anchor="middle">x* = ' + fmtTick(Number(p.zero)) + '</text>';
  }
  // 序列折线 + 点
  series.forEach((ser, si) => {
    const color = SERIES_COLORS[si % SERIES_COLORS.length];
    const xs = ser.xs || [], ys = ser.ys || [];
    if (!xs.length) return;
    s += '<polyline class="curve-line" style="stroke:' + color +
      '" points="' + xs.map((xv, i) => sx(xv) + ',' + sy(ys[i])).join(' ') +
      '"/>';
    xs.forEach((xv, i) => {
      s += '<circle class="curve-dot" cx="' + sx(xv) + '" cy="' + sy(ys[i]) +
        '" r="2.5" style="fill:' + color + '"/>';
    });
  });
  // 图例
  s += series.map((ser, i) =>
    '<text class="legend-line" x="' + (L + i * 130) + '" y="' + (T + 42) +
    '"><tspan fill="' + SERIES_COLORS[i % SERIES_COLORS.length] +
    '">●</tspan> ' + escapeHtml(ser.label || '') + '</text>').join('');
  s += '</svg>';
  if (sr) {
    s += '<p class="chart-note">竖线为敏感性范围（参数扰动 ±1% 的确定性传播区间，'
      '非置信区间）。</p>';
  }
  return s;
}

/* scatter_line：数据散点（残差不画，仅在注释中摘要） */
function drawScatterLinePlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const series = p.series || [];
  let allX = [], allY = [];
  series.forEach((ser) => {
    allX = allX.concat(ser.xs || []);
    allY = allY.concat(ser.ys || []);
  });
  const [x0, x1] = paddedRange.apply(null, rangeOf(allX));
  const [y0, y1] = paddedRange.apply(null, rangeOf(allY));
  const f = axisFrame(W, H, L, R, T, B, x0, x1, y0, y1,
    p.x_label || 'x', p.y_label || 'y');
  let s = f.s;
  const { sx, sy } = f;
  series.forEach((ser, si) => {
    const color = SERIES_COLORS[si % SERIES_COLORS.length];
    const xs = ser.xs || [], ys = ser.ys || [];
    xs.forEach((xv, i) => {
      s += '<circle class="curve-dot" cx="' + sx(xv) + '" cy="' + sy(ys[i]) +
        '" r="3.5" style="fill:' + color + '"/>';
    });
  });
  s += '</svg>';
  if (p.residuals && p.residuals.length) {
    const rs = p.residuals;
    s += '<p class="chart-note">残差（' + rs.length + ' 个）：' +
      rs.slice(0, 6).map(fmtNum).join(', ') +
      (rs.length > 6 ? ', …' : '') + '（见诊断指标）</p>';
  }
  return s;
}

/* residuals：多元回归残差散点（x=索引） */
function drawResidualsPlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const ys = p.ys || [];
  const idx = ys.map((_, i) => i);
  const [y0, y1] = paddedRange.apply(null, rangeOf(ys));
  const f = axisFrame(W, H, L, R, T, B, -0.5, ys.length - 0.5, y0, y1,
    p.x_label || '索引', p.y_label || '残差');
  let s = f.s;
  const { sx, sy } = f;
  if (y0 < 0 && y1 > 0) {
    s += '<line class="thr-line" x1="' + L + '" y1="' + sy(0) + '" x2="' +
      (W - R) + '" y2="' + sy(0) + '"/>';
  }
  ys.forEach((yv, i) => {
    s += '<circle class="curve-dot" cx="' + sx(idx[i]) + '" cy="' + sy(yv) +
      '" r="3" fill="' + SERIES_COLORS[2] + '"/>';
  });
  s += '</svg>';
  return s;
}

/* bar_ci：系数/组均值 ±95% CI 误差棒 */
function drawBarCIPlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const labels = p.labels || [];
  const vals = p.values || [];
  const lo = p.lower || [];
  const up = p.upper || [];
  const n = labels.length || vals.length;
  if (!n) return '<p class="hint">无柱状图数据。</p>';
  const all = vals.concat(lo, up).filter((v) => v !== null && v !== undefined);
  const [raw0, raw1] = rangeOf(all);
  const y0 = Math.min(0, raw0), y1 = raw1 * 1.08 || 1;
  const f = axisFrame(W, H, L, R, T, B, -0.5, n - 0.5, y0, y1,
    p.x_label || '', p.y_label || '');
  let s = f.s;
  const { sx, sy } = f;
  const slot = (W - L - R) / Math.max(n, 1);
  const bw = Math.min(34, slot * 0.55);
  for (let i = 0; i < n; i++) {
    const cx = sx(i);
    const v = vals[i];
    const vLo = lo[i], vUp = up[i];
    if (v !== null && v !== undefined) {
      const base = sy(Math.min(0, v));
      s += '<rect x="' + (cx - bw / 2) + '" y="' + sy(Math.max(0, v)) +
        '" width="' + bw + '" height="' + Math.abs(sy(0) - sy(v)) +
        '" fill="rgba(45,212,191,0.45)" stroke="#2dd4bf" stroke-width="1"/>';
    }
    if (vLo !== null && vLo !== undefined && vUp !== null && vUp !== undefined) {
      s += '<line class="ci-line" x1="' + cx + '" y1="' + sy(vUp) + '" x2="' +
        cx + '" y2="' + sy(vLo) + '"/>';
      s += '<line class="ci-cap" x1="' + (cx - 5) + '" y1="' + sy(vUp) +
        '" x2="' + (cx + 5) + '" y2="' + sy(vUp) + '"/>';
      s += '<line class="ci-cap" x1="' + (cx - 5) + '" y1="' + sy(vLo) +
        '" x2="' + (cx + 5) + '" y2="' + sy(vLo) + '"/>';
    }
    s += '<text class="axis-tick" x="' + cx + '" y="' + (H - B + 16) +
      '" text-anchor="middle" style="transform:rotate(-25deg)">' +
      escapeHtml(String(labels[i] != null ? labels[i] : i + 1)) + '</text>';
  }
  s += '</svg>';
  return s;
}

/* hist：Bootstrap 分布直方图（~40 bins） */
function drawHistPlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const sample = p.sample || [];
  if (!sample.length) return '<p class="hint">无样本数据。</p>';
  const BINS = 40;
  const [lo, hi] = rangeOf(sample);
  const w = (hi - lo) / BINS || 1;
  const counts = new Array(BINS).fill(0);
  sample.forEach((v) => {
    let i = Math.floor((Number(v) - lo) / w);
    if (i >= BINS) i = BINS - 1;
    if (i < 0) i = 0;
    counts[i]++;
  });
  const maxC = Math.max.apply(null, counts);
  const f = axisFrame(W, H, L, R, T, B, lo, hi, 0, maxC * 1.1,
    p.x_label || '统计量', p.y_label || '频数');
  let s = f.s;
  const { sx, sy } = f;
  const bw = (W - L - R) / BINS;
  counts.forEach((c, i) => {
    if (!c) return;
    const x0 = sx(lo + i * w), x1 = sx(lo + (i + 1) * w);
    s += '<rect x="' + x0 + '" y="' + sy(c) + '" width="' + Math.max(1, x1 - x0 - 1) +
      '" height="' + (sy(0) - sy(c)) +
      '" fill="rgba(45,212,191,0.55)" stroke="rgba(45,212,191,0.9)" stroke-width="0.5"/>';
  });
  s += '</svg>';
  s += '<p class="chart-note">样本量 ' + sample.length + '，' + BINS +
    ' 个分箱。</p>';
  return s;
}

// 直线 ax+by=c 在 [0,xmax]×[0,ymax] 内的可见线段端点（返回 0–2 个点）
function clipLineToBox(a, b, c, xmax, ymax) {
  const pts = [];
  const add = (x, y) => {
    if (Number.isFinite(x) && Number.isFinite(y) &&
        x >= -1e-9 && y >= -1e-9 && x <= xmax + 1e-9 && y <= ymax + 1e-9) {
      pts.push([Math.max(0, Math.min(xmax, x)), Math.max(0, Math.min(ymax, y))]);
    }
  };
  if (Math.abs(b) > 1e-12) { add(0, c / b); add(xmax, (c - a * xmax) / b); }
  if (Math.abs(a) > 1e-12) { add(c / a, 0); add((c - b * ymax) / a, ymax); }
  const seen = new Set();
  const uniq = [];
  pts.forEach((p) => {
    const k = p[0].toFixed(6) + ',' + p[1].toFixed(6);
    if (!seen.has(k)) { seen.add(k); uniq.push(p); }
  });
  return uniq.slice(0, 2);
}

/* lp2d：二维线性规划可行域 + 目标等高线 + 最优解 */
function drawLP2DPlot(p) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const lines = [];
  (p.constraints || []).forEach((c) => {
    if (c.type === 'bounds') {
      const lo = c.lo || [], hi = c.hi || [];
      for (let i = 0; i < 2; i++) {
        if (lo[i] != null) lines.push({ a: i === 0 ? 1 : 0, b: i === 0 ? 0 : 1, c: lo[i], dir: 1 });
        if (hi[i] != null) lines.push({ a: i === 0 ? 1 : 0, b: i === 0 ? 0 : 1, c: hi[i], dir: -1 });
      }
    } else {
      lines.push({
        a: (c.coeffs && c.coeffs[0]) || 0,
        b: (c.coeffs && c.coeffs[1]) || 0,
        c: c.rhs,
        dir: c.type === '>=' ? 1 : -1,
      });
    }
  });
  // 画布范围
  let xmax = 1, ymax = 1;
  lines.forEach((l) => {
    if (Math.abs(l.a) > 1e-12) xmax = Math.max(xmax, Math.abs(l.c / l.a));
    if (Math.abs(l.b) > 1e-12) ymax = Math.max(ymax, Math.abs(l.c / l.b));
  });
  if (p.x_star && p.x_star.length === 2) {
    xmax = Math.max(xmax, p.x_star[0]);
    ymax = Math.max(ymax, p.x_star[1]);
  }
  xmax *= 1.15; ymax *= 1.15;
  const sx = (x) => L + (x / xmax) * (W - L - R);
  const sy = (y) => T + (1 - y / ymax) * (H - T - B);
  // dir=-1：a x + b y <= c（可行侧）；dir=+1：a x + b y >= c
  // 可行 ⇔ dir * (a x + b y - c) >= 0
  const inFeasible = (x, y) =>
    lines.every((l) => l.dir * (l.a * x + l.b * y - l.c) >= -1e-9);
  // 可行域顶点：边界线两两求交
  const verts = [];
  for (let i = 0; i < lines.length; i++) {
    for (let j = i + 1; j < lines.length; j++) {
      const l1 = lines[i], l2 = lines[j];
      const det = l1.a * l2.b - l2.a * l1.b;
      if (Math.abs(det) < 1e-12) continue;
      const x = (l1.c * l2.b - l2.c * l1.b) / det;
      const y = (l1.a * l2.c - l2.a * l1.c) / det;
      if (x < -1e-6 || y < -1e-6) continue;
      if (inFeasible(x, y)) verts.push([x, y]);
    }
  }
  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="线性规划可行域">';
  // 网格 + 刻度
  for (let i = 0; i <= 5; i++) {
    const yv = ymax * i / 5, y = sy(yv);
    s += '<line class="grid-line" x1="' + L + '" y1="' + y + '" x2="' +
      (W - R) + '" y2="' + y + '"/>';
    s += '<text class="axis-tick" x="' + (L - 6) + '" y="' + (y + 3.5) +
      '" text-anchor="end">' + fmtTick(yv) + '</text>';
    const xv = xmax * i / 5, x = sx(xv);
    s += '<text class="axis-tick" x="' + x + '" y="' + (H - B + 16) +
      '" text-anchor="middle">' + fmtTick(xv) + '</text>';
  }
  s += '<text class="axis-label" x="' + (L + (W - L - R) / 2) + '" y="' +
    (H - 6) + '" text-anchor="middle">x₁</text>';
  s += '<text class="axis-label" transform="rotate(-90)" x="' +
    (-(T + (H - T - B) / 2)) + '" y="18" text-anchor="middle">x₂</text>';
  // 可行域多边形
  if (verts.length >= 3) {
    const cx = verts.reduce((a, v) => a + v[0], 0) / verts.length;
    const cy = verts.reduce((a, v) => a + v[1], 0) / verts.length;
    verts.sort((a, b) =>
      Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
    const pts = verts.map((v) => sx(v[0]) + ',' + sy(v[1])).join(' ');
    s += '<polygon points="' + pts + '" fill="rgba(45,212,191,0.14)" ' +
      'stroke="#2dd4bf" stroke-width="1.4"/>';
  }
  // 约束边界线（在画布内裁剪；含水平/垂直的 bounds 线）
  lines.forEach((l) => {
    const seg = clipLineToBox(l.a, l.b, l.c, xmax, ymax);
    if (seg.length < 2) return;
    s += '<line x1="' + sx(seg[0][0]) + '" y1="' + sy(seg[0][1]) +
      '" x2="' + sx(seg[1][0]) + '" y2="' + sy(seg[1][1]) +
      '" stroke="#7f9cf5" stroke-width="1.2" stroke-dasharray="5 4"/>';
  });
  // 目标等高线（穿过最优值附近的几条）
  const obj = p.objective || {};
  const ca = (obj.coeffs && obj.coeffs[0]) || 0;
  const cb = (obj.coeffs && obj.coeffs[1]) || 0;
  const zs = p.z_star;
  if (Math.abs(ca) > 1e-12 || Math.abs(cb) > 1e-12) {
    const steps = zs ? [-3, -1.5, 0, 1.5, 3].map((k) => zs + k * (zs / 6)) : [];
    steps.forEach((z) => {
      const seg = clipLineToBox(ca, cb, z, xmax, ymax);
      if (seg.length < 2) return;
      s += '<line x1="' + sx(seg[0][0]) + '" y1="' + sy(seg[0][1]) +
        '" x2="' + sx(seg[1][0]) + '" y2="' + sy(seg[1][1]) +
        '" stroke="#f6ad55" stroke-width="1.1" stroke-dasharray="3 3"/>';
    });
  }
  // 最优解
  if (p.x_star && p.x_star.length === 2) {
    const px = sx(p.x_star[0]), py = sy(p.x_star[1]);
    s += '<circle class="curve-dot" cx="' + px + '" cy="' + py +
      '" r="5.5" style="fill:#2dd4bf" stroke="#06261f" stroke-width="1.5"/>';
    s += '<text class="xstar-label" x="' + (px + 8) + '" y="' + (py - 8) +
      '">x* = (' + fmtNum(p.x_star[0]) + ', ' + fmtNum(p.x_star[1]) +
      ')，z* = ' + fmtNum(p.z_star) + '</text>';
  }
  // 图例
  s += '<text class="legend-line" x="' + L + '" y="' + (T + 30) +
    '"><tspan fill="#2dd4bf">●</tspan> 可行域</text>';
  s += '<text class="legend-line" x="' + (L + 130) + '" y="' + (T + 30) +
    '"><tspan fill="#7f9cf5">—</tspan> 约束</text>';
  s += '<text class="legend-line" x="' + (L + 260) + '" y="' + (T + 30) +
    '"><tspan fill="#f6ad55">—</tspan> 目标等高线</text>';
  s += '</svg>';
  return s;
}

/* ---------- geometry 模式渲染（旧流程，保留全部功能） ---------- */
function renderGeometryResult(p) {
  const geo = normalizeGeo(p);
  const norm = Object.assign({}, p, { result: geo });
  $('answer-title').textContent = '答案区间';
  $('table-title').textContent = '逐档明细';
  $('labels-card').hidden = true;
  $('diagnostics-block').hidden = true;
  renderAnswerGrid(norm);
  renderChart(geo);
  renderTable(geo);
  renderVerify(p);
}

function statValue(st) {
  return st.kind === 'binary' ? st.p_hat : st.mean;
}
function statValueLabel(st) {
  return st.kind === 'binary' ? 'p_hat' : 'mean';
}
function fmt(x, d) {
  return Number(x).toFixed(d === undefined ? 4 : d);
}
function fmtPct(x) {
  return (Number(x) * 100).toFixed(1) + '%';
}
function fmtCI(ci) {
  return '[' + fmt(ci[0], 3) + ', ' + fmt(ci[1], 3) + ']';
}

function renderAnswerGrid(p) {
  const { result, spec, n_mc, seed } = p;
  const t = result.target.type;
  const last = result.points[result.points.length - 1];
  const st = last.stats;
  const gv = result.grid;
  const gridDesc = gv
    ? (gv.var === 'phi' ? '体积分数 φ' : '实体数量 n') + ' 扫描'
    : '单次实验';
  const val = statValue(st);
  const thr = result.threshold;
  const xName = thr ? thr.x_name : '';
  const thrText = thr
    ? (xName + ' = ' + fmt(thr.x_star, 4) + '（' +
       (t === 'cluster' ? '孤立占比' : fmtPct(thr.target)) + ' 水平）')
    : '未跨越目标水平';
  const items = [
    { k: '目标类型', v: TARGET_NAMES[t] || t, hl: true },
    { k: '参数点', v: gridDesc + ' · ' + result.points.length + ' 档' },
    { k: 'MC 次数', v: n_mc + ' 次/档' },
    { k: t === 'coverage' ? '覆盖率' : '导通概率', v: fmtPct(val), hl: true },
    { k: '95% 置信区间', v: fmtCI(st.ci95), warn: true },
    { k: t === 'cluster' ? '最大簇占比' : '命中次数',
      v: t === 'cluster' ? fmtPct(val)
        : (st.n_hit != null ? (st.n_hit + ' / ' + st.n_mc) : '—（连续统计）') },
    { k: '阈值反解 x*', v: thrText, warn: !thr },
    { k: '随机种子', v: seed, mono: true },
  ];
  if (t === 'cluster') {
    items.push({ k: '孤立实体占比', v: fmtPct(last.iso.mean) });
  }
  items.push({ k: '复现命令',
    v: 'python run_problem.py problem.json -o output/', mono: true });
  $('answer-grid').innerHTML = items.map((it) =>
    '<div class="answer-item' + (it.hl ? ' hl' : '') +
      (it.warn ? ' warn' : '') + '">' +
      '<span class="k">' + it.k + '</span>' +
      '<span class="v">' + escapeHtml(it.v) + '</span>' +
      '</div>').join('');
}

function renderChart(result) {
  const box = $('chart-box');
  const t = result.target.type;
  const gv = result.grid;
  if (!gv) {
    box.innerHTML = drawIntervalBar(result);
    return;
  }
  $('chart-title').textContent = (gv.var === 'phi' ? '体积分数' : '实体数量') +
    ' vs ' + (t === 'coverage' ? '覆盖率' :
      (t === 'cluster' ? '最大簇 / 孤立占比' : '导通概率'));
  box.innerHTML = drawCurve(result);
}

/* ---------- SVG 曲线（网格结果） ---------- */
function drawCurve(result) {
  const W = 660, H = 320, L = 52, R = 14, T = 16, B = 40;
  const pts = result.points;
  const xs = pts.map((p) => p.x);
  const x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
  const xr = x1 - x0 || 1;
  const sx = (x) => L + ((x - x0) / xr) * (W - L - R);
  const sy = (y) => T + (1 - y) * (H - T - B);
  const series = [{ key: 'main', label: '均值', color: '#2dd4bf' }];
  if (result.target.type === 'cluster') {
    series.push({ key: 'iso', label: '孤立占比', color: '#ff8a65' });
  }
  let s = '<svg viewBox="0 0 ' + W + ' ' + H +
    '" role="img" aria-label="结果曲线">';
  // 网格线 + y 刻度
  for (let i = 0; i <= 4; i++) {
    const yv = i / 4, y = sy(yv);
    s += '<line class="grid-line" x1="' + L + '" y1="' + y + '" x2="' +
      (W - R) + '" y2="' + y + '"/>';
    s += '<text class="axis-tick" x="' + (L - 6) + '" y="' + (y + 3.5) +
      '" text-anchor="end">' + fmtPct(yv) + '</text>';
  }
  // x 刻度（≤8 个）
  const xlabels = xs.length <= 8 ? xs : xs.filter((_, i) => i % 2 === 0);
  xlabels.forEach((xv) => {
    s += '<text class="axis-tick" x="' + sx(xv) + '" y="' + (H - B + 16) +
      '" text-anchor="middle">' + fmt(xv, 3) + '</text>';
  });
  s += '<text class="axis-label" x="' + L + '" y="' + (H - 8) + '">' +
    (result.grid.var === 'phi' ? '体积分数 φ' : '实体数量 n') + '</text>';
  s += '<text class="axis-label" transform="rotate(-90)" x="' + (-H / 2) +
    '" y="16" text-anchor="middle">比例 (0–1)</text>';

  // 每条序列：误差线 + 折线 + 点
  series.forEach((ser) => {
    const vals = pts.map((p) => statValue(p[ser.key === 'main' ? 'stats' : 'iso']));
    // CI 误差线（main 用 stats.ci95；iso 用 iso.ci95）
    const cis = pts.map((p) =>
      (ser.key === 'main' ? p.stats : p.iso).ci95);
    pts.forEach((p, i) => {
      const x = sx(p.x), y = sy(vals[i]);
      const lo = sy(cis[i][0]), hi = sy(cis[i][1]);
      s += '<line class="ci-line" x1="' + x + '" y1="' + lo + '" x2="' + x +
        '" y2="' + hi + '"/>';
      s += '<line class="ci-cap" x1="' + (x - 4) + '" y1="' + lo + '" x2="' +
        (x + 4) + '" y2="' + lo + '"/>';
      s += '<line class="ci-cap" x1="' + (x - 4) + '" y1="' + hi + '" x2="' +
        (x + 4) + '" y2="' + hi + '"/>';
    });
    // 折线
    s += '<polyline class="curve-line" style="stroke:' + ser.color +
      '" points="' + pts.map((p, i) => sx(p.x) + ',' + sy(vals[i])).join(' ') +
      '"/>';
    pts.forEach((p, i) => {
      s += '<circle class="curve-dot" cx="' + sx(p.x) + '" cy="' + sy(vals[i]) +
        '" r="3.5" style="fill:' + ser.color + '"/>';
    });
  });
  // threshold 水平线 + x* 竖线（cluster 时针对孤立占比曲线）
  const thr = result.threshold;
  if (thr) {
    const ty = sy(thr.target);
    s += '<line class="thr-line" x1="' + L + '" y1="' + ty + '" x2="' +
      (W - R) + '" y2="' + ty + '"/>';
    s += '<text class="thr-label" x="' + (W - R - 4) + '" y="' + (ty - 6) +
      '" text-anchor="end">水平 ' + fmtPct(thr.target) +
      (result.target.type === 'cluster' ? '（孤立）' : '') + '</text>';
    const xx = sx(thr.x_star);
    s += '<line class="xstar-line" x1="' + xx + '" y1="' + T + '" x2="' + xx +
      '" y2="' + (H - B) + '"/>';
    s += '<text class="xstar-label" x="' + xx + '" y="' + (T + 12) +
      '" text-anchor="middle">x* = ' + fmt(thr.x_star, 4) + '</text>';
  }
  // 图例
  const legend = series.map((ser, i) =>
    '<text class="legend-line" x="' + (L + i * 130) + '" y="' + (T + 28) +
      '"><tspan fill="' + ser.color + '">●</tspan> ' + ser.label + '</text>');
  s += legend.join('');
  s += '</svg>';
  s += '<p class="chart-note">误差线为 95% 置信区间（Wilson / 正态近似）；' +
    '每档同种子可复现。</p>';
  return s;
}

/* ---------- 单点区间条 ---------- */
function drawIntervalBar(result) {
  const p = result.points[0];
  const st = p.stats;
  const val = statValue(st);
  const W = 660, H = 130, L = 20, R = 20;
  const x = (v) => L + v * (W - L - R);
  const kind = st.kind === 'binary' ? '导通/命中概率' : '均值';
  let s = '<svg viewBox="0 0 ' + W + ' ' + H +
    '" role="img" aria-label="答案区间条">';
  s += '<rect x="' + L + '" y="44" width="' + (W - L - R) +
    '" height="26" rx="4" fill="#2a303c"/>';
  s += '<line class="ci-line" x1="' + x(st.ci95[0]) + '" y1="36" x2="' +
    x(st.ci95[0]) + '" y2="78"/>';
  s += '<line class="ci-line" x1="' + x(st.ci95[1]) + '" y1="36" x2="' +
    x(st.ci95[1]) + '" y2="78"/>';
  s += '<line class="ci-line" x1="' + x(st.ci95[0]) + '" y1="44" x2="' +
    x(st.ci95[1]) + '" y2="44"/>';
  s += '<line class="ci-line" x1="' + x(st.ci95[0]) + '" y1="70" x2="' +
    x(st.ci95[1]) + '" y2="70"/>';
  s += '<circle class="curve-dot" cx="' + x(val) + '" cy="57" r="7"/>';
  s += '<text class="xstar-label" x="' + x(val) + '" y="26" text-anchor="middle">' +
    kind + ' = ' + fmtPct(val) + '</text>';
  s += '<text class="thr-label" x="' + x(st.ci95[0]) + '" y="96" text-anchor="middle">' +
    'CI 下界 ' + fmtPct(st.ci95[0]) + '</text>';
  s += '<text class="thr-label" x="' + x(st.ci95[1]) + '" y="96" text-anchor="middle">' +
    'CI 上界 ' + fmtPct(st.ci95[1]) + '</text>';
  s += '</svg>';
  return s;
}

/* ---------- 逐档明细表 ---------- */
function renderTable(result) {
  const t = result.target.type;
  const gv = result.grid;
  const rows = result.points.map((p) => {
    const st = p.stats;
    const base = {
      x: gv ? fmt(p.x, 4) : '—',
      n: p.n_entities,
      val: fmt(statValue(st), 4),
      ci: fmtCI(st.ci95),
    };
    if (t === 'cluster') {
      base.max = fmt(st.mean, 4);
      base.iso = fmt(p.iso.mean, 4) + ' [' + fmt(p.iso.ci95[0], 3) + ', ' +
        fmt(p.iso.ci95[1], 3) + ']';
    } else if (st.kind === 'binary') {
      base.hit = st.n_hit + ' / ' + st.n_mc;
    }
    return base;
  });
  const xName = gv ? (gv.var === 'phi' ? 'φ' : '数量') : '—';
  let html = '<table><thead><tr><th>' + xName + '</th><th>实体数</th>';
  if (t === 'cluster') {
    html += '<th>最大簇占比</th><th>孤立占比 (95%CI)</th>';
  } else {
    html += '<th>' + statValueLabel(result.points[0].stats) +
      '</th><th>95% CI</th>';
    if (result.points[0].stats.kind === 'binary') html += '<th>命中</th>';
  }
  html += '</tr></thead><tbody>';
  rows.forEach((r) => {
    html += '<tr><td>' + r.x + '</td><td>' + r.n + '</td>';
    if (t === 'cluster') {
      html += '<td>' + r.max + '</td><td>' + r.iso + '</td>';
    } else {
      html += '<td>' + r.val + '</td><td>' + r.ci + '</td>';
      if (r.hit) html += '<td class="hit">' + r.hit + '</td>';
    }
    html += '</tr>';
  });
  html += '</tbody></table>';
  $('points-table').innerHTML = html;
}

/* ---------- 可核验区 ---------- */
function renderVerify(p) {
  const { result, spec, assumptions, warnings, engine, n_mc, seed,
          elapsed_sec, job_dir, files } = p;
  const specForJson = spec || state.submittedSpec || null;
  $('verify-meta').innerHTML = [
    ['引擎', engine],
    ['引擎路径', (state.health || {}).engine_file || '—'],
    ['MC 次数', n_mc],
    ['随机种子', seed],
    ['运行时间', elapsed_sec + ' 秒'],
    ['任务产物目录', job_dir],
  ].map(([k, v]) => '<div class="vm">' + k + '：<b>' +
    escapeHtml(v == null ? '—' : String(v)) + '</b></div>').join('');
  $('final-json').textContent = specForJson
    ? JSON.stringify(specForJson, null, 2)
    : '（本次运行未保留 spec 副本）';
  $('final-assumptions').innerHTML =
    (assumptions || []).map((a) => '<li>' + escapeHtml(a) + '</li>').join('') +
    (warnings && warnings.length ?
      warnings.map((w) => '<li style="color:#ff8a65">⚠ ' +
        escapeHtml(w) + '</li>').join('') : '');
  // 下载报告按钮：报告文件列表（txt + png）
  const filesList = files || [];
  const txt = filesList.find((x) => x.endsWith('_report.txt')) || 'report.txt';
  $('btn-download-report').onclick = () => {
    if (filesList.some((x) => x === txt)) {
      window.location = '/api/job/' + state.jobId + '/file?name=' +
        encodeURIComponent(txt);
    }
  };
  const png = filesList.find((x) => /\.png$/i.test(x));
  const pngBtn = $('btn-download-png');
  if (png) {
    pngBtn.hidden = false;
    pngBtn.onclick = () => {
      window.location = '/api/job/' + state.jobId + '/file?name=' +
        encodeURIComponent(png);
    };
  } else {
    pngBtn.hidden = true;
  }
}

function downloadJobFile(filename, okMsg) {
  if (!state.jobId || !state.lastResult) return;
  const files = state.lastResult.files || [];
  if (!files.includes(filename)) {
    showStatus($('run-status'), '任务产物中不存在 ' + filename, 'error');
    return;
  }
  window.location = '/api/job/' + state.jobId + '/file?name=' +
    encodeURIComponent(filename);
  showStatus($('run-status'), okMsg, 'ok');
}

function downloadProblemJson() {
  if (!state.lastResult) return;
  const spec = state.lastResult.spec || state.submittedSpec;
  if (!spec) {
    showStatus($('run-status'), '无 spec 副本可下载', 'error');
    return;
  }
  const blob = new Blob([JSON.stringify(spec, null, 2)],
    { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'problem.json';
  a.click();
  URL.revokeObjectURL(a.href);
  showStatus($('run-status'),
    '已下载 problem.json。复现：python run_problem.py problem.json -o output/',
    'ok');
}

async function copyText(text, okMsg) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  showStatus($('run-status'), okMsg, 'ok');
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

document.addEventListener('DOMContentLoaded', init);
