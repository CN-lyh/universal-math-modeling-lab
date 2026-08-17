# -*- coding: utf-8 -*-
"""建模实验台 —— 本地 Web 服务（标准库实现，零第三方依赖）。

后端复用 math-model-runner 内核（generic_kernel.parse_spec / run_solver），
不重写任何核心算法。提供：
  GET  /api/health                   引擎与配置状态
  GET  /api/examples                 内置示例列表（含完整 spec）
  GET  /api/model-types              模型能力矩阵（动态生成，含示例模板）
  POST /api/model                    中文自然语言 → 模型路由 + ModelSpec 草稿
  POST /api/run                      提交运行任务（统一 ModelSpec 或旧 geometry spec）
  GET  /api/job/<job_id>             任务状态轮询（queued|running|done|error）
  GET  /api/job/<job_id>/file?name=  下载任务产物（result.json / report / csv）
  GET  /                             前端页面（web/ 目录静态资源）

LLM 适配预留（默认 local，无任何外部 API 调用）：
  MODEL_PROVIDER / MODEL_API_KEY / MODEL_ENDPOINT 环境变量
  （LLM 输出必须经过 ModelSpec 校验，不能绕过用户确认）
"""
import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import generic_kernel as gk
import report as report_mod
import modeling
from modeling.schema import ModelSpec, ModelSpecError, ResultSpec
from modeling.registry import REGISTRY, MissingDependencyError
from modeling import router as model_router
from modeling.skeletons import skeleton

modeling.import_adapters()   # 注册全部模型适配器

MIN_N_MC = 500                 # 每档 MC 次数下限（强制，不满足直接 400）
DEFAULT_SEED = 20260816
MAX_JSON_BYTES = 2 * 1024 * 1024   # 请求体上限 2MB
JOBS_MAX_KEEP = 200                # 内存中保留的已完成任务数上限
JOBS_MAX_AGE_DAYS = 7              # jobs/ 目录产物自动清理天数

MODEL_PROVIDER = os.environ.get('MODEL_PROVIDER', 'local')
MODEL_API_KEY = os.environ.get('MODEL_API_KEY', '')
MODEL_ENDPOINT = os.environ.get('MODEL_ENDPOINT', '')

# ---- 访问口令（可选；公网部署必须设置，否则任何人均可调用求解服务）----
PASSWORD = os.environ.get('MMR_PASSWORD', '')
COOKIE_NAME = 'mmr_session'
COOKIE_MAX_AGE = 7 * 86400          # 登录态有效期 7 天
if PASSWORD:
    _COOKIE_SECRET = hashlib.sha256(
        ('mmr-cookie:' + PASSWORD).encode('utf-8')).hexdigest().encode('ascii')
else:
    _COOKIE_SECRET = b''


def _make_token():
    """HMAC 签名登录令牌（无状态，零第三方依赖）。"""
    payload = 'mmr:%d' % (int(time.time()) + COOKIE_MAX_AGE)
    sig = hmac.new(_COOKIE_SECRET, payload.encode('utf-8'),
                   hashlib.sha256).hexdigest()
    return '%s:%s' % (payload, sig)


def _check_token(token):
    """校验登录令牌：签名一致且未过期。"""
    if not token:
        return False
    try:
        payload, sig = token.rsplit(':', 1)
        exp = int(payload.split(':')[-1])
    except (ValueError, AttributeError):
        return False
    if exp < time.time():
        return False
    expect = hmac.new(_COOKIE_SECRET, payload.encode('utf-8'),
                      hashlib.sha256).hexdigest()
    return hmac.compare_digest(expect, sig)

JOBS = {}                      # job_id -> job dict
JOBS_LOCK = threading.Lock()
JOBS_DIR = os.path.join(ROOT, 'jobs')
WEB_DIR = os.path.join(ROOT, 'web')
EXAMPLES_DIR = os.path.join(ROOT, 'examples')

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


def _cleanup_old_jobs():
    """启动时清理：删除超过 JOBS_MAX_AGE_DAYS 天的 jobs/ 目录产物，
    并淘汰内存中超过 JOBS_MAX_KEEP 个的已完成任务（保留最新）。"""
    import time as _time
    try:
        cutoff = _time.time() - JOBS_MAX_AGE_DAYS * 86400
        if os.path.isdir(JOBS_DIR):
            for d in os.listdir(JOBS_DIR):
                p = os.path.join(JOBS_DIR, d)
                try:
                    if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
                        import shutil
                        shutil.rmtree(p, ignore_errors=True)
                except OSError:
                    continue
    except Exception:
        pass
    with JOBS_LOCK:
        done_ids = [jid for jid, j in JOBS.items()
                    if j.get('status') in ('done', 'error')]
        if len(done_ids) > JOBS_MAX_KEEP:
            for jid in sorted(done_ids,
                              key=lambda x: JOBS[x].get('done_at', 0))[:len(done_ids) - JOBS_MAX_KEEP]:
                JOBS.pop(jid, None)


def _sanitize_error(msg):
    """清洗对外错误消息：去掉本机绝对路径等敏感细节（保留类型与要点）。"""
    if not msg:
        return msg
    import re
    # Windows/Linux/macOS 绝对路径 → 相对名（防路径泄露）
    msg = re.sub(r'[A-Za-z]:\\\\[^\\\\\r\n;，。]+',
                 lambda m: os.path.basename(m.group(0).replace('\\\\', '\\')), msg)
    msg = re.sub(r'(/Users|/home)/[^/\\\\\r\n;，。]+/',
                 lambda m: m.group(0).split('/')[2] + '/', msg)
    return msg[:500]


# ---------------------------------------------------------------------------
# 自动建模：本地规则解析（不依赖外部 API）
# ---------------------------------------------------------------------------

def _num(pattern, text):
    """返回第一个匹配的数字（float），无匹配返回 None。"""
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _first_keyword(text, keywords):
    """按出现顺序返回 text 中最先命中的关键词，无则 None。"""
    best = None
    for kw in keywords:
        i = text.find(kw)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, kw)
    return best[1] if best else None


def build_from_question(question):
    """中文问题 → (spec, assumptions, warnings, supported, reason)。

    assumptions: 模型假设/默认值清单（每一条都要在 UI「模型假设」区展示，
                 不默默编造任何关键参数）。
    warnings:    解析不确定项（用了默认值的参数也进 assumptions，这里只放
                 有歧义或可能错的判断）。
    supported:   False 表示当前引擎不支持该问题类型，调用方应显示
                 「当前引擎暂不支持」并给出可编辑 JSON 骨架。
    """
    q = (question or '').strip()
    assumptions = []
    warnings = []
    spec = {
        'name': _safe_name(q),
        'dim': 3,
        'box': 500.0,
        'periodic': [1, 2],
        'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.25}],
        'grid': {'var': 'phi', 'values': [0.15, 0.2, 0.25, 0.3, 0.35], 'entity': 0},
        'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
        'connect': {'delta': 1.8},
        'mc': {'n': MIN_N_MC, 'seed': DEFAULT_SEED},
    }

    # ---- 0. 明确不支持的题型（确定性数学 / 优化 / 统计推断）----
    # 保护「体积分数」等词：子串「积分」不能触发「积分→不支持」误判
    _protected = q.replace('体积分数', '体积占位').replace('体积占比', '体积占位') \
                  .replace('面积分数', '面积占位')
    if _first_keyword(_protected, ('方程', '求导', '微分', '积分', '极值',
                                   '最优化', '线性规划', '回归', '假设检验',
                                   '置信区间估计', '预测', '拟合')):
        reason = ('当前引擎暂不支持该问题类型：只能处理「随机模拟类」问题'
                  '（几何概率 / 渗透 / 覆盖 / 连通簇统计）。'
                  '请把问题改写成随机模拟的形态（如：在给定空间中随机放置'
                  '实体，统计导通概率 / 覆盖率 / 最大簇占比），或直接在下方'
                  '编辑 JSON 手动定义。')
        return spec, assumptions, warnings, False, reason

    # ---- 1. 目标类型 ----
    target_type = None
    if _first_keyword(q, ('最大簇', '孤立', '连通簇', '聚集')):
        target_type = 'cluster'
    elif _first_keyword(q, ('覆盖', '覆盖率', '检测')):
        target_type = 'coverage'
    elif _first_keyword(q, ('贯通', '导电', '通路', '连通', '连接', '导通',
                            '渗流')):
        target_type = 'cond'
    if target_type is None:
        reason = ('未识别到支持的目标类型。当前引擎支持：'
                  '「导通/连通」（cond）、「覆盖率」（coverage）、'
                  '「连通簇统计」（cluster）。请在描述中包含上述关键词，'
                  '或直接在下方编辑 JSON 手动定义。')
        return spec, assumptions, warnings, False, reason
    assumptions.append('目标类型：%s（识别自题干关键词）' % target_type)

    # ---- 2. 维度 ----
    if _first_keyword(q, ('二维', '平面', '正方形', '纸上', '截面')):
        spec['dim'] = 2
        assumptions.append('维度 dim=2（识别自「二维/平面」）')
    elif _first_keyword(q, ('三维', '空间', '立方体', '容器', '盒子')):
        spec['dim'] = 3
        assumptions.append('维度 dim=3（识别自「三维/空间」）')
    else:
        warnings.append('未识别到维度词，默认 dim=3。若问题是二维/平面的，'
                        '请包含「二维」或「平面」。')

    # ---- 3. 周期边界 ----
    if _first_keyword(q, ('非周期', '不周期', '无周期', '封闭盒', '容器壁')):
        spec['periodic'] = []
        assumptions.append('periodic=[]（识别自「非周期/封闭」）')
    else:
        spec['periodic'] = [1] if spec['dim'] == 2 else [1, 2]
        assumptions.append('周期边界：%s（默认侧向无限延伸假设，即随机放置时'
                           '跨边界连续）' % spec['periodic'])

    # ---- 4. 盒子尺寸 ----
    m = re.search(r'(\d+(?:\.\d+)?)\s*[×xX*]\s*(\d+(?:\.\d+)?)\s*[×xX*]\s*'
                  r'(\d+(?:\.\d+)?)', q)
    if m:
        spec['box'] = float(m.group(1))
        assumptions.append('盒长 box=%g（识别自 %g×%g×%g，取第一个尺寸；'
                           '非立方盒子按立方近似）'
                           % (spec['box'], float(m.group(1)),
                              float(m.group(2)), float(m.group(3))))
    else:
        box = _num(r'(?:边长|盒长|盒子边长)\s*[=为是]?\s*(\d+(?:\.\d+)?)', q)
        if box is None:
            box = _num(r'(\d+(?:\.\d+)?)\s*(?:的)?(?:空间|盒子|立方体|区域)',
                       q)
        if box is None:
            box = _num(r'(\d+(?:\.\d+)?)\s*(?:mm|cm|m|微米)?\s*(?:的正方体|'
                       r'的立方体|见方)', q)
        if box is not None:
            spec['box'] = box
            assumptions.append('盒长 box=%g（识别自题干）' % box)
        else:
            warnings.append('未识别到空间尺寸，默认盒长 box=500。'
                            '若题面给定了尺寸，请写明如「边长 500 的空间」。')

    # ---- 5. 实体类型与尺寸 ----
    has_sph = _first_keyword(q, ('球', '颗粒', '圆盘', '传感器', '珠子')) is not None
    has_seg = _first_keyword(q, ('圆柱', '纤维', '线段', '棒', '针', '细丝')) is not None
    if has_seg and not has_sph:
        spec['entities'] = [{'type': 'seg', 'r': 15.0, 'frac': 0.1}]
        assumptions.append('实体类型：圆柱/纤维（seg）')
    elif has_sph and not has_seg:
        spec['entities'] = [{'type': 'sph', 'r': 30.0, 'frac': 0.25}]
        assumptions.append('实体类型：球形/圆盘颗粒（sph）')
    elif has_sph and has_seg:
        spec['entities'] = [
            {'type': 'sph', 'r': 30.0, 'frac': 0.15},
            {'type': 'seg', 'r': 15.0, 'count': 20},
        ]
        assumptions.append('实体类型：混合填充（sph + seg，体积分数扫到 sph，'
                           'seg 用固定数量）')
    else:
        warnings.append('未识别到实体类型关键词（球/颗粒/圆盘/圆柱/纤维等），'
                        '默认球形颗粒 sph、半径 r=30。')

    # 半径
    r = _num(r'半径\s*[=为是]?\s*(\d+(?:\.\d+)?)', q)
    if r is not None:
        for e in spec['entities']:
            e['r'] = r
        assumptions.append('实体半径 r=%g（识别自题干）' % r)
    else:
        rs = ['r=%g（未识别到半径，默认）' % e['r'] for e in spec['entities']]
        assumptions.append('实体半径：' + '、'.join(rs))

    # seg 长度
    if any(e['type'] == 'seg' for e in spec['entities']):
        ln = _num(r'长度\s*[=为是]?\s*(\d+(?:\.\d+)?)', q)
        if ln is None:
            ln = _num(r'(?:圆柱|纤维|线段|棒|针|细丝)[^。，；]{0,10}?'
                      r'长\s*(\d+(?:\.\d+)?)', q)
        if ln is not None:
            for e in spec['entities']:
                if e['type'] == 'seg':
                    e['len'] = ln
            assumptions.append('纤维/圆柱长度 len=%g（识别自题干）' % ln)
        else:
            for e in spec['entities']:
                if e['type'] == 'seg' and 'len' not in e:
                    e['len'] = 300.0
            assumptions.append('纤维/圆柱长度 len=300（未识别到，默认；'
                               '长度超过盒长时整段参与接触判定）')

    # ---- 6. 数量 / 体积分数 ----
    frac = _num(r'(?:体积分数|体积占比|体积比|填充率|占空比)\s*[=为是]?\s*'
                r'(\d+(?:\.\d+)?)\s*%?', q)
    if frac is not None:
        frac = frac / 100.0 if frac > 1.0 else frac
        spec['entities'][0]['frac'] = frac
        assumptions.append('体积分数 φ=%.3f（识别自题干）' % frac)
    else:
        frac = None

    m = re.search(r'(\d+)\s*(?:个|颗|根|条|只|枚|粒)'
                  r'(?!\s*(?:检测点|采样点))', q)
    if m:
        count = int(m.group(1))
        assumptions.append('实体数量：%d（识别自题干）' % count)
    else:
        count = None

    single = _first_keyword(q, ('单次', '一次实验', '单个配置', '单独', '一次模拟')) is not None

    # 混合实体：grid 模式只允许一个实体用 frac，其余必须 count
    multi = len(spec['entities']) > 1
    if multi:
        spec['grid'] = {'var': 'phi', 'values': _phi_values(frac, 0.15), 'entity': 0}
        if count is not None:
            spec['entities'][1]['count'] = count
        assumptions.append('混合填充：sph 体积分数扫描，seg 数量固定=%d'
                           % spec['entities'][1].get('count', 20))
        if single:
            # 单次实验 + 混合：转成固定数量（换算到第一个实体）
            e0 = spec['entities'][0]
            v0 = _entity_volume(e0, spec['dim'], spec['box'])
            n0 = max(1, int(round(e0.get('frac', 0.15) * spec['box'] ** spec['dim'] / v0)))
            spec['grid'] = None
            spec['entities'][0]['count'] = n0
            assumptions.append('单次实验：sph 数量按体积分数换算为 %d 个'
                               '（公式 n = φ·box^dim / 单实体体积）' % n0)
    elif single:
        spec['grid'] = None
        e0 = spec['entities'][0]
        e0.pop('frac', None)   # 单次实验必须用 count（引擎规则）
        if count is not None:
            e0['count'] = count
        elif frac is not None:
            v0 = _entity_volume(e0, spec['dim'], spec['box'])
            n0 = max(1, int(round(frac * spec['box'] ** spec['dim'] / v0)))
            e0['count'] = n0
            assumptions.append('单次实验：体积分数 φ=%.3f 按单实体体积换算为 '
                               '数量 %d 个（n = φ·box^dim / 单实体体积）'
                               % (frac, n0))
        else:
            e0['count'] = 60
            assumptions.append('单次实验：未给出数量，默认 60 个实体')
        assumptions.append('单次实验（无网格扫描，实体数量固定）')
    elif count is not None:
        spec['grid'] = {'var': 'count', 'values': _count_values(count),
                        'entity': 0}
        spec['entities'][0]['count'] = count
        spec['entities'][0].pop('frac', None)
        assumptions.append('网格：实体数量扫描 %s（以题面数量为中心 5 档）'
                           % spec['grid']['values'])
    elif _first_keyword(q, ('随数量', '数量变化', '个数变化', '数量增加',
                            '数量扫描')):
        spec['grid'] = {'var': 'count', 'values': [10, 20, 30, 40, 50],
                        'entity': 0}
        spec['entities'][0]['count'] = 30
        spec['entities'][0].pop('frac', None)
        assumptions.append('网格：实体数量扫描 [10, 20, 30, 40, 50]（题干提到'
                           '「随数量变化」但未给数量基准，默认 5 档；可在 JSON '
                           '中调整）')
    else:
        spec['grid'] = {'var': 'phi', 'values': _phi_values(frac, 0.15),
                        'entity': 0}
        if frac is not None:
            spec['entities'][0].pop('frac', None)  # 由网格档位驱动
            # 网格档已含题面值
        assumptions.append('网格：体积分数扫描 %s（默认范围；题面未给数量/'
                           '分数时按默认扫描）' % spec['grid']['values'])

    # ---- 7. 目标参数 ----
    if target_type == 'cond':
        if _first_keyword(q, ('上下', '竖直', '垂直方向')):
            spec['target'] = {'type': 'cond',
                              'faces': {'A': ['y-'], 'B': ['y+']}}
            assumptions.append('导通方向：y- → y+（识别自「上下」）')
        else:
            spec['target'] = {'type': 'cond',
                              'faces': {'A': ['x-'], 'B': ['x+']}}
            assumptions.append('导通方向：x- → x+（默认左右；若题面是「上下'
                               '导通」请包含「上下」）')
    elif target_type == 'coverage':
        m = re.search(r'(?:检测点|采样点)[^。，；]{0,6}?(\d+)\s*个'
                      r'|(\d+)\s*个\s*(?:检测点|采样点)', q)
        k = float(m.group(1)) if m and m.group(1) else (
            float(m.group(2)) if m and m.group(2) else None)
        if k is None:
            k = _num(r'K\s*[=为是]?\s*(\d+)', q)
        spec['target'] = {'type': 'coverage', 'K': int(k) if k else 500}
        assumptions.append('覆盖率检测点 K=%d（未识别到时默认 500）'
                           % spec['target']['K'])
    else:  # cluster
        spec['target'] = {'type': 'cluster'}
        assumptions.append('连通簇统计：最大簇占比 + 孤立实体占比')

    # ---- 8. 接触距离 ----
    delta = _num(r'(?:接触距离|间距阈值|接触阈值|delta)\s*[=为是]?\s*'
                 r'(\d+(?:\.\d+)?)', q)
    if delta is not None:
        spec['connect']['delta'] = delta
        assumptions.append('接触判定距离 delta=%g（识别自题干）' % delta)
    else:
        assumptions.append('接触判定距离 delta=1.8（默认：表面距 ≤ 1.8 视为'
                           '接触）')

    # ---- 9. MC ----
    assumptions.append('蒙特卡洛次数 n=%d（下限 500，可在运行区调整）'
                       % spec['mc']['n'])
    assumptions.append('随机种子 seed=%d（同种子可复现）' % DEFAULT_SEED)

    return spec, assumptions, warnings, True, ''


def _legacy_to_mspec(spec):
    """旧 geometry spec → 统一 ModelSpec（geometry.monte_carlo 兼容层）。

    旧字段（name/dim/box/periodic/entities/grid/connect/mc/target）映射为
    统一输入：parameters 收几何参数 + simulation 收 mc + target 保持顶层。
    """
    return {
        'schema_version': '1.0',
        'model_type': 'geometry.monte_carlo',
        'question': spec.get('name', ''),
        'variables': [],
        'parameters': {
            k: spec[k] for k in ('name', 'dim', 'box', 'periodic', 'entities',
                                 'grid', 'connect') if k in spec
        },
        'data': {},
        'objective': {},
        'constraints': [],
        'simulation': {
            'enabled': True,
            'n': (spec.get('mc') or {}).get('n', MIN_N_MC),
            'seed': (spec.get('mc') or {}).get('seed', DEFAULT_SEED),
        },
        'target': spec.get('target'),
    }


def _safe_name(q):
    """题干前 18 字做问题名（去除空白）。"""
    s = re.sub(r'\s+', ' ', q)[:18].strip('，。；： ')
    return s if s else '未命名问题'


def _phi_values(center, default_center):
    """以 center 为中心生成 5 档体积分数（clamp 到 (0.02, 0.98)）。"""
    c = center if center is not None else default_center
    step = 0.05 if center is None else max(0.01, round(c / 6.0, 3))
    vals = [round(c + (i - 2) * step, 3) for i in range(5)]
    vals = [max(0.02, min(0.98, v)) for v in vals]
    if len(set(vals)) < 2:
        vals = [0.02, 0.05, 0.10, 0.20, 0.30]
    return vals


def _count_values(center):
    """以 center 为中心生成 5 档数量（min 1）。"""
    step = max(1, int(round(center * 0.2)))
    vals = [max(1, center + (i - 2) * step) for i in range(5)]
    if len(set(vals)) < 2:
        vals = [1, 2, 4, 6, 8]
    return vals


def _entity_volume(e, dim, box):
    """单实体体积/面积（与引擎 _count_from_frac 公式一致）。"""
    if e['type'] == 'seg':
        ln = e.get('len', 5000.0)
        if dim == 3:
            return 3.141592653589793 * e['r'] ** 2 * ln
        return 2 * e['r'] * ln
    if dim == 3:
        return 4.0 / 3.0 * 3.141592653589793 * e['r'] ** 3
    return 3.141592653589793 * e['r'] ** 2


# ---------------------------------------------------------------------------
# 任务管理（后台线程 + 轮询）
# ---------------------------------------------------------------------------

def _run_job(job_id, spec, cfg, adapter=None, model_spec=None):
    """后台线程：按模型类型分发求解，产物写入 job 目录。

    - adapter 为 None：旧 geometry 路径（引擎 run_solver）
    - adapter 非 None：统一 ModelSpec 路径（adapter.solve）
    """
    job = JOBS[job_id]
    job['status'] = 'running'
    job['progress'] = 5
    t0 = time.time()
    try:
        out_dir = os.path.join(JOBS_DIR, job_id)
        os.makedirs(out_dir, exist_ok=True)
        if adapter is None:
            payload = _run_job_legacy(job, spec, out_dir, t0)
        else:
            payload = _run_job_modeling(job, adapter, model_spec, out_dir, t0)
        with open(os.path.join(out_dir, 'result.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        job['result'] = payload
        job['progress'] = 100
        job['status'] = 'done'
    except Exception as e:
        job['status'] = 'error'
        job['error'] = '%s: %s' % (type(e).__name__, e)
        job['traceback'] = traceback.format_exc()
        job['progress'] = 100


def _run_job_legacy(job, spec, out_dir, t0):
    """旧 geometry 路径：引擎 run_solver + write_report（保持原行为）。"""
    # 注意：必须传用户级 spec（cfg 是内部表示，parse_spec 不幂等）
    result = gk.run_solver(spec)
    elapsed = time.time() - t0
    job['progress'] = 90
    files = report_mod.write_report(result, out_dir)
    _write_csv(out_dir, result, None)
    payload = {
        'result': result,
        'spec': spec,                     # 回填默认值后的完整 spec（可核验区）
        'assumptions': job['assumptions'],
        'warnings': job['warnings'],
        'engine': 'generic_kernel.py',
        'n_mc': result['n_mc'],
        'seed': result['seed'],
        'elapsed_sec': round(elapsed, 3),
        'job_dir': os.path.relpath(out_dir, ROOT),  # 相对路径，避免泄露本机绝对路径
        'files': [os.path.basename(f) for f in files] + ['result.json', 'result_summary.csv'],
    }
    return payload


def _run_job_modeling(job, adapter, model_spec, out_dir, t0):
    """统一 ModelSpec 路径：适配器 solve → ResultSpec → 统一 payload。"""
    res = adapter.solve(model_spec)
    elapsed = time.time() - t0
    job['progress'] = 90
    if res.status != 'solved':
        raise RuntimeError(res.error['message'])
    report_text = adapter.report(res)
    base = (res.model_name or 'result')[:40]
    for ch in '\\/:*?"<>|':
        base = base.replace(ch, '_')
    txt_path = os.path.join(out_dir, base + '_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    payload = {
        'model_type': adapter.model_type,
        'model_name': res.model_name,
        'summarize': adapter.summarize(res),
        'diagnostics': adapter.diagnostics(res),
        'plot': adapter.plot(res),
        'result': res.to_dict(),          # 统一 ResultSpec
        'report_text': report_text,
        'assumptions': res.assumptions + list(job.get('assumptions', [])),
        'warnings': res.warnings + list(job.get('warnings', [])),
        'engine': 'modeling/adapters/%s.py' % adapter.model_type,
        'elapsed_sec': round(elapsed, 3),
        'job_dir': os.path.relpath(out_dir, ROOT),  # 相对路径，避免泄露本机绝对路径
        'files': [os.path.basename(txt_path), 'result.json', 'result_summary.csv'],
    }
    # geometry 兼容：引擎原始结果展开到顶层（旧前端继续可用）
    if res.evidence and isinstance(res.evidence, dict) \
            and 'engine_result' in res.evidence:
        er = res.evidence['engine_result']
        for key in ('points', 'grid', 'threshold', 'target', 'n_mc', 'seed',
                    'name', 'dim', 'box', 'periodic'):
            if key in er:
                payload[key] = er[key]
        _write_csv(out_dir, er, None)
        if os.path.exists(txt_path):
            payload['files'] = [os.path.basename(txt_path), 'result.json',
                                'result_summary.csv']
    else:
        _write_csv(out_dir, None, res)
    return payload


def _write_csv(out_dir, engine_result=None, result_spec=None):
    """逐档/结果摘要 → CSV（可核验下载）。"""
    buf = io.StringIO()
    w = csv.writer(buf)
    if engine_result is not None:
        w.writerow(['x', 'n_entities', 'estimate', 'ci_lo', 'ci_hi',
                    'n_mc', 'n_hit'])
        for p in engine_result.get('points', []):
            st = p['stats']
            val = st['p_hat'] if st['kind'] == 'binary' else st['mean']
            ci = st.get('ci95') or ('', '')
            ne = p['n_entities']
            ne_s = ne[0] if isinstance(ne, list) and len(ne) == 1 else ne
            w.writerow([p.get('x', ''), ne_s, '%.8g' % val,
                        '' if ci[0] == '' else '%.8g' % ci[0],
                        '' if ci[1] == '' else '%.8g' % ci[1],
                        st['n_mc'], st.get('n_hit', '')])
    elif result_spec is not None:
        w.writerow(['field', 'value'])
        d = result_spec.to_dict()
        for key in ('estimate', 'confidence_interval', 'prediction_interval',
                    'numerical_error_bound', 'sensitivity_range',
                    'optimality_gap'):
            if d.get(key) is not None:
                w.writerow([key, json.dumps(d[key], ensure_ascii=False)])
        diag = d.get('diagnostics') or {}
        for k, v in diag.items():
            if not isinstance(v, (dict, list)):
                w.writerow(['diag.' + k, v])
        for k in ('assumptions', 'warnings'):
            for item in d.get(k, []):
                w.writerow([k, item])
    with open(os.path.join(out_dir, 'result_summary.csv'), 'w',
              encoding='utf-8-sig', newline='') as f:
        f.write(buf.getvalue())


def _start_job(spec, cfg=None, assumptions=None, warnings=None,
               adapter=None, model_spec=None):
    job_id = uuid.uuid4().hex[:12]
    job = {
        'id': job_id,
        'status': 'queued',
        'progress': 0,
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'assumptions': assumptions or [],
        'warnings': warnings or [],
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    t = threading.Thread(target=_run_job,
                         args=(job_id, spec, cfg, adapter, model_spec),
                         daemon=True)
    t.start()
    return job_id


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------

MIME = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.png': 'image/png',
    '.json': 'application/json; charset=utf-8',
    '.txt': 'text/plain; charset=utf-8',
}


class Handler(BaseHTTPRequestHandler):
    server_version = 'MathWorkbench/1.0'

    # ---- 工具 ----
    def _send(self, code, body, ctype='application/json; charset=utf-8'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False, indent=2)
        data = body.encode('utf-8') if isinstance(body, str) else body
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _json_err(self, code, msg):
        self._send(code, {'ok': False, 'error': msg})

    def _static(self, name):
        """web/ 目录静态文件（防路径穿越：只允许文件名）。"""
        name = os.path.basename(name)   # 拒绝任何路径穿越
        p = os.path.join(WEB_DIR, name)
        if not os.path.isfile(p):
            self._json_err(404, '页面资源不存在：%s' % name)
            return
        ext = os.path.splitext(name)[1].lower()
        with open(p, 'rb') as f:
            self._send(200, f.read(), MIME.get(ext, 'application/octet-stream'))

    def _read_json(self):
        length = int(self.headers.get('Content-Length', 0) or 0)
        if length <= 0:
            raise ValueError('请求体为空，请发送 JSON')
        if length > MAX_JSON_BYTES:
            raise ValueError('请求体过大（上限 %d 字节）' % MAX_JSON_BYTES)
        raw = self.rfile.read(length).decode('utf-8', errors='replace')
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError('JSON 解析失败：第 %d 行第 %d 列 —— %s'
                             % (e.lineno, e.colno, e.msg))

    # ---- 访问口令 ----
    def _auth_ok(self):
        cookie = self.headers.get('Cookie', '') or ''
        for part in cookie.split(';'):
            part = part.strip()
            if part.startswith(COOKIE_NAME + '='):
                return _check_token(part[len(COOKIE_NAME) + 1:])
        return False

    def _require_auth(self, is_api):
        """未启用口令 → 放行。未认证：API 返回 401，页面 302 到 /login。"""
        if not PASSWORD or self._auth_ok():
            return True
        if is_api:
            self._json_err(401, '需要口令登录：请先访问 /login')
        else:
            self.send_response(HTTPStatus.FOUND)
            self.send_header('Location', '/login')
            self.send_header('Content-Length', '0')
            self.end_headers()
        return False

    def _api_login(self):
        """POST /api/login：校验口令，成功设置登录 cookie。"""
        if not PASSWORD:
            self._json_err(400, '服务未启用口令（未设置 MMR_PASSWORD 环境变量）')
            return
        body = self._read_json()
        pw = body.get('password') if isinstance(body, dict) else None
        if not isinstance(pw, str) or not hmac.compare_digest(
                pw.encode('utf-8'), PASSWORD.encode('utf-8')):
            self._json_err(401, '口令错误')
            return
        data = json.dumps({'ok': True}, ensure_ascii=False).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Set-Cookie', '%s=%s; HttpOnly; Path=/; Max-Age=%d; '
                         'SameSite=Lax'
                         % (COOKIE_NAME, _make_token(), COOKIE_MAX_AGE))
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    # ---- 路由 ----
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip('/') or '/'
        try:
            if path == '/login':
                self._static('login.html')
                return
            if not self._require_auth(is_api=path.startswith('/api/')):
                return
            if path == '/api/health':
                self._api_health()
            elif path == '/api/examples':
                self._api_examples()
            elif path == '/api/model-types':
                self._api_model_types()
            elif path.startswith('/api/job/'):
                self._api_job(path, parsed.query)
            elif path in ('/', '/index.html'):
                self._static('index.html')
            elif path.startswith('/web/'):
                self._static(path[len('/web/'):])
            else:
                self._json_err(404, '接口不存在：%s' % path)
        except BrokenPipeError:
            pass
        except Exception as e:
            self._json_err(500, _sanitize_error('服务器内部错误：%s: %s'
                                                % (type(e).__name__, e)))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip('/')
        try:
            if path == '/api/login':
                self._api_login()
                return
            if not self._require_auth(is_api=True):
                return
            if path == '/api/model':
                self._api_model()
            elif path == '/api/run':
                self._api_run()
            else:
                self._json_err(404, '接口不存在：%s' % path)
        except BrokenPipeError:
            pass
        except ValueError as e:
            self._json_err(HTTPStatus.BAD_REQUEST, _sanitize_error(str(e)))
        except Exception as e:
            self._json_err(500, _sanitize_error('服务器内部错误：%s: %s'
                                                % (type(e).__name__, e)))

    def log_message(self, fmt, *args):
        pass  # 静默访问日志（减少控制台噪音）

    # ---- API 实现 ----
    def _api_health(self):
        caps = REGISTRY.capabilities()
        status_count = {}
        for row in caps['models']:
            status_count[row['status']] = status_count.get(row['status'], 0) + 1
        self._send(200, {
            'ok': True,
            'app': '建模实验台',
            'engine': 'math-model-runner',
            'engine_file': 'generic_kernel.py',   # 相对名，避免泄露本机路径
            'mc_min': MIN_N_MC,
            'default_seed': DEFAULT_SEED,
            'model_provider': MODEL_PROVIDER,
            'model_configured': bool(MODEL_PROVIDER != 'local'
                                     and MODEL_API_KEY and MODEL_ENDPOINT),
            'model_count': len(caps['models']),
            'status_count': status_count,
            'targets': ['cond', 'coverage', 'cluster'],
            'entities': ['sph', 'seg'],
        })

    def _api_examples(self):
        items = []
        if os.path.isdir(EXAMPLES_DIR):
            for fn in sorted(os.listdir(EXAMPLES_DIR)):
                if not fn.endswith('.json'):
                    continue
                p = os.path.join(EXAMPLES_DIR, fn)
                try:
                    with open(p, encoding='utf-8') as f:
                        spec = json.load(f)
                    items.append({'file': fn, 'spec': spec})
                except Exception as e:
                    items.append({'file': fn, 'error': str(e)})
        self._send(200, {'ok': True, 'examples': items})

    def _api_model(self):
        body = self._read_json()
        if not isinstance(body, dict):
            raise ValueError('请求体必须是 JSON 对象 {"question": "..."}')
        q = body.get('question', '')
        if not isinstance(q, str) or not q.strip():
            raise ValueError('question 不能为空：请用一句话描述你的问题')
        # 优先统一路由：本地规则关键词 → 模型类型（含置信度）
        r = model_router.route(q)
        if r['model_type'] is not None and r['confidence'] >= 0.6:
            if r['model_type'] == 'geometry.monte_carlo':
                # 保留既有 geometry 自动建模完整解析（旧规则）
                spec, assumptions, warnings, supported, reason = \
                    build_from_question(q)
                if supported:
                    self._send(200, {
                        'ok': True, 'supported': True,
                        'model_type': 'geometry.monte_carlo',
                        'confidence': r['confidence'],
                        'matched': r['matched'],
                        'spec': _legacy_to_mspec(spec),
                        'legacy_spec': spec,
                        'assumptions': assumptions,
                        'warnings': warnings,
                    })
                    return
            sk = skeleton(r['model_type'])
            if sk is not None:
                mspec = dict(sk['example'])
                mspec['question'] = q
                self._send(200, {
                    'ok': True, 'supported': True,
                    'model_type': r['model_type'],
                    'confidence': r['confidence'],
                    'matched': r['matched'],
                    'spec': mspec,
                    'assumptions': ['自动识别为模型类型：%s（置信度 %.2f）'
                                    % (r['model_type'], r['confidence']),
                                    '模型假设与参数请在确认区核对后运行'],
                    'warnings': ['自动建模结果需人工确认：自然语言生成的'
                                 '模型不是数学证明'],
                })
                return
        # 低置信度/未识别：给出候选，让用户手动选择（不编造）
        self._send(200, {
            'ok': True,
            'supported': False,
            'model_type': r['model_type'],
            'confidence': r['confidence'],
            'matched': r['matched'],
            'candidates': r['candidates'],
            'message': r.get('message', ''),
            'spec': None,
            'assumptions': [],
            'warnings': ['未能高置信度识别问题类型：请在下方手动选择模型类型'
                         '并编辑参数，或补充关键词（方程/回归/检验/优化…）'],
        })

    def _api_run(self):
        body = self._read_json()
        spec = body.get('spec') if isinstance(body, dict) else None
        if not isinstance(spec, dict):
            if isinstance(body, dict) and 'spec' not in body and body:
                spec = body  # 兼容直接传 spec 对象
            else:
                raise ValueError('请求体必须是 {"spec": {...}} 或直接的 spec JSON')
        assumptions = body.get('assumptions', []) if isinstance(body, dict) else []
        warnings = body.get('warnings', []) if isinstance(body, dict) else []
        # ---- 统一 ModelSpec 路径（含 model_type 字段）----
        if 'model_type' in spec:
            return self._api_run_modeling(spec, assumptions, warnings)
        # ---- 旧 geometry 路径（无 model_type）：保持原行为 ----
        n = (spec.get('mc') or {}).get('n', MIN_N_MC)
        if isinstance(n, bool) or not isinstance(n, (int, float)) or n < MIN_N_MC:
            raise ValueError('mc.n 必须 ≥ %d（当前为 %s）。为保证结果可信，'
                             '每档蒙特卡洛次数下限为 %d，可增大到 1000/2000。'
                             % (MIN_N_MC, n, MIN_N_MC))
        try:
            cfg = gk.parse_spec(spec)          # 同步校验：错误 → 中文 400
        except (ValueError, TypeError) as e:
            raise ValueError('问题定义不合法：%s' % e)
        full = dict(spec)
        full['name'] = cfg['name']
        full['mc'] = {'n': cfg['n_mc'], 'seed': cfg['seed']}
        job_id = _start_job(full, cfg, assumptions, warnings)
        self._send(200, {'ok': True, 'job_id': job_id,
                         'spec': full, 'n_mc': cfg['n_mc']})

    def _api_run_modeling(self, spec, assumptions, warnings):
        """统一 ModelSpec：注册表分发 → 校验 → 后台求解。"""
        try:
            ms = ModelSpec.from_dict(spec)
            ms.validate()
            adapter = REGISTRY.resolve(ms.model_type)
        except ModelSpecError as e:
            raise ValueError('模型定义不合法：%s' % e)
        except KeyError as e:
            raise ValueError('%s' % e)
        try:
            adapter.require()
        except MissingDependencyError as e:
            raise ValueError('%s' % e)
        # 随机模拟类模型（simulation.enabled）强制 n ≥ 500：
        # geometry/bootstrap 在各自 validate 中检查；统一在此兜底
        try:
            adapter.validate(ms)
        except ModelSpecError as e:
            raise ValueError('模型定义不合法：%s' % e)
        # 回显完整 spec（含默认值）
        full = ms.to_dict()
        job_id = _start_job(full, cfg=None, assumptions=assumptions,
                            warnings=warnings, adapter=adapter,
                            model_spec=ms)
        self._send(200, {'ok': True, 'job_id': job_id,
                         'model_type': adapter.model_type,
                         'spec': full})

    def _api_model_types(self):
        caps = REGISTRY.capabilities()
        for row in caps['models']:
            sk = skeleton(row['model_type'])
            if sk is not None:
                row['example'] = sk['example']
                row['fields'] = sk['fields']
        status_count = {}
        for row in caps['models']:
            status_count[row['status']] = status_count.get(row['status'], 0) + 1
        self._send(200, {'ok': True, 'schema_version': '1.0',
                         'model_provider': MODEL_PROVIDER,
                         'model_configured': bool(MODEL_PROVIDER != 'local'
                                                  and MODEL_API_KEY
                                                  and MODEL_ENDPOINT),
                         'status_count': status_count, 'models': caps['models']})

    def _api_job(self, path, query):
        rest = path[len('/api/job/'):]
        parts = rest.split('/')
        job_id = parts[0]
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            self._json_err(404, '任务不存在：%s（任务可能因服务重启而丢失）'
                           % job_id)
            return
        if len(parts) > 1 and parts[1] == 'file':
            name = (parse_qs(query).get('name') or [''])[0]
            # 白名单：任务实际产出的文件（payload['files']），防路径穿越
            allowed = ['result.json', 'report.txt', 'report.png']
            if job['status'] == 'done' and isinstance(job.get('result'), dict):
                allowed = job['result'].get('files') or allowed
            if name not in allowed or name != os.path.basename(name):
                self._json_err(400, '文件名不合法，可选：%s' % '/'.join(allowed))
                return
            p = os.path.join(JOBS_DIR, job_id, name)
            if not os.path.isfile(p):
                self._json_err(404, '文件不存在（任务未完成或已清理）')
                return
            with open(p, 'rb') as f:
                data = f.read()
            self._send(200, data, MIME.get(os.path.splitext(name)[1],
                                           'application/octet-stream'))
            return
        # 状态轮询
        resp = {'ok': True, 'id': job_id, 'status': job['status'],
                'progress': job['progress'], 'created': job['created']}
        if job['status'] in ('done', 'error'):
            resp['result'] = job.get('result')
            # 安全：不向客户端返回 traceback（可能含本机绝对路径）；
            # 完整堆栈仅保存在服务端 jobs/<id>/ 内，供本地调试
            resp['error'] = _sanitize_error(job.get('error'))
        self._send(200, resp)


def main():
    ap = argparse.ArgumentParser(description='建模实验台本地服务')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    args = ap.parse_args()
    os.makedirs(JOBS_DIR, exist_ok=True)
    _cleanup_old_jobs()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print('=' * 60)
    print('建模实验台已启动')
    print('  访问地址 : http://%s:%d/' % (args.host, args.port))
    print('  引擎     : math-model-runner (generic_kernel.py)')
    print('  模型提供 : %s%s' % (MODEL_PROVIDER,
                                '（已配置外部 LLM）' if
                                (MODEL_PROVIDER != 'local') else
                                '（本地规则解析，无外部 API）'))
    print('  MC 下限  : %d（小于此值会被拒绝）' % MIN_N_MC)
    print('  访问口令 : %s' % ('已启用（MMR_PASSWORD）' if PASSWORD else
                              '未启用（默认仅本机/局域网信任环境）'))
    print('  停止     : Ctrl+C')
    print('=' * 60)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')


if __name__ == '__main__':
    main()
