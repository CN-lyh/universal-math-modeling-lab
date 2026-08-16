# -*- coding: utf-8 -*-
"""自然语言 → 模型类型路由（modeling/router.py）。

local 模式：纯规则关键词匹配 + 置信度评分。
- 高分（≥0.6）：直接给出候选模型与假设，仍需用户确认
- 低分（<0.6）：返回全部已实现类型，让用户手动选择
- 未匹配：不编造——返回 candidates 与提示

LLM 模式（MODEL_PROVIDER 配置）输出必须经过 ModelSpec 校验，
不能直接执行代码、不能决定最终结果、不能绕过用户确认（见 web_app.py）。
"""
import re

from .registry import REGISTRY


# 路由规则：model_type → (关键词列表, 排除词列表)
# 排除词语义：本模型的关键词命中，但问题含排除词时不计分——
# 解决泛词冲突（「方程」不应从「方程组/微分方程/回归方程」里得分）。
ROUTES = [
    ('geometry.monte_carlo', [
        '贯通', '导电', '通路', '连通', '导通', '渗流', '覆盖', '覆盖率',
        '连通簇', '最大簇', '孤立', '随机放置', '颗粒', '圆盘', '传感器',
        '球', '圆柱', '纤维', '检测点', '体积分数', 'percolat', 'conduct'],
     []),
    ('equation.univariate', [
        '求根', '零点', '一元方程', '解方程', '方程的根', '的根', '方程',
        '根（', '求解 x', 'f(x)=0', 'f(x) = 0'],
     ['方程组', '微分方程', '积分方程', '差分方程', '回归方程']),
    ('equation.nonlinear', [
        '方程组', '联立方程', '非线性方程组', '多元方程'],
     []),
    ('ode.ivp', [
        '微分方程', '常微分', '初值问题', '增长率', '增长模型', '传染',
        '衰减', 'logistic 曲线', '轨迹', '种群'],
     []),
    ('optimization.linear', [
        '线性规划', '线性优化', 'lp', '运输问题', '资源配置', '分配问题',
        '利润最大', '成本最小', '费用最小'],
     []),
    ('optimization.milp', [
        '整数规划', 'milp', '指派问题', '选址', '排班', '0-1', '整数变量'],
     []),
    ('optimization.nonlinear', [
        '非线性优化', '非线性规划', '最优解', '最优化', '极大化', '极小化',
        '最大化', '最小化', '极值'],
     []),
    ('regression.linear', [
        '线性回归', '回归', '拟合', '最小二乘', '相关分析', '预测模型'],
     ['logistic 回归', '逻辑回归']),
    ('regression.logistic', [
        'logistic 回归', '逻辑回归', '患病概率', '二分类', '发生概率',
        'logit'],
     []),
    ('statistics.inference', [
        '假设检验', '显著性', 't 检验', 'z 检验', '卡方检验', '是否显著',
        'p 值', '置信区间（样本）', '检验差异'],
     []),
    ('statistics.anova', [
        '方差分析', 'anova', '多组比较', '组间差异', '多组均值'],
     []),
    ('simulation.bootstrap', [
        'bootstrap', '自助法', '置换检验', '重采样', '蒙特卡洛推断',
        '经验分布'],
     []),
]


def _score(question, keywords, excludes):
    q = question.lower()
    hits = 0
    for kw in keywords:
        if kw.lower() in q:
            if any(ex.lower() in q for ex in excludes):
                continue
            hits += 1
    return hits


def route(question):
    """→ {'model_type', 'confidence', 'matched', 'candidates'}。
    confidence ∈ [0,1]；≥0.6 建议直接使用（仍需用户确认假设）；
    <0.6 时 model_type 为 None，candidates 为建议列表。"""
    question = question or ''
    best_type, best_hits, best_matched = None, 0, []
    scored = []
    for mtype, kws, exs in ROUTES:
        h = _score(question, kws, exs)
        if h > 0:
            matched = [k for k in kws
                       if k.lower() in question.lower()
                       and not any(e.lower() in question.lower() for e in exs)]
            scored.append((h, mtype, matched))
            if h > best_hits:
                best_type, best_hits, best_matched = mtype, h, matched
    if best_type is None:
        return {
            'model_type': None, 'confidence': 0.0, 'matched': [],
            'candidates': [a.model_type for a in REGISTRY.all()
                           if a.check_status() == 'implemented'],
            'message': '未识别到明确模型类型，请手动选择',
        }
    confidence = min(0.95, 0.5 + 0.1 * best_hits)
    candidates = [m for h, m, _ in sorted(scored, reverse=True)[:3]]
    return {
        'model_type': best_type, 'confidence': confidence,
        'matched': best_matched, 'candidates': candidates,
        'message': '命中关键词：%s' % '、'.join(best_matched),
    }


def route_with_spec(question):
    """路由 + 生成 ModelSpec 草稿（骨架，无数据；用户填充后校验）。"""
    r = route(question)
    spec = None
    if r['model_type'] is not None:
        ad = REGISTRY.get(r['model_type'])
        if ad.default_spec is not None:
            spec = ad.default_spec.to_dict()
        else:
            spec = {
                'schema_version': '1.0', 'model_type': r['model_type'],
                'question': question, 'variables': [], 'parameters': {},
                'data': {}, 'objective': {}, 'constraints': [],
                'simulation': {'enabled': False, 'n': 1000,
                               'seed': 20260816},
            }
        spec['question'] = question
    return r, spec
