# -*- coding: utf-8 -*-
"""statistics.anova 适配器：单因素方差分析（ANOVA）。

算法：scipy.stats.f_oneway（F 统计量）+ 组间/组内平方和分解 + η² 效应量
+ Tukey HSD 事后检验（statsmodels，组间两两比较）。
区间语义：
- confidence_interval：各组均值差异的 Tukey 事后 95% CI
- 输出：F、p、η²、组均值表、事后比较
"""
import numpy as np
import scipy.stats as st

from ..registry import Adapter
from ..schema import num, num_list


class StatisticsANOVA(Adapter):
    model_type = 'statistics.anova'
    display_name = '方差分析（ANOVA）'
    category = 'statistics'
    status = 'implemented'
    intervals = ('confidence_interval',)
    dependencies = ('statsmodels',)
    description = ('单因素方差分析：scipy f_oneway（F 检验）+ η² 效应量 + '
                   'Tukey HSD 事后两两比较（95% 置信区间）。')

    def _groups(self, spec):
        groups = spec.data.get('groups')
        if not isinstance(groups, (list, tuple)) or len(groups) < 2:
            self._reject(spec, 'data.groups 必须是 ≥2 组的样本数组，'
                              '如 [[1,2,3],[2,3,4]]')
        out = []
        for i, g in enumerate(groups):
            if not isinstance(g, (list, tuple)) or not g:
                self._reject(spec, 'groups[%d] 必须是非空样本数组' % i)
            arr = np.asarray(num_list(g, 'groups[%d]' % i), dtype=float)
            # 单观测无法估计组内方差（numpy 对单元素 std(ddof=1) 返回 nan，
            # 故必须按长度判断，不能依赖 std == 0）
            if len(arr) < 2:
                self._reject(spec, 'groups[%d] 只有一个观测，无法估计方差' % i)
            out.append(arr)
        return out

    def validate(self, spec):
        self._groups(spec)

    def solve(self, spec):
        self.require()  # statsmodels 缺失时抛 MissingDependencyError（Tukey 不静默降级）
        result = self._result()
        result.model_name = spec.question or '单因素方差分析'
        groups = self._groups(spec)
        result.add_assumption('单因素方差分析假设：各组独立、正态、方差齐性'
                              '（Levene 检验可校验）')
        result.add_assumption('η² 效应量 = SS_between / SS_total')
        try:
            F, p = st.f_oneway(*groups)
        except Exception as e:
            return result.fail('solver', 'f_oneway 失败：%s' % e)
        # 平方和分解
        all_ = np.concatenate(groups)
        grand = all_.mean()
        ss_total = float(np.sum((all_ - grand) ** 2))
        ss_between = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
        ss_within = float(sum(np.sum((g - g.mean()) ** 2) for g in groups))
        eta2 = ss_between / ss_total if ss_total > 0 else 0.0
        # 事后 Tukey HSD（statsmodels 公开接口 conf_int/reject，不依赖私有表）
        tukey = None
        try:
            from itertools import combinations
            from statsmodels.stats.multicomp import pairwise_tukeyhsd
            data = np.concatenate(groups)
            labels = np.concatenate(
                [np.repeat('组%d' % (i + 1), len(g)) for i, g in enumerate(groups)])
            res = pairwise_tukeyhsd(data, labels, alpha=0.05)
            ci_arr = np.asarray(res.confint, dtype=float)  # confint 是属性（0.14.x）
            pairs = [['组%d' % (a + 1), '组%d' % (b + 1)]
                     for a, b in combinations(range(len(groups)), 2)]
            tukey = {
                'pairs': pairs,
                'ci': [[float(v) for v in row] for row in ci_arr],
                'reject': [bool(r) for r in res.reject],
            }
            result.add_assumption('Tukey HSD 事后比较给出各组均值差的 95% 置信区间'
                                  '（控制多重比较）')
        except Exception:
            result.add_warning('Tukey HSD 事后检验不可用（statsmodels 缺失或样本不足）')
        result.set_estimate({'F': float(F), 'p': float(p), 'eta2': eta2},
                            label='F 检验结果')
        # 组间差异 CI：用 Tukey（有）否则各均值 CI
        if tukey:
            cis = [t for t in tukey['ci'] if t is not None]
            if cis:
                lo = min(t[0] for t in cis)
                hi = max(t[1] for t in cis)
                result.set_ci(None, lo, hi, level=0.95,
                              method='Tukey HSD 组间均值差（控制多重比较）')
        # 各组均值 95% CI 半宽（t 分布）：供前端误差棒
        ci_half = []
        for g in groups:
            n_i = len(g)
            se = g.std(ddof=1) / np.sqrt(n_i) if n_i > 1 else 0.0
            ci_half.append(float(st.t.ppf(0.975, n_i - 1) * se))
        result.set_diag(
            F=float(F), p=float(p), eta2=eta2,
            ss_between=ss_between, ss_within=ss_within, ss_total=ss_total,
            n_groups=len(groups), n=len(all_),
            means=[float(g.mean()) for g in groups],
            sizes=[int(len(g)) for g in groups],
            ci_half=ci_half,
            method='scipy.stats.f_oneway')
        result.set_evidence(
            tukey=tukey,
            reproduce='modeling/adapters/statistics_anova.py')
        return result

    def summarize(self, result):
        d = result.diagnostics or {}
        items = [('F 统计量', '%.6g' % d.get('F')),
                 ('p 值', '%.6g' % d.get('p')),
                 ('η² 效应量', '%.4f' % d.get('eta2')),
                 ('组数/样本', '%d 组 / %d' % (d.get('n_groups'), d.get('n'))),
                 ('结论', '组间差异显著' if d.get('p') < 0.05 else '组间差异不显著')]
        if result.confidence_interval:
            c = result.confidence_interval
            items.append(('组间差 95%% CI', '[%.4g, %.4g]' % (c['lower'], c['upper'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        d = result.diagnostics or {}
        if not d.get('means'):
            return {'kind': 'none'}
        half = d.get('ci_half', [0.0] * len(d['means']))
        return {'kind': 'bar_ci',
                'labels': ['组%d' % (i + 1) for i in range(len(d['means']))],
                'values': d['means'],
                'lower': [m - h for m, h in zip(d['means'], half)],
                'upper': [m + h for m, h in zip(d['means'], half)],
                'x_label': '组', 'y_label': '均值（±95% CI）'}

    def report(self, result):
        d = result.diagnostics or {}
        L = []
        L.append('=' * 60)
        L.append('方差分析：%s' % result.model_name)
        L.append('=' * 60)
        L.append('F(%d, %d) = %.6g' % (d.get('n_groups') - 1,
                                       d.get('n') - d.get('n_groups'), d.get('F')))
        L.append('p 值 = %.8g' % d.get('p'))
        L.append('η² = %.6f（SS_between/SS_total）' % d.get('eta2'))
        L.append('组均值：%s' % ', '.join(
            '组%d=%.4f' % (i + 1, m) for i, m in enumerate(d.get('means', []))))
        tukey = (result.evidence or {}).get('tukey')
        if tukey:
            L.append('Tukey HSD 事后比较（95% CI）：')
            for (a, b), (lo, hi), rej in zip(tukey['pairs'], tukey['ci'], tukey['reject']):
                L.append('  %s vs %s: diff CI [%.4g, %.4g] %s'
                         % (a, b, lo, hi, '显著' if rej else '不显著'))
        L.append('')
        L.append('区间说明：组间差异 CI 为 Tukey HSD 结果（控制多重比较）；'
                 'ANOVA 假设组内正态与方差齐性，p 值依赖该假设。')
        return '\n'.join(L)
