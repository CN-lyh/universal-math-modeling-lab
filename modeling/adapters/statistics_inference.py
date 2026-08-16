# -*- coding: utf-8 -*-
"""statistics.inference 适配器：假设检验（t / z / 卡方）。

算法：scipy.stats 精确检验统计量。
- t_one：单样本 t 检验（对 μ0）
- t_two：独立双样本 t 检验（Welch）
- t_paired：配对样本 t 检验
- z_one：单样本 z 检验（总体方差已知，正态近似）
- chi2_indep：卡方独立性检验（列联表 data.table）
- chi2_goodness：卡方拟合优度检验（data.observed / data.expected）
区间语义：
- confidence_interval：均值/均值差的 95% 理论置信区间
- 输出：检验统计量、p 值、效应量（Cohen's d / Cramér's V）、样本量
不产生数值误差界/预测区间。
"""
import numpy as np
import scipy.stats as st

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import require_data


_TESTS = ('t_one', 't_two', 't_paired', 'z_one', 'chi2_indep', 'chi2_goodness')


class StatisticsInference(Adapter):
    model_type = 'statistics.inference'
    display_name = '假设检验（t / z / 卡方）'
    category = 'statistics'
    status = 'implemented'
    intervals = ('confidence_interval',)
    dependencies = ()
    description = ('t 检验（单样本/独立/配对）、z 检验、卡方独立性/拟合优度检验：'
                   'scipy.stats 精确统计量；输出统计量、p 值、效应量与 95% 置信区间。')

    def _samples(self, spec):
        test = spec.parameters.get('test')
        if test not in _TESTS:
            self._reject(spec, 'parameters.test 必须是 %s 之一' % '/'.join(_TESTS))
        d = spec.data
        if test in ('chi2_indep', 'chi2_goodness'):
            return test, None
        if test in ('t_one', 'z_one'):
            x = d.get('x')
            if x is None:
                self._reject(spec, '缺少数据 data.x（样本数组）')
            return test, np.asarray(num_list(x, 'data.x'), dtype=float)
        x1, x2 = d.get('x1'), d.get('x2')
        if x1 is None or x2 is None:
            self._reject(spec, '缺少数据 data.x1 / data.x2（两组样本）')
        return test, (np.asarray(num_list(x1, 'data.x1'), dtype=float),
                      np.asarray(num_list(x2, 'data.x2'), dtype=float))

    def validate(self, spec):
        self._samples(spec)
        if spec.parameters.get('test') in ('chi2_indep', 'chi2_goodness'):
            table = require_data(spec, 'table' if spec.parameters['test'] == 'chi2_indep'
                                 else 'observed', '列联表/观测频数')
            if not isinstance(table, (list, tuple)) or not table:
                self._reject(spec, '列联表必须是二维数组')
        mu = spec.parameters.get('mu', 0.0)
        num(mu, 'mu')
        if spec.parameters.get('sigma') is not None:
            sig = num(spec.parameters['sigma'], 'sigma')
            if sig <= 0:
                self._reject(spec, 'sigma 必须 > 0')

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '假设检验'
        test, samples = self._samples(spec)
        mu0 = float(spec.parameters.get('mu', 0.0))
        result.add_assumption('显著性水平默认 α=0.05；p < α 拒绝原假设')
        result.add_assumption('t/z 检验假设样本近似正态；Welch t 不假设等方差')
        stat, p, ci, eff, extra = self._run(test, samples, spec, mu0)
        result.set_estimate({'statistic': float(stat), 'p': float(p),
                             'effect_size': eff}, label='检验结果')
        if ci is not None:
            result.set_ci(None, ci[0], ci[1], level=0.95,
                          method='t 理论置信区间' if test.startswith('t') else 'z 正态近似')
        diag = dict(extra)
        diag.update(test=test, statistic=float(stat), p_value=float(p),
                    effect_size=eff, alpha=0.05,
                    significant=bool(p < 0.05))
        result.set_diag(**diag)
        result.set_evidence(
            test=test, mu0=mu0,
            reproduce='modeling/adapters/statistics_inference.py')
        return result

    def _run(self, test, samples, spec, mu0):
        if test == 't_one':
            x = samples
            t, p = st.ttest_1samp(x, mu0)
            n = len(x)
            m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
            ci = (m - st.t.ppf(0.975, n - 1) * se,
                  m + st.t.ppf(0.975, n - 1) * se)
            d = (m - mu0) / x.std(ddof=1) if x.std(ddof=1) > 0 else 0.0
            return t, p, ci, float(d), {'n': n, 'mean': float(m)}
        if test == 't_two':
            x1, x2 = samples
            t, p = st.ttest_ind(x1, x2, equal_var=False)
            n1, n2 = len(x1), len(x2)
            sp = np.sqrt((x1.var(ddof=1) + x2.var(ddof=1)) / 2)
            se = np.sqrt(x1.var(ddof=1) / n1 + x2.var(ddof=1) / n2)
            diff = x1.mean() - x2.mean()
            df = se ** 4 / ((x1.var(ddof=1) / n1) ** 2 / (n1 - 1) +
                            (x2.var(ddof=1) / n2) ** 2 / (n2 - 1))
            ci = (diff - st.t.ppf(0.975, df) * se,
                  diff + st.t.ppf(0.975, df) * se)
            d = diff / sp if sp > 0 else 0.0
            return t, p, ci, float(d), {'n': n1 + n2, 'mean_diff': float(diff)}
        if test == 't_paired':
            x1, x2 = samples
            if len(x1) != len(x2):
                self._reject(spec, '配对样本 x1/x2 长度必须相等')
            d = x1 - x2
            t, p = st.ttest_rel(x1, x2)
            n = len(d)
            se = d.std(ddof=1) / np.sqrt(n)
            ci = (d.mean() - st.t.ppf(0.975, n - 1) * se,
                  d.mean() + st.t.ppf(0.975, n - 1) * se)
            cohen = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0
            return t, p, ci, float(cohen), {'n': n, 'mean_diff': float(d.mean())}
        if test == 'z_one':
            x = samples
            sigma = float(spec.parameters.get('sigma'))
            if sigma is None:
                self._reject(spec, 'z 检验需要 parameters.sigma（总体标准差）')
            n = len(x)
            se = sigma / np.sqrt(n)
            z = (x.mean() - mu0) / se
            p = 2 * st.norm.sf(abs(z))
            ci = (x.mean() - st.norm.ppf(0.975) * se,
                  x.mean() + st.norm.ppf(0.975) * se)
            eff = (x.mean() - mu0) / sigma
            return z, p, ci, float(eff), {'n': n, 'mean': float(x.mean())}
        if test == 'chi2_indep':
            table = np.asarray(spec.data['table'], dtype=float)
            chi2, p, dof, _ = st.chi2_contingency(table)
            n = float(table.sum())
            phi2 = chi2 / n
            r, c = table.shape
            v = np.sqrt(phi2 / min(r - 1, c - 1)) if min(r - 1, c - 1) > 0 else 0.0
            return chi2, p, None, float(v), {'dof': int(dof), 'n': int(n)}
        # chi2_goodness
        obs = np.asarray(spec.data['observed'], dtype=float)
        exp = spec.data.get('expected')
        if exp is None:
            exp = np.full_like(obs, obs.sum() / len(obs))
        exp = np.asarray(exp, dtype=float)
        if len(obs) != len(exp):
            self._reject(spec, 'observed 与 expected 长度必须相等')
        chi2 = np.sum((obs - exp) ** 2 / exp)
        dof = len(obs) - 1
        p = st.chi2.sf(chi2, dof)
        return chi2, p, None, 0.0, {'dof': int(dof), 'n': int(obs.sum())}

    def summarize(self, result):
        d = result.diagnostics or {}
        items = [('检验', d.get('test')),
                 ('统计量', '%.6g' % d.get('statistic')),
                 ('p 值', '%.6g' % d.get('p_value')),
                 ('效应量', '%.4f' % d.get('effect_size')),
                 ('结论', '拒绝 H0' if d.get('significant') else '不拒绝 H0')]
        if result.confidence_interval:
            c = result.confidence_interval
            items.append(('95%% CI', '[%.6g, %.6g]' % (c['lower'], c['upper'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        L = []
        L.append('=' * 60)
        L.append('假设检验：%s' % result.model_name)
        L.append('=' * 60)
        L.append('检验：%s' % d.get('test'))
        L.append('统计量 = %.8g' % d.get('statistic'))
        L.append('p 值 = %.8g' % d.get('p_value'))
        L.append('效应量 = %.4f' % d.get('effect_size'))
        if result.confidence_interval:
            c = result.confidence_interval
            L.append('95%% CI = [%.8g, %.8g]（%s）'
                     % (c['lower'], c['upper'], c['method']))
        L.append('结论（α=0.05）：%s' %
                 ('拒绝原假设' if d.get('significant') else '不拒绝原假设'))
        L.append('')
        L.append('区间说明：CI 为参数的理论置信区间；p 值为检验概率，'
                 '两者都依赖样本假设，不等于数值误差界。')
        return '\n'.join(L)
