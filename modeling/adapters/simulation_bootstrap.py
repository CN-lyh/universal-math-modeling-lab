# -*- coding: utf-8 -*-
"""simulation.bootstrap 适配器：Bootstrap / 置换检验 / 蒙特卡洛推断。

算法（numpy 手写，无第三方统计库）：
- bootstrap：对样本有放回重采样 n 次，估计统计量（mean/median/prop/std）
  的分位数 95% CI 与标准误
- permutation：两样本置换检验（随机重排标签），经验 p 值
- mc_estimate：蒙特卡洛估计任意统计函数 f(data)（data.mc_gen 生成器函数名可选）
区间语义：
- confidence_interval：Bootstrap 分位数 95% CI（百分位法）+ 标准误
n 规则：最小 500，默认 1000，支持 seed 复现。
"""
import numpy as np

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import validate_simulation, DEFAULT_N_MC


class SimulationBootstrap(Adapter):
    model_type = 'simulation.bootstrap'
    display_name = 'Bootstrap / 置换检验 / MC'
    category = 'simulation'
    status = 'implemented'
    intervals = ('confidence_interval',)
    dependencies = ()
    description = ('Bootstrap 重采样（有放回，n≥500 默认 1000）、两样本置换检验、'
                   '蒙特卡洛统计量估计：分位数 95% 置信区间与标准误，支持种子复现。')

    def _mode(self, spec):
        mode = spec.parameters.get('mode', 'bootstrap')
        if mode not in ('bootstrap', 'permutation', 'mc_estimate'):
            self._reject(spec, 'parameters.mode 必须是 bootstrap/permutation/mc_estimate')
        stat = spec.parameters.get('statistic', 'mean')
        if mode == 'bootstrap' and stat not in ('mean', 'median', 'prop', 'std'):
            self._reject(spec, 'parameters.statistic 必须是 mean/median/prop/std')
        return mode, stat

    def validate(self, spec):
        # 强制 simulation.enabled 且 n ≥ 500（本模型为随机模拟模型）
        if not spec.sim_enabled:
            self._reject(spec, '本模型必须开启 simulation.enabled（Bootstrap/置换/MC）')
        validate_simulation(spec.simulation)
        mode, stat = self._mode(spec)
        if mode in ('bootstrap', 'permutation'):
            x = spec.data.get('x')
            if x is None:
                self._reject(spec, '缺少数据 data.x（样本数组）')
            num_list(x, 'data.x')
            if mode == 'permutation' and spec.data.get('y') is None:
                self._reject(spec, '置换检验需要 data.y（第二组样本）')

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or 'Bootstrap 推断'
        mode, stat = self._mode(spec)
        n, seed = validate_simulation(spec.simulation)
        result.add_assumption('Bootstrap：有放回重采样 %d 次，种子 %d，可复现'
                              % (n, seed))
        result.add_assumption('置信区间为百分位法 95%% CI（2.5%%–97.5%% 分位数）')
        result.add_assumption('Bootstrap CI 依赖样本代表性，'
                              '不能纠正抽样偏差')
        rng = np.random.default_rng(seed)
        try:
            if mode == 'bootstrap':
                x = np.asarray(num_list(spec.data['x'], 'data.x'), dtype=float)
                draws = self._bootstrap(x, stat, n, rng)
            elif mode == 'permutation':
                draws, p = self._permutation(spec, n, rng)
                result.set_diag(n_perm=n, p_value=p, seed=seed)
                result.set_evidence(permutations=n, seed=seed,
                                    reproduce='modeling/adapters/'
                                              'simulation_bootstrap.py')
                result.set_estimate({'p_value': float(p)}, label='置换检验结果')
                return result
            else:
                draws = self._mc_estimate(spec, n, rng)
        except Exception as e:
            return result.fail('solver', '%s' % e)
        q = np.percentile(draws, [2.5, 97.5])
        est = float(np.mean(draws))
        se = float(draws.std(ddof=1)) if len(draws) > 1 else 0.0
        result.set_estimate({'bootstrap_mean': est, 'se': se}, label='统计量估计')
        result.set_ci(est, float(q[0]), float(q[1]), level=0.95,
                      method='Bootstrap 百分位法（2.5%%–97.5%%）')
        result.set_diag(n_boot=n, seed=seed, statistic=stat,
                        method='numpy 手写重采样',
                        quantiles={'p2.5': float(q[0]), 'p97.5': float(q[1])},
                        draws_sample=[float(v) for v in draws[:10]])
        result.set_evidence(
            n=n, seed=seed, statistic=stat,
            reproduce='modeling/adapters/simulation_bootstrap.py')
        return result

    def _bootstrap(self, x, stat, n, rng):
        out = np.empty(n)
        for i in range(n):
            s = rng.choice(x, size=len(x), replace=True)
            if stat == 'mean':
                out[i] = s.mean()
            elif stat == 'median':
                out[i] = np.median(s)
            elif stat == 'prop':
                out[i] = (s > 0.5).mean() if np.all((x >= 0) & (x <= 1)) \
                    else np.nanmean(s > 0.5)
            else:
                out[i] = s.std(ddof=1)
        return out

    def _permutation(self, spec, n, rng):
        x1 = np.asarray(num_list(spec.data['x'], 'data.x'), dtype=float)
        x2 = np.asarray(num_list(spec.data['y'], 'data.y'), dtype=float)
        obs = abs(x1.mean() - x2.mean())
        pooled = np.concatenate([x1, x2])
        m = len(x1)
        n_greater = 0
        for _ in range(n):
            rng.shuffle(pooled)
            a, b = pooled[:m], pooled[m:]
            if abs(a.mean() - b.mean()) >= obs:
                n_greater += 1
        p = (n_greater + 1) / (n + 1)  # 加 1 校正（含观察值本身）
        return None, float(p)

    def _mc_estimate(self, spec, n, rng):
        """蒙特卡洛估计：data.fn 为 numpy 向量化函数（字符串表达式），
        对 data.n_obs 个样本的统计量做 n 次估计。"""
        fn_expr = spec.data.get('fn')
        n_obs = int(spec.data.get('n_obs', 100))
        if not isinstance(fn_expr, str):
            self._reject(spec, 'mc_estimate 模式需要 data.fn（统计函数表达式，'
                              '如 "x.mean()"）与 data.n_obs')
        import sympy as sp
        out = np.empty(n)
        sym = sp.Symbol('x')
        try:
            fe = sp.sympify(fn_expr)
        except Exception as e:
            self._reject(spec, 'data.fn 解析失败：%s' % e)
        fn = sp.lambdify(sym, fe, modules='numpy')
        for i in range(n):
            x = rng.normal(size=n_obs)
            out[i] = float(fn(x))
        return out

    def summarize(self, result):
        d = result.diagnostics or {}
        items = [('模式', d.get('statistic') or '置换检验')]
        if result.estimate and result.estimate['value'] is not None:
            ev = result.estimate['value']
            if 'p_value' in ev:
                items = [('p 值（置换检验）', '%.6g' % ev['p_value']),
                         ('置换次数', '%d' % d.get('n_perm')),
                         ('种子', '%d' % d.get('seed'))]
            else:
                items = [('Bootstrap 均值', '%.6g' % ev['bootstrap_mean']),
                         ('标准误', '%.6g' % ev['se']),
                         ('重采样次数', '%d' % d.get('n_boot')),
                         ('种子', '%d' % d.get('seed'))]
        if result.confidence_interval:
            c = result.confidence_interval
            items.append(('95%% CI', '[%.6g, %.6g]' % (c['lower'], c['upper'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        """SVG 图元：Bootstrap 分布直方图。"""
        d = result.diagnostics or {}
        if not d.get('draws_sample'):
            return {'kind': 'none'}
        return {'kind': 'hist', 'x_label': '统计量', 'y_label': '频数',
                'sample': d['draws_sample']}

    def report(self, result):
        d = result.diagnostics or {}
        ev = result.estimate['value'] if result.estimate else {}
        L = []
        L.append('=' * 60)
        L.append('Bootstrap 推断：%s' % result.model_name)
        L.append('=' * 60)
        if 'p_value' in ev:
            L.append('置换检验：p = %.8g（%d 次置换，种子 %d）'
                     % (ev['p_value'], d.get('n_perm'), d.get('seed')))
        else:
            L.append('统计量：%s' % d.get('statistic'))
            L.append('Bootstrap 均值 = %.8g   标准误 = %.8g' %
                     (ev.get('bootstrap_mean'), ev.get('se')))
            if result.confidence_interval:
                c = result.confidence_interval
                L.append('95%% CI（百分位法）= [%.8g, %.8g]' % (c['lower'], c['upper']))
            L.append('重采样次数：%d（种子 %d）' % (d.get('n_boot'), d.get('seed')))
        L.append('')
        L.append('区间说明：CI 为 Bootstrap 百分位区间，是统计置信区间；'
                 '依赖样本代表性，不纠正抽样偏差。')
        return '\n'.join(L)
