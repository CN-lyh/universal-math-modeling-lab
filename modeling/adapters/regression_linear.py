# -*- coding: utf-8 -*-
"""regression.linear 适配器：线性/多元回归。

算法：statsmodels OLS（正规方程，理论标准误）；可选 Bootstrap ≥ 500 复验。
区间语义：
- confidence_interval：参数 95% 置信区间（t 分布理论值）+ 预测均值 CI
- prediction_interval：新观测预测区间（含残差方差，理论值）
- 不产生数值误差界/最优性 gap
输出：回归系数、R²、调整 R²、F 检验、参数 t/p、残差。
"""
import numpy as np

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import check_equal_len, require_data


class RegressionLinear(Adapter):
    model_type = 'regression.linear'
    display_name = '线性回归（多元）'
    category = 'regression'
    status = 'implemented'
    intervals = ('confidence_interval', 'prediction_interval')
    dependencies = ('statsmodels',)
    description = ('线性/多元回归 y = Xβ + ε：statsmodels OLS（理论标准误）；'
                   '输出系数及其 95% 置信区间、预测区间、R²、F 检验与残差；'
                   '可选 Bootstrap ≥ 500 复验系数区间。')

    def _data(self, spec):
        d = spec.data
        X = d.get('X')
        y = d.get('y')
        if X is None or y is None:
            self._reject(spec, '缺少数据：data.X（自变量矩阵，N×k）与 data.y（因变量）')
        if not isinstance(X, (list, tuple)) or not isinstance(y, (list, tuple)):
            self._reject(spec, 'data.X 必须是二维数组，data.y 必须是一维数组')
        Xm = np.asarray(X, dtype=float)
        ym = np.asarray([num(v, 'y') for v in y], dtype=float)
        if Xm.ndim == 1:
            Xm = Xm.reshape(-1, 1)
        if Xm.ndim != 2 or Xm.shape[0] != ym.shape[0]:
            self._reject(spec, 'X 与 y 行数不一致（X: %s, y: %d）'
                              % (Xm.shape, ym.shape[0]))
        if not np.all(np.isfinite(Xm)):
            self._reject(spec, 'X 含非有限值')
        if Xm.shape[0] < Xm.shape[1] + 1:
            self._reject(spec, '样本量 %d 必须大于参数个数（截距+%d）'
                              % (Xm.shape[0], Xm.shape[1]))
        return Xm, ym

    def validate(self, spec):
        from ..validation import validate_simulation
        self._data(spec)
        if spec.sim_enabled:
            validate_simulation(spec.simulation)  # Bootstrap 复验时 n ≥ 500

    def solve(self, spec):
        self.require()  # statsmodels 缺失时抛 MissingDependencyError（不静默）
        import statsmodels.api as sm
        result = self._result()
        result.model_name = spec.question or '线性回归'
        Xm, ym = self._data(spec)
        Xc = sm.add_constant(Xm)  # 截距
        try:
            model = sm.OLS(ym, Xc).fit()
        except Exception as e:
            return result.fail('solver', 'OLS 拟合失败：%s（检查数据是否共线/退化）' % e)
        n, k = Xc.shape
        params = model.params
        ci = model.conf_int()          # (k, 2)
        result.add_assumption('普通最小二乘；误差项假设：独立、同方差、正态'
                              '（经典线性模型假设）')
        result.add_assumption('系数置信区间与预测区间为 t 分布理论值（95%）')
        result.set_estimate({'coef': [float(v) for v in params]}, label='回归系数 β')
        result.set_ci(None, [float(v) for v in ci[:, 0]], [float(v) for v in ci[:, 1]],
                      level=0.95, method='t 分布理论 CI（statsmodels）')
        # 预测区间：对样本内各点（或 data.x_new 若提供）
        x_new = spec.data.get('x_new')
        if x_new is not None:
            Xn = np.asarray(x_new, dtype=float)
            if Xn.ndim == 1:
                Xn = Xn.reshape(1, -1)
            Xnc = sm.add_constant(Xn, has_constant='add')
            if Xnc.shape[1] != k:
                self._reject(spec, 'x_new 列数 %d 必须等于自变量列数 %d'
                                  % (Xnc.shape[1], k - 1))
            pred = model.get_prediction(Xnc)
            pmean = pred.predicted_mean
            pci = pred.conf_int()
            ppi = pred.conf_int(obs=True)
            result.set_evidence(prediction={
                'x_new': Xn.tolist(),
                'mean': [float(v) for v in pmean],
                'ci': [[float(a), float(b)] for a, b in pci],
                'pi': [[float(a), float(b)] for a, b in ppi],
            })
            result.prediction_interval = {
                'value': [float(v) for v in pmean],
                'lower': [float(v) for v in ppi[:, 0]],
                'upper': [float(v) for v in ppi[:, 1]],
                'level': 0.95,
            }
        # 可选 Bootstrap 复验（simulation.enabled）
        boot = None
        if spec.sim_enabled:
            rng = np.random.default_rng(spec.sim_seed)
            nb = spec.sim_n
            coefs = []
            for _ in range(nb):
                idx = rng.integers(0, n, size=n)
                try:
                    m2 = sm.OLS(ym[idx], Xc[idx]).fit()
                    coefs.append(m2.params)
                except Exception:
                    continue
            if coefs:
                coefs = np.array(coefs)
                q = np.percentile(coefs, [2.5, 97.5], axis=0)
                boot = {'n': nb, 'seed': spec.sim_seed,
                        'ci': q.T.tolist()}
                result.add_assumption(
                    'Bootstrap 复验：%d 次重采样（种子 %d），系数 95%% 分位数区间'
                    % (nb, spec.sim_seed))
        # 诊断如实标注推断方法：仅理论 CI 或理论 CI + Bootstrap 复验
        method = ('statsmodels OLS（理论 t-CI）+ Bootstrap 复验（%d 次）'
                  % boot['n'] if boot else 'statsmodels OLS（理论 t-CI）')
        result.set_diag(
            r2=float(model.rsquared), r2_adj=float(model.rsquared_adj),
            f=float(model.fvalue), f_p=float(model.f_pvalue),
            aic=float(model.aic), n=n, k=k,
            mse=float(np.mean(model.resid ** 2)),
            tvalues=[float(v) for v in model.tvalues],
            pvalues=[float(v) for v in model.pvalues],
            method=method)
        result.set_evidence(
            X=Xm.tolist(), y=ym.tolist(),
            coef=[float(v) for v in params],
            ci=[[float(a), float(b)] for a, b in ci],
            residuals=[float(v) for v in model.resid],
            bootstrap=boot,
            reproduce='modeling/adapters/regression_linear.py')
        return result

    def summarize(self, result):
        d = result.diagnostics or {}
        est = result.estimate['value']
        items = [('R²', '%.4f' % d.get('r2')),
                 ('调整 R²', '%.4f' % d.get('r2_adj')),
                 ('F 检验 p', '%.4g' % d.get('f_p')),
                 ('样本量', '%d' % d.get('n')),
                 ('系数 β', ', '.join('%.4g' % v for v in est['coef']))]
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        """SVG 图元：拟合线（1 变量）或残差图。"""
        ev = result.evidence or {}
        X = ev.get('X'); y = ev.get('y'); resid = ev.get('residuals')
        if not X or not y:
            return {'kind': 'none'}
        Xa = np.asarray(X)
        if Xa.ndim == 2 and Xa.shape[1] == 1:
            xs = Xa[:, 0].tolist()
            ys = [float(v) for v in y]
            return {'kind': 'scatter_line', 'x_label': 'x', 'y_label': 'y',
                    'series': [{'label': '数据', 'xs': xs, 'ys': ys}],
                    'residuals': resid}
        if resid is not None:
            return {'kind': 'residuals', 'x_label': '拟合值', 'y_label': '残差',
                    'ys': [float(v) for v in resid]}
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        ev = result.evidence or {}
        L = []
        L.append('=' * 60)
        L.append('线性回归：%s' % result.model_name)
        L.append('=' * 60)
        L.append('样本量 n=%d，自变量 k=%d' % (d.get('n'), d.get('k') - 1))
        L.append('R² = %.6f   调整 R² = %.6f' % (d.get('r2'), d.get('r2_adj')))
        L.append('F 检验：F=%.4g，p=%.4g' % (d.get('f'), d.get('f_p')))
        L.append('系数（95%% t-CI）：')
        for i, (b, (lo, hi)) in enumerate(zip(ev.get('coef', []), ev.get('ci', []))):
            name = '截距' if i == 0 else 'β%d' % i
            L.append('  %s = %.8g   CI [%.8g, %.8g]   p=%.4g'
                     % (name, b, lo, hi, d.get('pvalues', [1] * len(ev.get('coef', [])))[i]))
        if ev.get('bootstrap'):
            b = ev['bootstrap']
            L.append('Bootstrap 复验（n=%d, seed=%d）：' % (b['n'], b['seed']))
            for i, row in enumerate(b['ci']):
                L.append('  %s: [%.8g, %.8g]' %
                         ('截距' if i == 0 else 'β%d' % i, row[0], row[1]))
        if ev.get('prediction'):
            p = ev['prediction']
            L.append('预测（x_new=%s）：均值 %.6g，95%% CI [%.6g, %.6g]，'
                     '预测区间 [%.6g, %.6g]'
                     % (p['x_new'][0], p['mean'][0], p['ci'][0][0], p['ci'][0][1],
                        p['pi'][0][0], p['pi'][0][1]))
        L.append('')
        L.append('区间说明：系数 CI 与预测区间为 t 分布理论值（假设误差正态）；'
                 'Bootstrap 区间为经验分位数。')
        return '\n'.join(L)
