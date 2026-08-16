# -*- coding: utf-8 -*-
"""regression.logistic 适配器：Logistic 回归（二分类）。

算法：statsmodels Logit（最大似然，Fisher 评分迭代；理论标准误）。
区间语义：
- confidence_interval：系数 95% CI（z 分布理论值）+ 比值比 OR 及其 CI
- 不产生预测区间（分类模型）、不产生数值误差界/最优性 gap
输出：系数、OR、McFadden 伪 R²、分类准确率、混淆矩阵、LRT p 值。
"""
import numpy as np

from ..registry import Adapter
from ..schema import num
from ..validation import require_data


class RegressionLogistic(Adapter):
    model_type = 'regression.logistic'
    display_name = 'Logistic 回归'
    category = 'regression'
    status = 'implemented'
    intervals = ('confidence_interval',)
    dependencies = ('statsmodels',)
    description = ('二分类 Logistic 回归：statsmodels Logit（最大似然）；'
                   '输出系数与 95% 置信区间、比值比 OR、McFadden 伪 R²、'
                   '分类准确率与混淆矩阵。')

    def _data(self, spec):
        X = spec.data.get('X')
        y = spec.data.get('y')
        if X is None or y is None:
            self._reject(spec, '缺少数据：data.X（自变量矩阵）与 data.y（二值因变量 0/1）')
        Xm = np.asarray(X, dtype=float)
        ym = np.asarray([num(v, 'y') for v in y], dtype=float)
        if Xm.ndim == 1:
            Xm = Xm.reshape(-1, 1)
        if Xm.ndim != 2 or Xm.shape[0] != ym.shape[0]:
            self._reject(spec, 'X 与 y 行数不一致')
        if not np.all(np.isfinite(Xm)):
            self._reject(spec, 'X 含非有限值')
        if not np.all((ym == 0) | (ym == 1)):
            self._reject(spec, 'y 必须只含 0 和 1（二分类）')
        if len(np.unique(ym)) < 2:
            self._reject(spec, 'y 必须同时含 0 和 1（当前只有一类）')
        return Xm, ym

    def validate(self, spec):
        self._data(spec)

    def solve(self, spec):
        self.require()  # statsmodels 缺失时抛 MissingDependencyError（不静默）
        import statsmodels.api as sm
        result = self._result()
        result.model_name = spec.question or 'Logistic 回归'
        Xm, ym = self._data(spec)
        Xc = sm.add_constant(Xm)
        import warnings
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter('always')
            try:
                model = sm.Logit(ym, Xc).fit(disp=0, maxiter=200)
            except Exception as e:
                return result.fail('solver', 'Logit 拟合失败：%s'
                                   '（检查数据是否完全可分/共线）' % e)
        # statsmodels 的完美分离警告如实转成输出警告（不静默）
        sep_warn = [str(w.message) for w in wlist
                    if 'Perfect separation' in str(w.message)]
        if sep_warn:
            result.add_warning('完全分离/完美预测：%s' % sep_warn[0])
        if not model.mle_retvals.get('converged', True):
            result.add_warning('最大似然未完全收敛（iterations=%d）'
                               % model.mle_retvals.get('iterations', 0))
        params = model.params
        ci = model.conf_int()
        # 参数发散（完美分离）时 exp 会溢出：clip 后仍报警告
        if np.max(np.abs(params)) > 20:
            result.add_warning('系数绝对值 > 20：可能存在完美分离或参数发散，'
                               'CI 与 OR 不可靠')
        or_vals = np.exp(np.clip(params, -700, 700))
        or_ci = np.exp(np.clip(ci, -700, 700))
        result.add_assumption('Logistic 回归：P(y=1|x) = sigmoid(xβ)，'
                              '最大似然估计（statsmodels Logit）')
        result.add_assumption('系数置信区间为 z 分布理论值（95%）')
        result.set_estimate({'coef': [float(v) for v in params],
                             'or': [float(v) for v in or_vals]},
                            label='系数 β 与比值比 OR')
        result.set_ci(None,
                      [float(v) for v in ci[:, 0]], [float(v) for v in ci[:, 1]],
                      level=0.95, method='z 分布理论 CI（statsmodels Logit）')
        # 分类性能
        yhat = (model.predict(Xc) >= 0.5).astype(int)
        acc = float(np.mean(yhat == ym))
        cm = [[0, 0], [0, 0]]
        for a, b in zip(ym.astype(int), yhat):
            cm[int(a)][int(b)] += 1
        result.set_diag(
            pseudo_r2=float(model.prsquared), acc=acc,
            lrt_p=float(model.llr_pvalue), n=Xm.shape[0],
            k=Xm.shape[1], converged=model.mle_retvals.get('converged', True),
            confusion_matrix=cm,
            method='statsmodels Logit（最大似然）')
        result.set_evidence(
            coef=[float(v) for v in params],
            or_ci=[[float(a), float(b)] for a, b in or_ci],
            ci=[[float(a), float(b)] for a, b in ci],
            pvalues=[float(v) for v in model.pvalues],
            reproduce='modeling/adapters/regression_logistic.py')
        return result

    def summarize(self, result):
        d = result.diagnostics or {}
        est = result.estimate['value']
        items = [('伪 R²（McFadden）', '%.4f' % d.get('pseudo_r2')),
                 ('准确率', '%.4f' % d.get('acc')),
                 ('LRT p 值', '%.4g' % d.get('lrt_p')),
                 ('样本量', '%d' % d.get('n')),
                 ('OR', ', '.join('%.4g' % v for v in est['or']))]
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        ev = result.evidence or {}
        coefs = ev.get('coef')
        ci = ev.get('ci')
        if not coefs:
            return {'kind': 'none'}
        return {'kind': 'bar_ci',
                'labels': ['截距'] + ['β%d' % i for i in range(1, len(coefs))],
                'values': coefs,
                'lower': [c[0] for c in ci], 'upper': [c[1] for c in ci],
                'x_label': '系数', 'y_label': 'β（95% CI）'}

    def report(self, result):
        d = result.diagnostics or {}
        ev = result.evidence or {}
        L = []
        L.append('=' * 60)
        L.append('Logistic 回归：%s' % result.model_name)
        L.append('=' * 60)
        L.append('样本量 n=%d，自变量 k=%d' % (d.get('n'), d.get('k')))
        L.append('McFadden 伪 R² = %.6f' % d.get('pseudo_r2'))
        L.append('LRT：p = %.4g' % d.get('lrt_p'))
        L.append('分类准确率 = %.4f' % d.get('acc'))
        cm = d.get('confusion_matrix', [])
        L.append('混淆矩阵：[[TN=%d FP=%d], [FN=%d TP=%d]]'
                 % (cm[0][0], cm[0][1], cm[1][0], cm[1][1]))
        L.append('系数（95%% z-CI）与 OR：')
        for i, (b, (lo, hi), (olo, ohi), p) in enumerate(
                zip(ev.get('coef', []), ev.get('ci', []),
                    ev.get('or_ci', []), ev.get('pvalues', []))):
            name = '截距' if i == 0 else 'β%d' % i
            L.append('  %s = %.6g  CI [%.6g, %.6g]  OR %.4g [%.4g, %.4g]  p=%.4g'
                     % (name, b, lo, hi, np.exp(b), olo, ohi, p))
        L.append('')
        L.append('区间说明：系数 CI 为 z 理论区间（大样本近似），'
                 '非数值误差界。')
        return '\n'.join(L)
