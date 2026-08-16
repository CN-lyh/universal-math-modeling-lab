# -*- coding: utf-8 -*-
"""equation.nonlinear 适配器：非线性方程组 F(x) = 0。

算法：scipy.optimize.root（hybr/Powell 混合），多初值策略找多解；
数值误差界 = 残差范数；敏感性 = 初值 ±10% 扰动的解波动。

不返回统计置信区间（确定性模型）。
"""
import numpy as np
import scipy.optimize as opt
import sympy as sp

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import check_no_simulation


class EquationNonlinear(Adapter):
    model_type = 'equation.nonlinear'
    display_name = '非线性方程组'
    category = 'equation'
    status = 'implemented'
    intervals = ('numerical_error_bound', 'sensitivity_range')
    dependencies = ()
    description = ('求解非线性方程组 F(x)=0：scipy root 混合方法 + 多初值找多解；'
                   '输出解、残差范数（数值误差界）与初值扰动敏感性区间。')

    def _system(self, spec):
        F = spec.parameters.get('F')
        if not isinstance(F, (list, tuple)) or not F:
            self._reject(spec, 'parameters.F 必须是非空表达式数组，'
                              '如 ["x**2 + y**2 - 1", "x - y"]')
        exprs, fns, free_all = [], [], set()
        for i, e in enumerate(F):
            if not isinstance(e, str):
                self._reject(spec, 'parameters.F[%d] 必须是字符串' % i)
            try:
                fe = sp.sympify(e)
            except Exception as err:
                self._reject(spec, '表达式 %r 解析失败：%s' % (e, err))
            free = fe.free_symbols
            free_all |= free
            exprs.append(fe)
        if len(free_all) < 2:
            self._reject(spec, '方程组至少需要 2 个自由变量（当前 %d 个）'
                              % len(free_all))
        # 排序使变量顺序稳定
        symbols = sorted(free_all, key=str)
        fn = sp.lambdify(symbols, exprs, modules='numpy')
        return symbols, fn, [str(s) for s in symbols]

    def validate(self, spec):
        check_no_simulation(spec)
        syms, fn, names = self._system(spec)
        if 'x0' not in spec.parameters:
            self._reject(spec, '缺少参数 x0（初值数组，长度=%d，如 %s）'
                              % (len(syms), str([0.0] * len(syms))))
        x0 = num_list(spec.parameters['x0'], 'x0', min_len=len(syms))
        if len(x0) != len(syms):
            self._reject(spec, 'x0 长度 %d 必须等于变量数 %d' % (len(x0), len(syms)))

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '非线性方程组'
        result.add_assumption('方程组表达式 sympy 安全解析；求解用 scipy root（hybr）')
        result.add_assumption('多初值策略：从用户 x0 及 ±10% 扰动初值出发，'
                              '收集全部收敛解')
        syms, fn, names = self._system(spec)
        x0 = np.asarray(num_list(spec.parameters['x0'], 'x0'), dtype=float)
        tol = float(spec.parameters.get('tolerance', 1e-10))

        # lambdify 多符号 → 单数组参数包装（scipy root 协议）
        def fvec(x):
            return np.asarray(fn(*x), dtype=float)

        roots = []
        starts = [x0] + [x0 * (1 + 0.1 * k) for k in (-1, 1, -0.5, 0.5)]
        for s in starts:
            try:
                sol = opt.root(fvec, s, method='hybr', tol=tol)
                if sol.success and sol.fun is not None and \
                        np.max(np.abs(sol.fun)) <= 1e-4:
                    r = sol.x.astype(float)
                    if not any(np.max(np.abs(r - q)) < 1e-5 for q in roots):
                        roots.append(r)
            except Exception:
                continue
        if not roots:
            return result.fail('solver',
                               '求解失败：未找到收敛解。请检查方程组是否有解，'
                               '或调整初值 x0')
        best = min(roots, key=lambda r: np.max(np.abs(fn(*r))))
        resid = float(np.max(np.abs(fn(*best))))
        result.set_estimate(dict(zip(names, [float(v) for v in best])),
                            label='解 x*')
        result.set_neb(resid,
                       method='max|F(x*)| 残差范数（数值误差界）', tolerance=tol)
        # 敏感性：初值 ±10% 扰动
        try:
            vals = np.array(roots)
            lo = {n: float(np.min(vals[:, i])) for i, n in enumerate(names)}
            hi = {n: float(np.max(vals[:, i])) for i, n in enumerate(names)}
            result.set_sens(','.join(names), lo, hi,
                            method='多初值收敛解集合范围',
                            note='该范围包含多解离散性，非连续扰动区间')
        except Exception as e:
            result.add_warning('敏感性区间计算失败：%s' % e)
        result.set_diag(
            residual=resid, n_roots=len(roots),
            method='scipy.optimize.root（hybr，多初值）',
            solutions=[dict(zip(names, [float(v) for v in r])) for r in roots])
        result.set_evidence(
            system=['%s = 0' % e for e in spec.parameters['F']],
            reproduce='modeling/adapters/equation_nonlinear.py')
        return result

    def summarize(self, result):
        est = result.estimate['value']
        items = []
        for k, v in est.items():
            items.append(('%s*' % k, '%.10g' % v))
        if result.numerical_error_bound:
            neb = result.numerical_error_bound
            items.append(('残差 max|F|', '%.3g' % neb['value']))
        items.append(('找到解数', '%d' % (result.diagnostics or {}).get('n_roots', 1)))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        L = []
        L.append('=' * 60)
        L.append('非线性方程组：%s' % result.model_name)
        L.append('=' * 60)
        for e in (result.evidence or {}).get('system', []):
            L.append('  %s' % e)
        L.append('解：')
        for k, v in result.estimate['value'].items():
            L.append('  %s* = %.10g' % (k, v))
        if result.numerical_error_bound:
            neb = result.numerical_error_bound
            L.append('残差 max|F(x*)| = %.3g（数值误差界）' % neb['value'])
        L.append('方法：%s' % d.get('method'))
        L.append('区间说明：残差为数值误差界；敏感性范围为多初值收敛解集合，'
                 '可能包含多解的离散性，不等同于统计置信区间。')
        return '\n'.join(L)
