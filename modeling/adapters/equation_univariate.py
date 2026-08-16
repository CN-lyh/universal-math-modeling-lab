# -*- coding: utf-8 -*-
"""equation.univariate 适配器：一元方程求根 f(x) = 0。

算法（真实求解，非模板）：
- 数值主路径：scipy.optimize.brentq（有区间）或 newton 多初值（无区间）
- 符号兜底：数值失败时尝试 sympy 闭式解
- 表达式用 sympy.sympify 解析（非 eval，安全；支持 x**2、sin、exp、pi、e）

区间语义（docs/result-semantics.md）：
- numerical_error_bound：残差 |f(x*)| 与收敛容差
- sensitivity_range：表达式中数值常量 ±1% 扰动下解的波动范围（解稳定性）
不返回统计置信区间（确定性模型，不机械重复 500 次）。
"""
import numpy as np
import scipy.optimize as opt
import sympy as sp

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import check_no_simulation


class EquationUnivariate(Adapter):
    model_type = 'equation.univariate'
    display_name = '一元方程求根'
    category = 'equation'
    status = 'implemented'
    intervals = ('numerical_error_bound', 'sensitivity_range')
    dependencies = ()
    description = ('求一元方程 f(x)=0 的根：brentq 二分 + Newton 多初值 + '
                   'sympy 符号解兜底；输出解、残差、数值误差界与参数扰动敏感性区间。')

    def _fexpr(self, spec):
        expr = spec.parameters.get('f')
        if not expr or not isinstance(expr, str):
            self._reject(spec, 'parameters.f 必须是非空表达式字符串，如 "x**2 - 2"')
        try:
            fe = sp.sympify(expr)
        except Exception as e:
            self._reject(spec, '表达式解析失败：%s' % e)
        free = fe.free_symbols
        if len(free) != 1:
            self._reject(spec, '表达式必须只含一个自由变量（当前 %d 个：%s）'
                              % (len(free), ', '.join(str(s) for s in free)))
        x = free.pop()
        fn = sp.lambdify(x, fe, modules='numpy')
        return fe, x, fn

    def validate(self, spec):
        check_no_simulation(spec)
        self._fexpr(spec)
        # 初值/区间合法性
        if 'x0' in spec.parameters:
            num_list(spec.parameters['x0'], 'x0')
        if 'bracket' in spec.parameters:
            br = num_list(spec.parameters['bracket'], 'bracket', min_len=2)
            if len(br) != 2 or br[0] >= br[1]:
                self._reject(spec, 'bracket 必须是 [a, b] 且 a < b')
        if 'tolerance' in spec.parameters:
            tol = num(spec.parameters['tolerance'], 'tolerance')
            if tol <= 0:
                self._reject(spec, 'tolerance 必须 > 0')

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '一元方程求根'
        result.add_assumption('表达式按标准数学符号解析（sympy 安全解析，非 eval）')
        result.add_assumption('数值求解容差：%g（brentq/Newton 收敛判定）'
                              % spec.parameters.get('tolerance', 1e-10))
        result.add_assumption('多初值策略：无区间时从多个初值出发求根，'
                              '检查收敛到同一解')
        fe, x, fn = self._fexpr(spec)
        tol = float(spec.parameters.get('tolerance', 1e-10))

        # ---- 数值主路径 ----
        try:
            xs, method = self._numeric(fe, x, fn, spec, tol)
        except Exception:
            xs, method = [], ''
        # ---- 符号兜底（数值失败时）----
        if not xs:
            sym = self._symbolic(fe, x)
            if sym is not None:
                xs, method = [sym], 'sympy 符号解'
        if not xs:
            return result.fail('solver',
                               '未找到根：请检查表达式是否确实有根，'
                               '或提供 bracket（如 [0, 2]）/ 合理初值 x0')

        # 主解：与目标区间偏差最小者
        best = min(xs, key=lambda v: abs(fn(float(v))))
        resid = abs(float(fn(best)))
        result.set_estimate(float(best), label='解 x*')
        result.set_neb(max(resid, tol), method=method + '（残差 |f(x*)| 与收敛容差取大者）',
                       tolerance=tol)
        # ---- 敏感性：数值常量 ±1% 扰动 ----
        try:
            lo, hi, note = self._sensitivity(fe, x, fn, spec, tol)
            result.set_sens('解 x*', lo, hi,
                            method='数值常量 ±1% 扰动',
                            note=note or '常量扰动下解的波动范围')
        except Exception as e:
            result.add_warning('敏感性区间计算失败：%s（已跳过）' % e)
        result.set_diag(
            residual=resid, method=method,
            solutions=[float(v) for v in xs],
            n_roots=len(xs),
            expression=str(fe))
        result.set_evidence(
            f='f(x) = %s' % fe, tolerance=tol,
            reproduce='求解逻辑：modeling/adapters/equation_univariate.py')
        return result

    # ---------- 数值 ----------
    def _numeric(self, fe, x, fn, spec, tol):
        bracket = spec.parameters.get('bracket')
        x0s = spec.parameters.get('x0')
        if bracket is not None:
            a, b = float(bracket[0]), float(bracket[1])
            if fn(a) * fn(b) > 0:
                self._reject(spec, 'bracket 两端函数值同号，区间内无根 '
                                   '（f(a)=%.6g, f(b)=%.6g）' % (fn(a), fn(b)))
            root = opt.brentq(fn, a, b, xtol=tol)
            return [root], 'brentq（区间二分）'
        starts = [float(v) for v in x0s] if x0s else \
            [0.0, 1.0, -1.0, 10.0, -10.0]
        roots = []
        for s0 in starts:
            try:
                r = opt.newton(fn, s0, tol=tol, maxiter=200)
            except Exception:
                continue
            if abs(fn(r)) <= max(1e-6, 100 * tol) and \
                    not any(abs(r - q) < 1e-4 for q in roots):
                roots.append(r)
        return roots, 'Newton 多初值' if roots else ''

    # ---------- 符号兜底 ----------
    def _symbolic(self, fe, x):
        if len(str(fe)) > 200:
            return None
        try:
            sol = sp.solve(fe, x)
        except Exception:
            return None
        vals = []
        for s in sol:
            try:
                v = float(s.evalf())
                vals.append(v)
            except Exception:
                continue
        return min(vals, key=abs) if vals else None

    # ---------- 敏感性：数值常量 ±1% 扰动 ----------
    def _sensitivity(self, fe, x, fn, spec, tol):
        consts = [c for c in fe.atoms(sp.Number)
                  if abs(float(c)) > 1e-12]
        if not consts:
            return None, None, '表达式中无非零数值常量'
        vals = []
        for c in consts[:8]:  # 限 8 个常量，防爆炸
            cv = float(c)
            for k in (0.99, 1.01):
                try:
                    fe2 = fe.subs(c, sp.Float(cv * k))
                    f2 = sp.lambdify(x, fe2, modules='numpy')
                    for s0 in (0.0, 1.0, -1.0):
                        try:
                            r = opt.newton(f2, s0, tol=tol, maxiter=200)
                            if abs(f2(r)) <= 1e-4:
                                vals.append(r)
                                break
                        except Exception:
                            continue
                except Exception:
                    continue
        if not vals:
            return None, None, ''
        return float(min(vals)), float(max(vals)), ''

    def summarize(self, result):
        items = [('解 x*', '%.10g' % result.estimate['value'])]
        if result.numerical_error_bound:
            neb = result.numerical_error_bound
            items.append(('残差 |f(x*)|', '%.3g' % neb['value']))
            items.append(('方法', neb['method']))
        if result.sensitivity_range:
            s = result.sensitivity_range
            items.append(('敏感性区间', '[%.6g, %.6g]' % (s['lower'], s['upper'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        """SVG 图元：f(x) 曲线 + 零点标记 + 敏感性区间竖线。"""
        d = result.diagnostics or {}
        fe = d.get('expression')
        xstar = result.estimate['value']
        if not fe:
            return {'kind': 'none'}
        try:
            f = sp.lambdify(sp.symbols('x'), sp.sympify(fe), modules='numpy')
        except Exception:
            return {'kind': 'none'}
        span = max(1.0, abs(xstar) * 0.5)
        lo, hi = xstar - span, xstar + span
        xs = np.linspace(lo, hi, 200)
        try:
            ys = np.asarray([f(float(v)) for v in xs], dtype=float)
        except Exception:
            return {'kind': 'none'}
        ys = np.nan_to_num(ys, nan=0.0, posinf=0.0, neginf=0.0)
        sens = result.sensitivity_range
        return {
            'kind': 'curve',
            'x_label': 'x', 'y_label': 'f(x)',
            'zero': float(xstar),
            'series': [{'label': 'f(x)', 'xs': xs.tolist(), 'ys': ys.tolist()}],
            'vspan': [float(sens['lower']), float(sens['upper'])] if sens else None,
        }

    def report(self, result):
        d = result.diagnostics or {}
        L = []
        L.append('=' * 60)
        L.append('一元方程求根：%s' % result.model_name)
        L.append('=' * 60)
        L.append('表达式：f(x) = %s' % d.get('expression'))
        L.append('解：x* = %.10g' % result.estimate['value'])
        if result.numerical_error_bound:
            neb = result.numerical_error_bound
            L.append('残差：|f(x*)| = %.3g（容差 %.3g）' % (neb['value'], neb['tolerance']))
        L.append('求解方法：%s' % d.get('method'))
        if result.sensitivity_range:
            s = result.sensitivity_range
            L.append('敏感性区间（常量 ±1%% 扰动）：[%.6g, %.6g]' % (s['lower'], s['upper']))
        if d.get('solutions'):
            L.append('全部根：%s' % ', '.join('%.8g' % v for v in d['solutions']))
        L.append('')
        L.append('区间说明：残差为数值误差界（非统计置信区间）；'
                 '敏感性区间为确定性参数扰动结果。')
        return '\n'.join(L)
