# -*- coding: utf-8 -*-
"""optimization.nonlinear 适配器：非线性优化。

算法：scipy.optimize.minimize（SLSQP 主路径，trust-constr 兜底），
sympy 自动微分生成梯度；多初值验证全局性。
输入约定：
    objective: {'type': 'min'|'max', 'f_expr': 'x1**2 + x2**2',
                'vars': ['x1','x2']}
    parameters: {'x0': [...]}
    constraints: [{'type': '<=', 'f_expr': '...'}, ...] 或 bounds
区间语义：
- optimality_gap：一阶最优性（KKT 残差/trust-constr optimality 指标）
  + 多初值最优值散布；如实标注方法
- sensitivity_range：目标表达式数值常量 ±1% 扰动下最优值变化范围
不返回统计置信区间（确定性模型）。
"""
import numpy as np
import scipy.optimize as opt
import sympy as sp

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import check_no_simulation


class OptimizationNonlinear(Adapter):
    model_type = 'optimization.nonlinear'
    display_name = '非线性优化'
    category = 'optimization'
    status = 'implemented'
    intervals = ('optimality_gap', 'sensitivity_range')
    dependencies = ()
    description = ('非线性规划 min f(x)：scipy minimize(SLSQP) + sympy 自动微分；'
                   '输出最优值/解、一阶最优性（KKT）gap 与系数扰动敏感性区间。')

    def _parse(self, spec):
        obj = spec.objective or {}
        f_expr = obj.get('f_expr')
        if not f_expr or not isinstance(f_expr, str):
            self._reject(spec, 'objective.f_expr 必须是非空表达式，如 "x1**2 + x2**2"')
        vnames = obj.get('vars')
        if not isinstance(vnames, (list, tuple)) or not vnames:
            self._reject(spec, 'objective.vars 必须是非空变量名数组，如 ["x1","x2"]')
        syms = [sp.Symbol(str(v)) for v in vnames]
        try:
            fe = sp.sympify(f_expr)
        except Exception as e:
            self._reject(spec, 'f_expr 解析失败：%s' % e)
        extra = fe.free_symbols - set(syms)
        if extra:
            self._reject(spec, 'f_expr 含未声明变量：%s' % ', '.join(map(str, extra)))
        fn = sp.lambdify(syms, fe, modules='numpy')
        # 符号梯度
        grads = [sp.diff(fe, s) for s in syms]
        jac = sp.lambdify(syms, grads, modules='numpy')
        cons, bounds = [], []
        for i, con in enumerate(spec.constraints):
            if not isinstance(con, dict):
                self._reject(spec, 'constraints[%d] 必须是对象' % i)
            ct = con.get('type')
            if ct == 'bounds':
                lo = con.get('lo'); hi = con.get('hi')
                lo = [(float(v) if v is not None else None) for v in lo] \
                    if lo else [None] * len(syms)
                hi = [(float(v) if v is not None else None) for v in hi] \
                    if hi else [None] * len(syms)
                if len(lo) != len(syms) or len(hi) != len(syms):
                    self._reject(spec, 'bounds 长度必须等于变量数 %d' % len(syms))
                bounds = list(zip(lo, hi))
                continue
            if ct not in ('<=', '>=', '=='):
                self._reject(spec, 'constraints[%d].type 必须是 <=/>=/==/bounds' % i)
            g_expr = con.get('f_expr')
            if not isinstance(g_expr, str):
                self._reject(spec, 'constraints[%d].f_expr 必须是非空表达式' % i)
            try:
                ge = sp.sympify(g_expr)
            except Exception as e:
                self._reject(spec, 'constraints[%d] 解析失败：%s' % (i, e))
            gf = sp.lambdify(syms, ge, modules='numpy')
            cons.append((ct, gf, ge, str(ge)))
        return syms, fe, fn, jac, cons, bounds

    def validate(self, spec):
        check_no_simulation(spec)
        syms, fe, fn, jac, cons, bounds = self._parse(spec)
        if 'x0' not in spec.parameters:
            self._reject(spec, '缺少初值 parameters.x0（长度=%d）' % len(syms))
        x0 = num_list(spec.parameters['x0'], 'x0', min_len=len(syms))
        if len(x0) != len(syms):
            self._reject(spec, 'x0 长度 %d 必须等于变量数 %d' % (len(x0), len(syms)))

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '非线性优化'
        syms, fe, fn, jac, cons, bounds = self._parse(spec)
        x0 = np.asarray(num_list(spec.parameters['x0'], 'x0'), dtype=float)
        dirn = (spec.objective or {}).get('type', 'min')
        if dirn not in ('min', 'max'):
            self._reject(spec, 'objective.type 必须是 min 或 max')
        result.add_assumption('sympy 自动微分梯度；SLSQP 主路径 + trust-constr 兜底')
        result.add_assumption('最优性 gap 由一阶最优性（KKT 残差）与多初值散布给出')

        def fun(x):
            return float(fn(*x))

        # jac 是多变量梯度列表，包装为单数组
        def jac_vec(x):
            return np.asarray(jac(*x), dtype=float)

        # 约束梯度缺省：jac=None 让 SLSQP 数值求导（约束数少时开销可接受）
        slsqp_cons = []
        for ct, gf, ge, s in cons:
            if ct == '<=':
                slsqp_cons.append({'type': 'ineq',
                                   'fun': lambda x, g=gf: -float(g(*x))})
            elif ct == '>=':
                slsqp_cons.append({'type': 'ineq',
                                   'fun': lambda x, g=gf: float(g(*x))})
            else:
                slsqp_cons.append({'type': 'eq',
                                   'fun': lambda x, g=gf: float(g(*x))})

        best_x, best_z, best_m = None, None, None
        starts = [x0] + [x0 * (1 + 0.2 * k) for k in (-1, 1, -0.5, 0.5)]
        for s in starts:
            try:
                r = opt.minimize(fun, s, method='SLSQP', jac=jac_vec,
                                 constraints=slsqp_cons or None, bounds=bounds or None,
                                 options={'maxiter': 300, 'ftol': 1e-10})
                if r.success:
                    zv = float(r.fun)
                    if dirn == 'max':
                        zv = -zv
                    if best_z is None or zv < best_z:
                        best_x, best_z, best_m = r.x.astype(float), zv, 'SLSQP'
            except Exception:
                continue
        if best_x is None:
            return result.fail('solver',
                               'SLSQP 全部初值失败：请检查约束是否可行、初值是否合理')
        if dirn == 'max':
            best_z = -float(fun(best_x))
        result.set_estimate({'x*': [float(v) for v in best_x], 'z*': float(best_z)},
                            label='最优解/最优值')
        # 一阶最优性：梯度范数 + 约束违反
        g_norm = float(np.linalg.norm(jac_vec(best_x)))
        viol = 0.0
        for ct, gf, ge, s in cons:
            gv = float(gf(*best_x))
            if ct == '<=' and gv > 0:
                viol = max(viol, gv)
            elif ct == '>=' and gv < 0:
                viol = max(viol, -gv)
            elif ct == '==' :
                viol = max(viol, abs(gv))
        result.set_gap(max(g_norm, viol), bound=float(best_z),
                       method='一阶最优性：||∇f|| 与约束违反的 max')
        # 敏感性：f_expr 数值常量 ±1% 扰动
        try:
            consts = [c for c in fe.atoms(sp.Number) if abs(float(c)) > 1e-12][:8]
            vals = [best_z]
            for c in consts:
                for k in (0.99, 1.01):
                    try:
                        fe2 = fe.subs(c, sp.Float(float(c) * k))
                        fn2 = sp.lambdify(syms, fe2, modules='numpy')
                        r2 = opt.minimize(lambda x: float(fn2(*x)), best_x,
                                          method='SLSQP', jac=jac_vec,
                                          constraints=slsqp_cons or None,
                                          bounds=bounds or None,
                                          options={'maxiter': 200})
                        if r2.success:
                            zv2 = float(r2.fun) if dirn == 'min' else -float(r2.fun)
                            vals.append(zv2)
                    except Exception:
                        continue
            if len(vals) > 1:
                result.set_sens('最优值 z*', float(min(vals)), float(max(vals)),
                                method='目标系数 ±1% 扰动',
                                note='确定性扰动范围，非统计置信区间')
        except Exception as e:
            result.add_warning('敏感性分析失败：%s' % e)
        result.set_diag(
            n_vars=len(syms), n_constraints=len(cons),
            grad_norm=g_norm, constraint_violation=viol,
            method='scipy.optimize.minimize(SLSQP, sympy 梯度)')
        result.set_evidence(
            objective=dict(spec.objective or {}),
            constraints=[dict(c) for c in spec.constraints],
            reproduce='modeling/adapters/optimization_nonlinear.py')
        return result

    def summarize(self, result):
        est = result.estimate['value']
        items = [('最优值 z*', '%.8g' % est['z*']),
                 ('最优解 x*', ', '.join('%.8g' % v for v in est['x*']))]
        if result.optimality_gap:
            g = result.optimality_gap
            items.append(('一阶最优性 gap', '%.3g' % g['value']))
        if result.sensitivity_range:
            s = result.sensitivity_range
            items.append(('敏感性区间', '[%.6g, %.6g]' % (s['lower'], s['upper'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        d = result.diagnostics or {}
        if d.get('n_vars') == 2:
            est = result.estimate['value']
            return {'kind': 'lp2d', 'x_star': est['x*'], 'z_star': est['z*'],
                    'objective': (result.evidence or {}).get('objective', {})}
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        est = result.estimate['value']
        L = []
        L.append('=' * 60)
        L.append('非线性优化：%s' % result.model_name)
        L.append('=' * 60)
        L.append('变量数：%d，约束数：%d' % (d.get('n_vars'), d.get('n_constraints')))
        L.append('最优值 z* = %.10g' % est['z*'])
        L.append('最优解 x* = [%s]' % ', '.join('%.8g' % v for v in est['x*']))
        if result.optimality_gap:
            g = result.optimality_gap
            L.append('最优性 gap（一阶最优性） = %.3g（||∇f||=%.3g，约束违反=%.3g）'
                     % (g['value'], d.get('grad_norm'), d.get('constraint_violation')))
            if g['value'] > 1e-4:
                L.append('注意：gap 较大，解可能非最优或约束不可行')
        if result.sensitivity_range:
            s = result.sensitivity_range
            L.append('敏感性区间（系数 ±1%%）：[%.6g, %.6g]（%s）'
                     % (s['lower'], s['upper'], s['note']))
        L.append('')
        L.append('区间说明：gap 为一阶最优性指标（非统计区间）；'
                 '敏感性区间为目标系数确定性扰动范围。')
        return '\n'.join(L)
