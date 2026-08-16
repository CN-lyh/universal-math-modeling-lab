# -*- coding: utf-8 -*-
"""optimization.linear 适配器：线性规划。

算法：scipy.optimize.linprog(method='highs')（HS 内点/单纯形）。
输入约定：
    objective: {'type': 'min'|'max', 'coeffs': [c1..cn]}
    constraints: [
        {'type': '<=', 'coeffs': [a1..an], 'rhs': b},
        {'type': '>=', ...}, {'type': '==', ...},
        {'type': 'bounds', 'lo': [...], 'hi': [...]}   # 可选
    ]
区间语义：
- optimality_gap：LP 强对偶——HS 返回最优状态时 gap 为 0（附状态确认）
- sensitivity_range：约束边际价格（影子价格）——对偶变量真实值
不返回统计置信区间（确定性模型）。
"""
import numpy as np
import scipy.optimize as opt

from ..registry import Adapter
from ..schema import num, num_list
from ..validation import check_no_simulation


def _parse_coeffs(obj, n, name='coeffs'):
    c = obj.get(name) if isinstance(obj, dict) else None
    if c is None:
        return None
    c = num_list(c, name)
    if len(c) != n:
        raise ValueError('%s 长度 %d 必须等于变量数 %d' % (name, len(c), n))
    return c


class OptimizationLinear(Adapter):
    model_type = 'optimization.linear'
    display_name = '线性规划'
    category = 'optimization'
    status = 'implemented'
    intervals = ('optimality_gap', 'sensitivity_range')
    dependencies = ()
    description = ('线性规划 min/max c·x，约束 A x ≤/≥/= b：'
                   'scipy linprog(highs)；输出最优值/解、最优性 gap（对偶确认）'
                   '与约束影子价格（敏感性区间）。')

    def _parse(self, spec):
        obj = spec.objective or {}
        coeffs = obj.get('coeffs')
        if not isinstance(coeffs, (list, tuple)) or not coeffs:
            self._reject(spec, 'objective.coeffs 必须是非空数值数组')
        n = len(coeffs)
        c = num_list(coeffs, 'objective.coeffs')
        dirn = obj.get('type', 'min')
        if dirn not in ('min', 'max'):
            self._reject(spec, 'objective.type 必须是 min 或 max')
        cons = spec.constraints
        if not isinstance(cons, list):
            self._reject(spec, 'constraints 必须是数组')
        A_ub, b_ub, A_eq, b_eq, bounds = [], [], [], [], None
        for i, con in enumerate(cons):
            if not isinstance(con, dict):
                self._reject(spec, 'constraints[%d] 必须是对象' % i)
            ct = con.get('type')
            if ct == 'bounds':
                lo = con.get('lo')
                hi = con.get('hi')
                lo = [float(v) for v in lo] if lo else [0.0] * n
                hi = [(float(v) if v is not None else None) for v in hi] \
                    if hi else [None] * n
                if len(lo) != n or len(hi) != n:
                    self._reject(spec, 'bounds.lo/hi 长度必须等于变量数 %d' % n)
                bounds = list(zip(lo, hi))
                continue
            if ct not in ('<=', '>=', '=='):
                self._reject(spec, 'constraints[%d].type 必须是 <=/>=/==/bounds' % i)
            a = num_list(con.get('coeffs'), 'constraints[%d].coeffs' % i)
            if len(a) != n:
                self._reject(spec, 'constraints[%d].coeffs 长度 %d ≠ 变量数 %d'
                                  % (i, len(a), n))
            b = num(con.get('rhs'), 'constraints[%d].rhs' % i)
            if ct == '<=':
                A_ub.append(a); b_ub.append(b)
            elif ct == '>=':
                A_ub.append([-x for x in a]); b_ub.append(-b)
            else:
                A_eq.append(a); b_eq.append(b)
        return n, c, dirn, A_ub, b_ub, A_eq, b_eq, bounds

    def validate(self, spec):
        check_no_simulation(spec)
        self._parse(spec)

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '线性规划'
        n, c, dirn, A_ub, b_ub, A_eq, b_eq, bounds = self._parse(spec)
        if dirn == 'max':
            c = [-v for v in c]
        result.add_assumption('线性目标与线性约束；linprog(highs) 求解')
        result.add_assumption('最优性判定：HS 求解器状态 + LP 强对偶'
                              '（成功求解即达最优，gap=0）')
        try:
            res = opt.linprog(c, A_ub=A_ub or None, b_ub=b_ub or None,
                              A_eq=A_eq or None, b_eq=b_eq or None,
                              bounds=bounds, method='highs')
        except Exception as e:
            return result.fail('solver', 'linprog 失败：%s' % e)
        if not res.success:
            return result.fail('solver', '求解状态：%s（%s）'
                               % (res.status, res.message))
        x = res.x.astype(float)
        z = res.fun
        if dirn == 'max':
            z = -z
        result.set_estimate({'x*': [float(v) for v in x], 'z*': float(z)},
                            label='最优解/最优值')
        result.set_gap(0.0, bound=float(z),
                       method='HS 求解器状态确认（LP 强对偶）')
        # 影子价格（边际价格）：hiGHS 对偶变量在 ineqlin/eqlin.marginals
        # （min 标准型问题：∂z_min/∂b = y；max 目标取负，>= 约束内部已取负）
        try:
            ineq_m = getattr(getattr(res, 'ineqlin', None), 'marginals', None)
            eq_m = getattr(getattr(res, 'eqlin', None), 'marginals', None)
            ineq_i = eq_i = 0
            shadow = {}
            for i, con in enumerate(spec.constraints):
                typ = con.get('type')
                if typ not in ('<=', '>=', '=='):
                    continue
                if typ == '==':
                    if eq_m is None or eq_i >= len(eq_m):
                        continue
                    m = float(eq_m[eq_i]); eq_i += 1
                else:
                    if ineq_m is None or ineq_i >= len(ineq_m):
                        continue
                    m = float(ineq_m[ineq_i]); ineq_i += 1
                    if typ == '>=':
                        m = -m          # 内部 -Ax ≤ -b：b 的边际取反
                if dirn == 'max':
                    m = -m              # max 目标 = -min 目标
                shadow['约束%d' % i] = m
            if shadow:
                result.set_sens('约束影子价格', shadow, shadow,
                                method='hiGHS 对偶变量（linprog ineqlin/eqlin）',
                                note='影子价格为约束右侧 b 变化 1 单位时'
                                     '目标值的变化率（敏感度）')
        except Exception as e:
            result.add_warning('影子价格计算失败：%s' % e)
        result.set_diag(
            n_vars=n, n_constraints=len(spec.constraints),
            status=res.status, iterations=int(res.nit or 0),
            method='scipy.optimize.linprog(highs)')
        result.set_evidence(
            objective=dict(spec.objective or {}),
            constraints=list(spec.constraints),
            reproduce='modeling/adapters/optimization_linear.py')
        return result

    def summarize(self, result):
        est = result.estimate['value']
        items = [('最优值 z*', '%.8g' % est['z*'])]
        items.append(('最优解 x*', ', '.join('%.8g' % v for v in est['x*'])))
        if result.optimality_gap:
            items.append(('最优性 gap', '%.4g（%s）'
                          % (result.optimality_gap['value'],
                             result.optimality_gap['method'])))
        if result.sensitivity_range:
            items.append(('影子价格', '%d 条约束' % len(result.sensitivity_range['lower'])))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        # 一维/二维解可视化：目标等高线 + 可行域（二维时）
        d = result.diagnostics or {}
        est = result.estimate['value']
        if d.get('n_vars') == 2:
            x = est['x*']
            z = est['z*']
            return {'kind': 'lp2d', 'x_star': x, 'z_star': z,
                    'objective': (result.evidence or {}).get('objective', {}),
                    'constraints': (result.evidence or {}).get('constraints', [])}
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        est = result.estimate['value']
        L = []
        L.append('=' * 60)
        L.append('线性规划：%s' % result.model_name)
        L.append('=' * 60)
        L.append('变量数：%d，约束数：%d' % (d.get('n_vars'), d.get('n_constraints')))
        L.append('最优值 z* = %.10g' % est['z*'])
        L.append('最优解 x* = [%s]' % ', '.join('%.8g' % v for v in est['x*']))
        if result.optimality_gap:
            g = result.optimality_gap
            L.append('最优性 gap = %g（%s）' % (g['value'], g['method']))
        if result.sensitivity_range:
            s = result.sensitivity_range
            L.append('影子价格（敏感性）：')
            for k, v in s['lower'].items():
                L.append('  %s = %.6g' % (k, v))
        L.append('')
        L.append('区间说明：gap=0 由 LP 强对偶与 HS 状态确认；'
                 '影子价格是 b 变化 1 单位时目标值变化率的敏感度，'
                 '两者都不是统计置信区间。')
        return '\n'.join(L)
