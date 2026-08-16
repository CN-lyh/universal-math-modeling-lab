# -*- coding: utf-8 -*-
"""optimization.milp 适配器：混合整数线性规划。

算法：scipy.optimize.milp（HiGHS 分支定界）。
输入约定（在 objective 中）：
    objective: {'type': 'min'|'max', 'coeffs': [...],
                'integrality': [0|1|2...]}   # 0=连续 1=整数 2=非负整数
    constraints: 同 optimization.linear
区间语义：
- optimality_gap：求解器返回的 mip_gap（分支定界相对间隙，真实值）
- sensitivity_range：不产生（MILP 无连续对偶信息；如实不报）
不返回统计置信区间（确定性模型）。
"""
import numpy as np
import scipy.optimize as opt
from scipy.optimize import LinearConstraint, Bounds

from ..registry import Adapter
from ..schema import num, num_list
from .optimization_linear import _parse_coeffs


class OptimizationMILP(Adapter):
    model_type = 'optimization.milp'
    display_name = '整数规划（MILP）'
    category = 'optimization'
    status = 'implemented'
    intervals = ('optimality_gap',)
    dependencies = ()
    description = ('混合整数线性规划：scipy milp（HiGHS 分支定界）；'
                   '输出最优值/解与求解器真实 mip_gap（最优性间隙）。')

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
        integ = obj.get('integrality')
        if integ is None:
            self._reject(spec, 'objective.integrality 必须提供'
                              '（0=连续，1=整数，2=非负整数，逐变量）')
        integ = [int(v) for v in integ]
        if len(integ) != n or any(v not in (0, 1, 2) for v in integ):
            self._reject(spec, 'objective.integrality 长度必须等于变量数，'
                              '值 ∈ {0,1,2}')
        cons = spec.constraints
        if not isinstance(cons, list):
            self._reject(spec, 'constraints 必须是数组')
        rows, lbs, ubs = [], [], []
        bounds = None
        for i, con in enumerate(cons):
            if not isinstance(con, dict):
                self._reject(spec, 'constraints[%d] 必须是对象' % i)
            ct = con.get('type')
            if ct == 'bounds':
                lo = con.get('lo')
                hi = con.get('hi')
                lo = [float(v) for v in lo] if lo else [0.0] * n
                hi = [(float(v) if v is not None else np.inf) for v in hi] \
                    if hi else [np.inf] * n
                if len(lo) != n or len(hi) != n:
                    self._reject(spec, 'bounds.lo/hi 长度必须等于变量数 %d' % n)
                bounds = Bounds(np.array(lo), np.array(hi))
                continue
            if ct not in ('<=', '>=', '=='):
                self._reject(spec, 'constraints[%d].type 必须是 <=/>=/==/bounds' % i)
            a = num_list(con.get('coeffs'), 'constraints[%d].coeffs' % i)
            if len(a) != n:
                self._reject(spec, 'constraints[%d].coeffs 长度 %d ≠ 变量数 %d'
                                  % (i, len(a), n))
            b = num(con.get('rhs'), 'constraints[%d].rhs' % i)
            if ct == '<=':
                rows.append(a); ubs.append(b); lbs.append(-np.inf)
            elif ct == '>=':
                rows.append(a); lbs.append(b); ubs.append(np.inf)
            else:
                rows.append(a); lbs.append(b); ubs.append(b)
        lincons = [LinearConstraint(np.array(rows), np.array(lbs), np.array(ubs))] \
            if rows else None
        return n, c, dirn, integ, lincons, bounds

    def validate(self, spec):
        from ..validation import check_no_simulation
        check_no_simulation(spec)
        self._parse(spec)

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or '整数规划'
        n, c, dirn, integ, lincons, bounds = self._parse(spec)
        if dirn == 'max':
            c = [-v for v in c]
        result.add_assumption('HiGHS 分支定界求解；integrality 逐变量指定')
        result.add_assumption('最优性 gap 由求解器 mip_gap 给出'
                              '（分支定界相对间隙，非统计区间）')
        try:
            res = opt.milp(np.array(c), constraints=lincons, integrality=integ,
                           bounds=bounds)
        except Exception as e:
            return result.fail('solver', 'milp 失败：%s' % e)
        if res.status != 0:
            return result.fail('solver', '求解状态：%s（%s）'
                               % (res.status, res.message))
        x = res.x.astype(float)
        z = res.fun
        if dirn == 'max':
            z = -z
        result.set_estimate({'x*': [float(v) for v in x], 'z*': float(z)},
                            label='最优解/最优值')
        result.set_gap(float(res.mip_gap or 0.0), bound=float(z),
                       method='HiGHS 分支定界 mip_gap')
        result.set_diag(
            n_vars=n, n_constraints=len(lincons[0].A) if lincons else 0,
            status=res.status, mip_gap=float(res.mip_gap or 0.0),
            method='scipy.optimize.milp（HiGHS）')
        result.set_evidence(
            objective=dict(spec.objective or {}),
            constraints=list(spec.constraints),
            reproduce='modeling/adapters/optimization_milp.py')
        return result

    def summarize(self, result):
        est = result.estimate['value']
        items = [('最优值 z*', '%.8g' % est['z*']),
                 ('最优解 x*', ', '.join('%.8g' % v for v in est['x*']))]
        if result.optimality_gap:
            g = result.optimality_gap
            items.append(('最优性 gap', '%.6g' % g['value']))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        return {'kind': 'none'}

    def report(self, result):
        d = result.diagnostics or {}
        est = result.estimate['value']
        L = []
        L.append('=' * 60)
        L.append('整数规划：%s' % result.model_name)
        L.append('=' * 60)
        L.append('变量数：%d，约束数：%d' % (d.get('n_vars'), d.get('n_constraints')))
        L.append('最优值 z* = %.10g' % est['z*'])
        L.append('最优解 x* = [%s]' % ', '.join('%.8g' % v for v in est['x*']))
        if result.optimality_gap:
            g = result.optimality_gap
            L.append('最优性 gap = %.6g（%s）' % (g['value'], g['method']))
            if g['value'] > 1e-6:
                L.append('注意：gap 非零说明分支定界在容差内终止，'
                         '解可能非全局最优')
        L.append('')
        L.append('区间说明：mip_gap 为分支定界相对间隙，'
                 '不是统计置信区间。')
        return '\n'.join(L)
