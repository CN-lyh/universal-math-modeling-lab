# -*- coding: utf-8 -*-
"""ode.ivp 适配器：常微分方程初值问题。

算法：scipy.integrate.solve_ivp（RK45，自适应步长，rtol/atol 控制局部误差）。
区间语义：
- numerical_error_bound：求解器容差（RK45 局部截断误差控制），另附步长统计
- sensitivity_range：参数 ±10% 扰动下终点解的变化范围（参数不确定性传播，
  明确标注「非统计置信区间」）
- 不产生统计置信区间（确定性模型）
"""
import numpy as np
import scipy.integrate as si
import sympy as sp

from ..registry import Adapter
from ..schema import num
from ..validation import check_no_simulation


class OdeIVP(Adapter):
    model_type = 'ode.ivp'
    display_name = '常微分方程初值问题'
    category = 'ode'
    status = 'implemented'
    intervals = ('numerical_error_bound', 'sensitivity_range')
    dependencies = ()
    description = ('数值求解 ODE 初值问题 dx/dt = f(t,x)：solve_ivp(RK45) 自适应步长；'
                   '输出终点解、数值容差与参数 ±10% 扰动敏感性区间。')

    def _rhs(self, spec):
        rhs = spec.parameters.get('rhs')
        if isinstance(rhs, str):
            rhs = [rhs]
        if not isinstance(rhs, (list, tuple)) or not rhs:
            self._reject(spec, 'parameters.rhs 必须是非空表达式（字符串或数组），'
                              '如 "x"（dx/dt=x）或 ["y", "z"]')
        t = sp.Symbol('t')
        xs = []
        params = spec.parameters.get('params', {}) or {}
        n = len(rhs)
        # 变量符号：一元用 x，多元用 x1..xn（表达式自由符号推断）
        exprs = []
        for e in rhs:
            try:
                fe = sp.sympify(e)
            except Exception as err:
                self._reject(spec, 'rhs 表达式 %r 解析失败：%s' % (e, err))
            exprs.append(fe)
        free = set().union(*[e.free_symbols for e in exprs])
        free -= {t}
        # 参数替换
        for pname, pval in params.items():
            ps = sp.Symbol(str(pname))
            if ps in free:
                exprs = [e.subs(ps, sp.Float(pval)) for e in exprs]
                free.discard(ps)
        xs = sorted(free, key=str)
        nv = len(xs)
        if nv == 0:
            # 无自由变量：常值右侧（如 "1"）
            xs = [sp.Symbol('x1')]
            nv = 1
        if len(exprs) != nv:
            self._reject(spec, '右侧 %d 个方程与 %d 个变量不匹配'
                              % (len(exprs), nv))
        if nv == 1 and any(s.name.startswith('x') and s.name != 'x' for s in xs):
            xs = [sp.Symbol('x')]
        fn = sp.lambdify([t] + xs, exprs, modules='numpy')

        def fun(tv, yv):
            args = [float(tv)] + [float(v) for v in yv]
            out = np.asarray(fn(*args), dtype=float)
            return np.atleast_1d(out)

        return fun, nv

    def validate(self, spec):
        check_no_simulation(spec)
        fun, nv = self._rhs(spec)
        t0 = num(spec.parameters.get('t0', 0.0), 't0')
        t1 = num(spec.parameters.get('t1'), 't1')
        if t1 <= t0:
            self._reject(spec, 't1 必须大于 t0')
        x0 = spec.parameters.get('x0')
        if x0 is None:
            self._reject(spec, '缺少初值 x0')
        x0 = x0 if isinstance(x0, (list, tuple)) else [x0]
        if len(x0) != nv:
            self._reject(spec, 'x0 长度 %d 必须等于方程数 %d' % (len(x0), nv))
        for v in x0:
            num(v, 'x0')

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.question or 'ODE 初值问题'
        fun, nv = self._rhs(spec)
        t0 = float(spec.parameters.get('t0', 0.0))
        t1 = float(spec.parameters['t1'])
        x0v = spec.parameters['x0']
        x0 = np.array(x0v if isinstance(x0v, (list, tuple)) else [x0v], dtype=float)
        rtol = float(spec.parameters.get('rtol', 1e-6))
        atol = float(spec.parameters.get('atol', 1e-9))
        result.add_assumption('RK45 自适应步长，rtol=%.1e, atol=%.1e（局部误差控制）'
                              % (rtol, atol))
        t_eval = np.linspace(t0, t1, 400)
        try:
            sol = si.solve_ivp(fun, (t0, t1), x0, method='RK45',
                               rtol=rtol, atol=atol, t_eval=t_eval)
        except Exception as e:
            return result.fail('solver', 'solve_ivp 失败：%s' % e)
        if not sol.success:
            return result.fail('solver', '求解失败：%s' % sol.message)
        y_end = sol.y[:, -1]
        result.set_estimate([float(v) for v in y_end],
                            label='t=%.4g 处解' % t1)
        result.set_neb(max(rtol, atol),
                       method='RK45 局部截断误差容差 max(rtol, atol)',
                       tolerance=rtol)
        # ---- 参数扰动敏感性：params 各参数 ±10% ----
        params = spec.parameters.get('params', {}) or {}
        sens_note = []
        if params:
            base = y_end
            lo, hi = base.copy(), base.copy()
            for pname, pval in params.items():
                try:
                    spec2 = self._clone_with_param(spec, pname, float(pval) * 0.9)
                    sol_lo = self._solve_param(spec2)
                    spec3 = self._clone_with_param(spec, pname, float(pval) * 1.1)
                    sol_hi = self._solve_param(spec3)
                except Exception:
                    continue
                if sol_lo is not None and sol_hi is not None:
                    for i in range(nv):
                        lo[i] = min(lo[i], sol_lo[i], sol_hi[i])
                        hi[i] = max(hi[i], sol_lo[i], sol_hi[i])
                    sens_note.append('p(%s)±10%%' % pname)
            if sens_note:
                result.set_sens(
                    '终点解 y(t1)', [float(v) for v in lo], [float(v) for v in hi],
                    method='参数 ±10% 扰动传播',
                    note='扰动参数：%s；非统计置信区间，为确定性传播范围'
                         % '、'.join(sens_note))
        else:
            result.add_warning('未提供 parameters.params，跳过参数敏感性分析')
        result.set_diag(
            n_equations=nv, t0=t0, t1=t1, rtol=rtol, atol=atol,
            n_eval=len(sol.t), y_end=[float(v) for v in y_end],
            method='solve_ivp(RK45)')
        result.set_evidence(
            trajectory={'t': [float(v) for v in sol.t],
                        'y': sol.y.T.tolist()},
            reproduce='modeling/adapters/ode_ivp.py')
        return result

    def _clone_with_param(self, spec, pname, pval):
        """复制 spec 并替换单个参数值（供敏感性扫描）。"""
        import copy
        s2 = copy.deepcopy(spec)
        params = dict(s2.parameters.get('params', {}) or {})
        params[pname] = pval
        s2.parameters['params'] = params
        return s2

    def _solve_param(self, spec):
        """敏感性扫描用轻量求解：返回终点解数组或 None。"""
        try:
            fun, nv = self._rhs(spec)
            t0 = float(spec.parameters.get('t0', 0.0))
            t1 = float(spec.parameters['t1'])
            x0v = spec.parameters['x0']
            x0 = np.array(x0v if isinstance(x0v, (list, tuple)) else [x0v],
                          dtype=float)
            sol = si.solve_ivp(fun, (t0, t1), x0, method='RK45',
                               rtol=1e-5, atol=1e-8, t_eval=np.linspace(t0, t1, 20))
            if sol.success:
                return sol.y[:, -1]
        except Exception:
            return None

    def summarize(self, result):
        est = result.estimate['value']
        items = []
        if isinstance(est, list) and len(est) > 1:
            for i, v in enumerate(est):
                items.append(('y%d(t1)' % (i + 1), '%.6g' % v))
        else:
            v = est[0] if isinstance(est, list) else est
            items.append(('y(t1)', '%.6g' % v))
        if result.numerical_error_bound:
            items.append(('数值容差', '%.1e' % result.numerical_error_bound['value']))
        if result.sensitivity_range:
            s = result.sensitivity_range
            lo, hi = s['lower'], s['upper']
            fmt = lambda a: ('%.6g' % a[0]) if isinstance(a, list) else ('%.6g' % a)
            items.append(('敏感性区间', '[%s, %s]' % (fmt(lo), fmt(hi))))
        return {'title': result.model_name, 'items': items}

    def diagnostics(self, result):
        return result.diagnostics or {}

    def plot(self, result):
        """SVG 图元：y(t) 轨迹曲线（多元多序列）。"""
        ev = result.evidence or {}
        traj = ev.get('trajectory')
        if not traj:
            return {'kind': 'none'}
        series = []
        ys = traj['y']
        if ys and isinstance(ys[0], list):
            for i in range(len(ys[0])):
                series.append({'label': 'y%d(t)' % (i + 1),
                               'xs': traj['t'],
                               'ys': [row[i] for row in ys]})
        else:
            series.append({'label': 'y(t)', 'xs': traj['t'], 'ys': ys})
        return {'kind': 'curve', 'x_label': 't', 'y_label': 'y(t)',
                'series': series}

    def report(self, result):
        d = result.diagnostics or {}
        L = []
        L.append('=' * 60)
        L.append('ODE 初值问题：%s' % result.model_name)
        L.append('=' * 60)
        L.append('方程数：%d，区间 [%.4g, %.4g]' % (d.get('n_equations'),
                                                 d.get('t0'), d.get('t1')))
        L.append('终点解 y(t1) = %s' % ', '.join('%.8g' % v for v in d.get('y_end', [])))
        if result.numerical_error_bound:
            L.append('数值误差界：RK45 容差 %.1e（局部截断误差控制）'
                     % result.numerical_error_bound['value'])
        if result.sensitivity_range:
            s = result.sensitivity_range
            lo, hi = s['lower'], s['upper']
            fmt = lambda a: ', '.join('%.6g' % v for v in a) if isinstance(a, list) else '%.6g' % a
            L.append('敏感性区间（%s）：[%s, %s]'
                     % (s['note'], fmt(lo), fmt(hi)))
        L.append('求值点数：%d' % d.get('n_eval'))
        L.append('')
        L.append('区间说明：数值误差界为求解器容差；敏感性区间为参数 ±10% '
                 '确定性扰动传播结果，不等同于统计置信区间。')
        return '\n'.join(L)
