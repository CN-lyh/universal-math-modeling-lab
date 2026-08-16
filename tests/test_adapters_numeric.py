# -*- coding: utf-8 -*-
"""数值类适配器测试：方程 / 方程组 / ODE / 优化。
每个模型：已知数值答案（合理性）、边界示例、非法输入。
"""
import copy
import unittest

import modeling
modeling.import_adapters()

from modeling.schema import ModelSpec, ModelSpecError
from modeling.skeletons import skeleton

EPS = 1e-4


def _spec(mtype, **over):
    ms = ModelSpec.from_dict(copy.deepcopy(skeleton(mtype)['example']))
    d = ms.to_dict()
    d.update(over)
    return ModelSpec.from_dict(d)


def _solver(mtype):
    from modeling.registry import REGISTRY
    return REGISTRY.resolve(mtype)


class TestEquationUnivariate(unittest.TestCase):
    def test_golden_sqrt2(self):
        # 黄金数验证：√2
        ms = _spec('equation.univariate')
        res = _solver('equation.univariate').solve(ms)
        self.assertEqual(res.status, 'solved')
        self.assertAlmostEqual(res.estimate['value'], 2 ** 0.5, places=5)
        neb = res.numerical_error_bound
        self.assertIsNotNone(neb)
        self.assertLess(neb['value'], 1e-6)          # 残差足够小
        self.assertIsNotNone(res.sensitivity_range)  # 参数扰动范围

    def test_quadratic_two_roots(self):
        ms = _spec('equation.univariate', parameters={
            'f': 'x**2 - 5*x + 6', 'x0': [0.0, 5.0], 'bracket': [0, 1]})
        res = _solver('equation.univariate').solve(ms)
        self.assertEqual(res.status, 'solved')
        self.assertIn(res.estimate['value'], (2.0, 3.0))
        d = res.diagnostics or {}
        self.assertGreaterEqual(d.get('n_roots', 1), 1)

    def test_symbolic_closed_form(self):
        # 无 bracket 时走牛顿/符号兜底
        ms = _spec('equation.univariate', parameters={
            'f': 'x**3 - 8', 'x0': [3.0]})
        res = _solver('equation.univariate').solve(ms)
        self.assertAlmostEqual(res.estimate['value'], 2.0, places=3)

    def test_invalid_expression(self):
        ms = _spec('equation.univariate', parameters={
            'f': 'x + 2y', 'x0': [1.0]})
        with self.assertRaises(ModelSpecError):
            _solver('equation.univariate').validate(ms)

    def test_no_real_root(self):
        # x^2 + 1 = 0 在实数域无解：不得伪装成有解
        ms = _spec('equation.univariate', parameters={
            'f': 'x**2 + 1', 'x0': [1.0], 'bracket': [0, 2]})
        res = _solver('equation.univariate').solve(ms)
        self.assertEqual(res.status, 'error')

    def test_sensitivity_is_not_ci(self):
        ms = _spec('equation.univariate')
        res = _solver('equation.univariate').solve(ms)
        self.assertIn('扰动', res.sensitivity_range['method'])
        self.assertIsNone(res.confidence_interval)  # 数值问题不产生统计 CI


class TestEquationNonlinear(unittest.TestCase):
    def test_unit_circle_intersection(self):
        # x²+y²=1 与 x=y 的交点 (1/√2, 1/√2)
        ms = _spec('equation.nonlinear')
        res = _solver('equation.nonlinear').solve(ms)
        self.assertEqual(res.status, 'solved')
        v = res.estimate['value']
        self.assertAlmostEqual(v['x'], 1 / 2 ** 0.5, places=4)
        self.assertAlmostEqual(v['y'], 1 / 2 ** 0.5, places=4)
        self.assertLess(res.numerical_error_bound['value'], 1e-6)

    def test_invalid_x0_length(self):
        ms = _spec('equation.nonlinear', parameters={
            'F': ['x**2 + y**2 - 1', 'x - y'], 'x0': [1.0]})
        with self.assertRaises(ModelSpecError):
            _solver('equation.nonlinear').validate(ms)

    def test_inconsistent_system(self):
        # x + y = 1 且 x + y = 2 矛盾（平行无解）
        ms = _spec('equation.nonlinear', parameters={
            'F': ['x + y - 1', 'x + y - 2'], 'x0': [0.5, 0.5]})
        res = _solver('equation.nonlinear').solve(ms)
        self.assertEqual(res.status, 'error')


class TestODEIVP(unittest.TestCase):
    def test_exponential_analytic(self):
        # dx/dt = p·x, p=0.3, x(0)=1 → x(10) = e^3 ≈ 20.0855
        # （带 params 才有参数 ±10% 敏感性）
        ms = _spec('ode.ivp', parameters={
            'rhs': 'p*x', 't0': 0.0, 't1': 10.0, 'x0': [1.0],
            'params': {'p': 0.3}})
        res = _solver('ode.ivp').solve(ms)
        self.assertEqual(res.status, 'solved')
        traj = res.evidence['trajectory']
        y_end = traj['y'][-1]
        if isinstance(y_end, list):
            y_end = y_end[0]
        self.assertAlmostEqual(y_end, 20.085536923187664, places=3)
        self.assertIsNotNone(res.numerical_error_bound)
        self.assertIsNotNone(res.sensitivity_range)  # 参数 ±10% 扰动
        if res.sensitivity_range:
            self.assertIn('非统计置信区间',
                          (res.sensitivity_range.get('note') or '')
                          + str(res.sensitivity_range.get('method', '')))

    def test_two_state_system(self):
        ms = _spec('ode.ivp', parameters={
            'rhs': ['-2*x1 + x2', 'x1 - 2*x2'], 't0': 0.0, 't1': 5.0,
            'x0': [1.0, 0.0]})
        res = _solver('ode.ivp').solve(ms)
        self.assertEqual(res.status, 'solved')
        traj = res.evidence['trajectory']
        self.assertEqual(len(traj['y'][0]), 2)  # 双状态

    def test_invalid_rhs(self):
        ms = _spec('ode.ivp', parameters={
            'rhs': 'x + qq', 't0': 0.0, 't1': 1.0, 'x0': [1.0]})
        with self.assertRaises(ModelSpecError):
            _solver('ode.ivp').validate(ms)


class TestOptimizationLinear(unittest.TestCase):
    def test_knapsack_style_lp(self):
        # max 3x+2y s.t. x+y≤4, x+3y≤6 → 顶点 (4,0) z=12
        ms = _spec('optimization.linear')
        res = _solver('optimization.linear').solve(ms)
        self.assertEqual(res.status, 'solved')
        v = res.estimate['value']
        self.assertEqual(v['z*'], 12.0)
        self.assertEqual(v['x*'], [4.0, 0.0])
        # LP 强对偶：gap 必须为 0
        self.assertEqual(res.optimality_gap['value'], 0.0)
        self.assertIsNotNone(res.sensitivity_range)  # 影子价格

    def test_min_2var(self):
        ms = _spec('optimization.linear', objective={
            'type': 'min', 'coeffs': [1, 1]},
            constraints=[{'type': '>=', 'coeffs': [1, 0], 'rhs': 2},
                         {'type': '>=', 'coeffs': [0, 1], 'rhs': 3},
                         {'type': 'bounds', 'lo': [0, 0], 'hi': [None, None]}])
        res = _solver('optimization.linear').solve(ms)
        v = res.estimate['value']
        self.assertEqual(v['z*'], 5.0)

    def test_missing_coeffs(self):
        ms = _spec('optimization.linear', objective={'type': 'max'})
        with self.assertRaises(ModelSpecError):
            _solver('optimization.linear').validate(ms)

    def test_infeasible(self):
        ms = _spec('optimization.linear', objective={'type': 'max',
                                                     'coeffs': [1]},
                   constraints=[{'type': '<=', 'coeffs': [1], 'rhs': 1},
                                {'type': '>=', 'coeffs': [1], 'rhs': 2},
                                {'type': 'bounds', 'lo': [0], 'hi': [None]}])
        res = _solver('optimization.linear').solve(ms)
        self.assertEqual(res.status, 'error')  # 不可行如实报


class TestOptimizationMILP(unittest.TestCase):
    def test_knapsack(self):
        # 0-1 背包：容量 50，(60,10),(100,20),(120,30) → 选 2+3 = 220
        ms = _spec('optimization.milp')
        res = _solver('optimization.milp').solve(ms)
        self.assertEqual(res.status, 'solved')
        v = res.estimate['value']
        self.assertEqual(v['z*'], 220.0)
        self.assertEqual(v['x*'], [0.0, 1.0, 1.0])
        self.assertEqual(res.optimality_gap['value'], 0.0)  # mip_gap=0
        self.assertIsNone(res.sensitivity_range)  # MILP 无敏感性（如实不报）

    def test_missing_integrality(self):
        ms = _spec('optimization.milp', objective={
            'type': 'max', 'coeffs': [60, 100, 120]})
        with self.assertRaises(ModelSpecError):
            _solver('optimization.milp').validate(ms)


class TestOptimizationNonlinear(unittest.TestCase):
    def test_origin_min(self):
        # min x1²+x2² s.t. x1²+x2²-4 ≤ 0 → 原点 z=0
        ms = _spec('optimization.nonlinear')
        res = _solver('optimization.nonlinear').solve(ms)
        self.assertEqual(res.status, 'solved')
        v = res.estimate['value']
        self.assertLess(v['z*'], 1e-8)
        self.assertLess(res.optimality_gap['value'], 1e-6)
        self.assertIsNotNone(res.sensitivity_range)

    def test_constrained_min(self):
        # min (x1-2)² + (x2-2)² s.t. x1²+x2²-4 ≤ 0 → 切点 (√2,√2)
        ms = _spec('optimization.nonlinear', objective={
            'type': 'min', 'f_expr': '(x1-2)**2 + (x2-2)**2',
            'vars': ['x1', 'x2']},
            constraints=[{'type': '<=', 'f_expr': 'x1**2 + x2**2 - 4'}])
        res = _solver('optimization.nonlinear').solve(ms)
        self.assertEqual(res.status, 'solved')
        v = res.estimate['value']
        self.assertAlmostEqual(v['x*'][0], 2 ** 0.5, places=3)
        self.assertAlmostEqual(v['x*'][1], 2 ** 0.5, places=3)

    def test_invalid_expr(self):
        ms = _spec('optimization.nonlinear', objective={
            'type': 'min', 'f_expr': 'x1**2 + x2**q', 'vars': ['x1', 'x2']})
        with self.assertRaises(ModelSpecError):
            _solver('optimization.nonlinear').validate(ms)


if __name__ == '__main__':
    unittest.main()
