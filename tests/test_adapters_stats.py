# -*- coding: utf-8 -*-
"""统计类适配器测试：回归 / Logistic / 假设检验 / ANOVA / Bootstrap / geometry。
已知数值答案（合理性）、边界示例、非法输入、可复现性。
"""
import copy
import json
import os
import unittest

import modeling
modeling.import_adapters()

from modeling.schema import ModelSpec, ModelSpecError
from modeling.skeletons import skeleton

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')


def _fixture(name):
    with open(os.path.join(FIXTURES, name), encoding='utf-8') as f:
        return json.load(f)


def _spec(mtype, **over):
    ms = ModelSpec.from_dict(copy.deepcopy(skeleton(mtype)['example']))
    d = ms.to_dict()
    d.update(over)
    return ModelSpec.from_dict(d)


def _solver(mtype):
    from modeling.registry import REGISTRY
    return REGISTRY.resolve(mtype)


class TestRegressionLinear(unittest.TestCase):
    def test_fit_and_intervals(self):
        ms = _spec('regression.linear')
        res = _solver('regression.linear').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertGreater(d['r2'], 0.9)
        self.assertLess(d['r2_adj'], 1.0)
        # 系数 CI：下界 < 上界
        ci = res.confidence_interval
        self.assertEqual(ci['level'], 0.95)
        self.assertLess(ci['lower'][0], ci['upper'][0])
        # 预测区间：每个预测点含个体误差（预测均值位于 [下界, 上界] 内）
        pi = res.prediction_interval
        self.assertIsNotNone(pi)
        self.assertLess(pi['lower'][0], pi['value'][0])
        self.assertGreater(pi['upper'][0], pi['value'][0])

    def test_analytic_slope(self):
        # y ≈ 2x 数据：斜率接近 2
        data = _fixture('regression_data.json')
        ms = _spec('regression.linear', data=data)
        res = _solver('regression.linear').solve(ms)
        ev = res.evidence
        self.assertAlmostEqual(ev['coef'][1], 2.0, places=1)

    def test_bootstrap_mode(self):
        # simulation.enabled=True：Bootstrap 复验系数区间（n≥500）
        ms = _spec('regression.linear', simulation={
            'enabled': True, 'n': 500, 'seed': 20260816})
        res = _solver('regression.linear').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertIn('Bootstrap', d.get('method', ''))

    def test_length_mismatch(self):
        ms = _spec('regression.linear', data={'X': [[1], [2], [3]],
                                              'y': [1, 2]})
        with self.assertRaises(ModelSpecError):
            _solver('regression.linear').validate(ms)

    def test_too_few_samples(self):
        # 样本数必须 > 参数数
        ms = _spec('regression.linear', data={'X': [[1]], 'y': [1]})
        with self.assertRaises(ModelSpecError):
            _solver('regression.linear').validate(ms)


class TestRegressionLogistic(unittest.TestCase):
    def test_fit_and_or(self):
        ms = _spec('regression.logistic')
        res = _solver('regression.logistic').solve(ms)
        self.assertEqual(res.status, 'solved')
        ev = res.evidence
        # OR = exp(β) > 0
        for o in ev['or_ci']:
            self.assertGreater(o[0], 0.0)
        d = res.diagnostics or {}
        self.assertIn('pseudo_r2', d)
        self.assertIn('confusion_matrix', d)
        ci = res.confidence_interval
        self.assertLess(ci['lower'][0], ci['upper'][0])

    def test_invalid_y(self):
        ms = _spec('regression.logistic', data={
            'X': [[1], [2], [3]], 'y': [0, 1, 2]})
        with self.assertRaises(ModelSpecError):
            _solver('regression.logistic').validate(ms)

    def test_perfect_separation_warning(self):
        # 完全可分 → 必须如实报告（警告或错误信息），不得静默给出看似有效的 CI。
        # statsmodels 对分离数据 Hessian 奇异，适配器转成 error（message 含原因）。
        ms = _spec('regression.logistic', data={
            'X': [[0], [0.1], [0.2], [10], [10.1], [10.2]],
            'y': [0, 0, 0, 1, 1, 1]})
        res = _solver('regression.logistic').solve(ms)
        joined = '\n'.join(res.warnings) + (res.error or {}).get('message', '')
        self.assertTrue(('发散' in joined or '分离' in joined
                         or '可分' in joined or 'Singular' in joined),
                        '完美分离应产生警告或错误，实际：%s' % joined)

    def test_single_class_rejected(self):
        ms = _spec('regression.logistic', data={
            'X': [[1], [2], [3]], 'y': [0, 0, 0]})
        with self.assertRaises(ModelSpecError):
            _solver('regression.logistic').validate(ms)


class TestStatisticsInference(unittest.TestCase):
    def test_t_one_known(self):
        # 单样本 t：x 均值显著偏离 0
        ms = _spec('statistics.inference', parameters={'test': 't_one',
                                                       'mu': 0.0},
                   data={'x': [5.1, 5.2, 5.0, 5.3, 5.1, 5.4, 5.2]})
        res = _solver('statistics.inference').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertLess(d['p_value'], 0.01)
        self.assertTrue(d['significant'])
        ci = res.confidence_interval
        self.assertLess(ci['lower'], ci['upper'])

    def test_z_one_needs_sigma(self):
        ms = _spec('statistics.inference', parameters={'test': 'z_one',
                                                       'sigma': 0.5},
                   data={'x': [5.1, 5.2, 5.0, 5.3, 5.1, 5.4, 5.2]})
        res = _solver('statistics.inference').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertIn('z', d['test'])

    def test_chi2_indep_fixture(self):
        # 标准列联表案例：实测 χ²=15.367（fixture 注明原 14.30 为错值），
        # dof=2，p≈0.0005（显著）
        table = _fixture('chi2_table.json')['table']
        ms = _spec('statistics.inference', parameters={'test': 'chi2_indep'},
                   data={'table': table})
        res = _solver('statistics.inference').solve(ms)
        d = res.diagnostics or {}
        self.assertAlmostEqual(d['statistic'], 15.367, places=2)
        self.assertEqual(d['dof'], 2)
        self.assertLess(d['p_value'], 0.01)

    def test_chi2_goodness(self):
        # 骰子均匀性：观测与期望
        ms = _spec('statistics.inference', parameters={'test': 'chi2_goodness'},
                   data={'observed': [10, 12, 9, 11, 8, 10]})
        res = _solver('statistics.inference').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertEqual(d['dof'], 5)
        self.assertFalse(d['significant'])  # 接近均匀

    def test_invalid_test_name(self):
        ms = _spec('statistics.inference', parameters={'test': 'f_test'})
        with self.assertRaises(ModelSpecError):
            _solver('statistics.inference').validate(ms)


class TestStatisticsANOVA(unittest.TestCase):
    def test_f_and_eta2(self):
        ms = _spec('statistics.anova')
        res = _solver('statistics.anova').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        self.assertGreater(d['F'], 10)
        self.assertLess(d['p'], 0.01)
        self.assertGreater(d['eta2'], 0.5)
        self.assertLess(d['eta2'], 1.0)
        # Tukey 事后：至少一对显著
        tukey = res.evidence['tukey']
        self.assertEqual(len(tukey['pairs']), 3)
        self.assertTrue(any(tukey['reject']))

    def test_ci_half_computed(self):
        # 各组均值 CI 半宽是真实计算值（t 分布），非空实现
        ms = _spec('statistics.anova')
        res = _solver('statistics.anova').solve(ms)
        half = res.diagnostics['ci_half']
        self.assertEqual(len(half), 3)
        for h in half:
            self.assertGreater(h, 0.0)

    def test_single_observation_group(self):
        ms = _spec('statistics.anova', data={'groups': [[1, 2, 3], [5]]})
        with self.assertRaises(ModelSpecError):
            _solver('statistics.anova').validate(ms)

    def test_one_group_rejected(self):
        ms = _spec('statistics.anova', data={'groups': [[1, 2, 3]]})
        with self.assertRaises(ModelSpecError):
            _solver('statistics.anova').validate(ms)


class TestSimulationBootstrap(unittest.TestCase):
    def test_bootstrap_ci_contains_mean(self):
        ms = _spec('simulation.bootstrap')
        res = _solver('simulation.bootstrap').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        mean = res.estimate['value']['bootstrap_mean']  # 诊断无 observed 键
        ci = res.confidence_interval
        self.assertGreaterEqual(ci['upper'], mean)
        self.assertLessEqual(ci['lower'], mean)

    def test_permutation_p_range(self):
        ms = _spec('simulation.bootstrap', parameters={'mode': 'permutation'},
                   data={'x': [1, 2, 3, 4, 5], 'y': [6, 7, 8, 9, 10]})
        res = _solver('simulation.bootstrap').solve(ms)
        self.assertEqual(res.status, 'solved')
        d = res.diagnostics or {}
        p = d.get('p_value')
        if p is not None:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_n_below_500_rejected(self):
        ms = _spec('simulation.bootstrap', simulation={
            'enabled': True, 'n': 50, 'seed': 1})
        with self.assertRaises(ModelSpecError):
            _solver('simulation.bootstrap').validate(ms)

    def test_disable_simulation_rejected(self):
        # bootstrap 模型强制 simulation.enabled
        ms = _spec('simulation.bootstrap', simulation={'enabled': False,
                                                       'n': 1000,
                                                       'seed': 1})
        with self.assertRaises(ModelSpecError):
            _solver('simulation.bootstrap').validate(ms)

    def test_reproducible_same_seed(self):
        r1 = _solver('simulation.bootstrap').solve(
            _spec('simulation.bootstrap')).to_dict()
        r2 = _solver('simulation.bootstrap').solve(
            _spec('simulation.bootstrap')).to_dict()
        self.assertEqual(r1['estimate'], r2['estimate'])


class TestGeometryMonteCarlo(unittest.TestCase):
    def test_engine_not_rewritten(self):
        # 包装验证：geometry 适配器必须调用 parse_spec/run_solver（不重写）
        import generic_kernel as gk
        import web_app  # noqa: F401  确保模块可用
        ms = _spec('geometry.monte_carlo')
        res = _solver('geometry.monte_carlo').solve(ms)
        self.assertEqual(res.status, 'solved')
        er = res.evidence['engine_result']
        self.assertIn('points', er)
        self.assertIn('n_mc', er)
        self.assertGreaterEqual(er['n_mc'], 500)
        self.assertIsNotNone(res.confidence_interval)

    def test_n_below_500_rejected(self):
        ms = _spec('geometry.monte_carlo', simulation={
            'enabled': True, 'n': 100, 'seed': 20260816})
        with self.assertRaises(ModelSpecError):
            _solver('geometry.monte_carlo').validate(ms)

    def test_invalid_entity(self):
        ms = _spec('geometry.monte_carlo', parameters={
            'name': 'x', 'dim': 3, 'box': 500.0, 'periodic': [1, 2],
            'entities': [{'type': 'hexagon', 'r': 30.0, 'frac': 0.1}],
            'grid': {'var': 'phi', 'values': [0.1], 'entity': 0}})
        with self.assertRaises(ModelSpecError):
            _solver('geometry.monte_carlo').validate(ms)


if __name__ == '__main__':
    unittest.main()
