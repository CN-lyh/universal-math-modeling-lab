# -*- coding: utf-8 -*-
"""适配器通用测试：全部 12 个已实现模型的
示例求解 / ResultSpec 契约 / 可复现性 / 摘要与报告。
"""
import copy
import os
import unittest

import modeling
modeling.import_adapters()

from modeling.schema import ModelSpec, ModelSpecError
from modeling.registry import REGISTRY
from modeling.skeletons import skeleton

ROOT = os.path.dirname(os.path.abspath(__file__))


def _make(mtype):
    """按 skeleton 示例构造 ModelSpec（含结构校验）。"""
    ms = ModelSpec.from_dict(copy.deepcopy(skeleton(mtype)['example']))
    ms.validate()
    return ms


class TestAllAdapters(unittest.TestCase):
    """对每个已实现适配器做通用契约测试。"""

    IMPLEMENTED = [m['model_type'] for m in REGISTRY.capabilities()['models']
                   if m['status'] == 'implemented']

    def test_implemented_set_complete(self):
        # 任务书第一优先级 12 类全部实现
        want = {'geometry.monte_carlo', 'equation.univariate',
                'equation.nonlinear', 'ode.ivp',
                'optimization.linear', 'optimization.milp',
                'optimization.nonlinear',
                'regression.linear', 'regression.logistic',
                'statistics.inference', 'statistics.anova',
                'simulation.bootstrap'}
        self.assertEqual(set(self.IMPLEMENTED), want)

    def test_each_example_solves(self):
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ad = REGISTRY.resolve(mtype)
                ms = _make(mtype)
                ad.validate(ms)
                res = ad.solve(ms)
                self.assertEqual(res.status, 'solved',
                                 '%s 示例求解失败: %s'
                                 % (mtype, res.error or ''))
                self.assertIsNotNone(res.estimate, '%s 缺少 estimate' % mtype)

    def test_result_spec_contract(self):
        """ResultSpec 字段结构契约：estimate/diagnostics/assumptions/warnings/
        evidence 必须存在；区间字段只出现本模型声明的类型。"""
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ad = REGISTRY.resolve(mtype)
                res = ad.solve(_make(mtype))
                d = res.to_dict()
                # model_name 非空（geometry 用 parameters.name 命名，允许 ≠ question）
                self.assertTrue(d['model_name'])
                self.assertIsInstance(d['estimate'], dict)
                self.assertIsInstance(d['diagnostics'], dict)
                self.assertIsInstance(d['assumptions'], list)
                self.assertIsInstance(d['warnings'], list)
                self.assertIsInstance(d['evidence'], dict)
                self.assertIsNone(d['error'])
                # 区间类型 ⊆ 本模型声明（未声明区间一律不得出现；
                # 统计模型的理论 CI 与 simulation 无关，属正常行为）
                declared = set(ad.intervals)
                present = {k for k in ('confidence_interval',
                                       'prediction_interval',
                                       'numerical_error_bound',
                                       'sensitivity_range',
                                       'optimality_gap') if d.get(k)}
                self.assertTrue(present.issubset(declared),
                                '%s 出现未声明区间 %s（声明 %s）'
                                % (mtype, present, declared))

    def test_reproducible(self):
        """同输入两次求解结果一致（种子固定）。"""
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ad = REGISTRY.resolve(mtype)
                ms1 = _make(mtype)
                ms2 = _make(mtype)
                r1 = ad.solve(ms1).to_dict()
                r2 = ad.solve(ms2).to_dict()
                self.assertEqual(r1['estimate'], r2['estimate'],
                                 '%s 同输入结果不一致（不可复现）' % mtype)
                for k in ('confidence_interval', 'prediction_interval',
                          'numerical_error_bound', 'sensitivity_range'):
                    self.assertEqual(r1.get(k), r2.get(k),
                                     '%s 的 %s 不可复现' % (mtype, k))

    def test_summarize_and_report(self):
        """summarize 有标题与条目；report 是非空文本（含区间说明）。"""
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ad = REGISTRY.resolve(mtype)
                res = ad.solve(_make(mtype))
                sm = ad.summarize(res)
                self.assertIn('title', sm)
                self.assertIsInstance(sm.get('items'), list)
                txt = ad.report(res)
                self.assertIsInstance(txt, str)
                self.assertGreater(len(txt), 50)
                self.assertTrue('区间' in txt or '说明' in txt,
                                '%s 报告缺少区间/语义说明' % mtype)

    def test_plot_contract(self):
        """plot 返回 kind 必须在本模型允许集内。"""
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ad = REGISTRY.resolve(mtype)
                p = ad.plot(ad.solve(_make(mtype)))
                self.assertIn(p['kind'],
                              ('curve', 'scatter_line', 'residuals', 'bar_ci',
                               'hist', 'lp2d', 'geometry_engine', 'none'))

    def test_validate_rejects_garbage(self):
        """结构非法输入（variables 类型非法）必须报 ModelSpecError。
        from_dict 只构造不校验，validate() 才是结构校验入口。"""
        for mtype in self.IMPLEMENTED:
            with self.subTest(mtype=mtype):
                ms = ModelSpec.from_dict({'schema_version': '1.0',
                                          'model_type': mtype,
                                          'question': 'x',
                                          'variables': 42})  # 类型非法
                with self.assertRaises(ModelSpecError):
                    ms.validate()


if __name__ == '__main__':
    unittest.main()
