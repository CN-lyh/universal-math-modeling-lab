# -*- coding: utf-8 -*-
"""geometry.monte_carlo 适配器：包装现有引擎（generic_kernel），不重写。

统一 ModelSpec → 引擎 legacy spec 映射：
    parameters.dim/box/periodic/entities/grid → 引擎字段
    target.type/faces/K → 引擎 target
    simulation.n/seed → 引擎 mc.n/seed（n 下限 500，见 validation.MIN_N_MC）

区间语义：confidence_interval（Wilson CI：二值目标；正态近似 CI：连续目标），
由引擎 stats.ci95 提供，置信水平 95%。该模型不产生数值误差界/最优性 gap。
"""
import os
import sys

from ..registry import Adapter
from ..schema import ModelSpec
from ..validation import validate_simulation, MIN_N_MC

# 引擎根目录（本文件在 modeling/adapters/ 下，上溯两级）
_ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _ENGINE_ROOT not in sys.path:
    sys.path.insert(0, _ENGINE_ROOT)

import generic_kernel as gk  # noqa: E402  现有引擎，接口 parse_spec/run_solver
import report as report_mod  # noqa: E402  现有报告器

# 引擎支持的 target 类型 → 前端展示名
_TARGET_NAMES = {'cond': '导通概率', 'coverage': '覆盖率', 'cluster': '连通簇统计'}
_ENTITY_NAMES = {'sph': '球体', 'seg': '圆柱/纤维'}


class GeometryMonteCarlo(Adapter):
    model_type = 'geometry.monte_carlo'
    display_name = '几何随机模拟（蒙特卡洛）'
    category = 'geometry'
    status = 'implemented'
    intervals = ('confidence_interval',)
    dependencies = ()
    description = ('在盒子空间内随机放置球/圆柱实体，蒙特卡洛模拟估计导通概率、'
                   '覆盖率或连通簇统计；二值目标用 Wilson 95% 置信区间，'
                   '连续目标用正态近似 95% 置信区间。')

    def validate(self, spec):
        # 统一 ModelSpec → 引擎 legacy spec（引擎 parse_spec 做全部校验）
        self._to_engine_spec(spec)

    def solve(self, spec):
        result = self._result()
        result.model_name = spec.parameters.get('name', '几何随机模拟')
        result.add_assumption('实体在盒子内均匀随机放置，允许周期边界折叠')
        result.add_assumption('接触判定：表面间距 ≤ delta 视为接触')
        result.add_assumption('每档蒙特卡洛次数 %d，种子 %d，同种子可复现'
                              % (spec.sim_n, spec.sim_seed))
        result.add_assumption('置信区间：二值目标 Wilson 95% CI；连续目标正态近似 95% CI')
        engine_spec = self._to_engine_spec(spec)
        try:
            engine_result = gk.run_solver(engine_spec)
        except Exception as e:  # 引擎错误转成统一错误
            return result.fail('solver', '引擎求解失败：%s' % e)
        # 统一输出：估计值与 CI（多档时取主档=首档，逐档明细在 evidence）
        points = engine_result['points']
        stats = points[0]['stats']
        val = stats['p_hat'] if stats['kind'] == 'binary' else stats['mean']
        multi = bool(engine_result.get('grid')) and len(points) > 1
        result.set_estimate(val, label='主档估计（共 %d 档）' % len(points)
                            if multi else '目标估计')
        if stats.get('ci95'):
            ci = stats['ci95']
            method = 'Wilson' if stats['kind'] == 'binary' else '正态近似'
            result.set_ci(val, ci[0], ci[1], level=0.95, method=method)
        thr = engine_result.get('threshold')
        if thr:
            result.set_estimate(thr['x_star'], label='阈值反解 %s' % thr['x_name'])
            result.add_assumption(
                '阈值反解：%s 使目标达到 %.3f 的临界值' % (thr['x_name'], thr['target']))
        result.set_diag(
            dim=engine_result['dim'], box=engine_result['box'],
            n_mc=engine_result['n_mc'], seed=engine_result['seed'],
            target=_TARGET_NAMES.get(engine_result['target']['type'],
                                     engine_result['target']['type']))
        result.set_evidence(
            engine_result=engine_result,
            engine_file='generic_kernel.py',
            reproduce='python run_problem.py problem.json -o output/')
        return result

    def summarize(self, result):
        """答案卡片数据（9 项）。"""
        r = result.evidence['engine_result']
        points = r['points']
        first = points[0]
        st = first['stats']
        est = st['p_hat'] if st['kind'] == 'binary' else st['mean']
        target = _TARGET_NAMES.get(r['target']['type'], r['target']['type'])
        grid = r.get('grid')
        card = [
            ('目标类型', target),
            ('参数档位', ('%d 档' % len(points)) if grid and len(points) > 1 else '单次实验'),
            ('MC 次数', '%d' % r['n_mc']),
            ('估计值', '%.4f' % est),
        ]
        if st.get('ci95'):
            card.append(('95%% CI', '[%.4f, %.4f]' % (st['ci95'][0], st['ci95'][1])))
        if st['kind'] == 'binary':
            card.append(('命中次数', '%d/%d' % (st['n_hit'], st['n_mc'])))
        if r.get('threshold'):
            thr = r['threshold']
            card.append(('阈值反解 %s' % thr['x_name'], '%.6f' % thr['x_star']))
        if r.get('seed'):
            card.append(('种子', '%d' % r['seed']))
        card.append(('复现命令', 'python run_problem.py problem.json -o output/'))
        return {'title': r['name'], 'items': card}

    def diagnostics(self, result):
        r = result.evidence['engine_result']
        return {
            'dim': r['dim'], 'box': r['box'], 'n_mc': r['n_mc'],
            'seed': r['seed'], 'points': len(r['points']),
            'grid_var': r['grid']['var'] if r.get('grid') else None,
        }

    def plot(self, result):
        # 前端复用成熟 drawCurve（SVG 曲线+CI 误差线+threshold 线+x* 竖线）
        return {'kind': 'geometry_engine'}

    def report(self, result):
        r = result.evidence['engine_result']
        return report_mod.render_text(r)

    # ---------- 映射 ----------
    def _to_engine_spec(self, spec):
        p = spec.parameters
        tgt = spec.target or {}
        engine = {
            'name': spec.parameters.get('name') or spec.question[:40] or '几何随机模拟',
            'dim': p.get('dim'),
            'box': p.get('box'),
        }
        if 'periodic' in p:
            engine['periodic'] = p['periodic']
        ents = p.get('entities')
        if not isinstance(ents, (list, tuple)) or not ents:
            self._reject(spec, 'parameters.entities 必须是非空数组'
                              '（如 [{"type":"sph","r":30,"count":50}]）')
        engine['entities'] = ents
        tt = tgt.get('type')
        if tt == 'cond':
            faces = tgt.get('faces')
            if not faces or 'A' not in faces or 'B' not in faces:
                self._reject(spec, 'target.faces 必须包含 A 和 B（如 '
                                   '{"A":["x-"],"B":["x+"]}）')
            engine['target'] = {'type': 'cond', 'faces': faces}
        elif tt == 'coverage':
            engine['target'] = {'type': 'coverage', 'K': tgt.get('K')}
        elif tt == 'cluster':
            engine['target'] = {'type': 'cluster'}
        else:
            self._reject(spec, 'target.type 必须是 cond/coverage/cluster 之一')
        if 'grid' in p:
            engine['grid'] = p['grid']
        if 'grid' in tgt and 'grid' not in p:
            engine['grid'] = tgt['grid']
        # simulation → mc（n 下限 500；未启用时给默认 500，与引擎一致）
        if spec.sim_enabled:
            n, seed = validate_simulation(spec.simulation)
        else:
            n, seed = MIN_N_MC, (spec.sim_seed or 20260816)
        engine['mc'] = {'n': n, 'seed': seed}
        # 引擎校验（parse_spec 返回内部 cfg；不幂等，仅用于校验+取默认值）
        try:
            cfg = gk.parse_spec(engine)
        except Exception as e:
            self._reject(spec, '引擎校验失败：%s' % e)
        # 回填规范化后的 mc（引擎可能补默认）
        engine['mc'] = {'n': cfg['n_mc'], 'seed': cfg['seed']}
        return engine
