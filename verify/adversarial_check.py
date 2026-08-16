# -*- coding: utf-8 -*-
"""对抗性检查（adversarial_check.py）—— 复查发现的疑点逐项实锤/排除。

针对复查中提出的问题：
  1. 本地 verify_kernel.py 旧副本 _candidate_pairs_all 是否仍带跨盒漏边 bug
  2. parse_spec：grid 模式非 grid.entity 实体缺 count → KeyError？
  3. _threshold 平线恰好等于阈值 → 除零？
  4. parse_spec：var=phi 的 grid.values >= 1 未拒绝？
  5. parse_spec：box 缺失 → TypeError（应为友好 ValueError）？
  6. seg len > box 时剪枝 vs 全对（未覆盖的验证域）
  7. nb=1 / nb=2（cell 极大）分桶退化正确性
  8. run_solver 端到端冒烟（极小 n_mc 全目标类型）

用法：python verify/adversarial_check.py [seed]
输出：每项 [PASS]/[BUG] 结论，任何 BUG exit 1。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

import generic_kernel as gk
import verify_kernel as vk
# verify_kernel_ref.py 与本脚本同目录（verify/），Python 自动加入 sys.path
import verify_kernel_ref as vkr

PASS = 0
BUGS = []


def check(name, cond, detail=''):
    global PASS
    if cond:
        PASS += 1
        print('  [PASS] %s' % name)
    else:
        BUGS.append((name, detail))
        print('  [BUG] %s  %s' % (name, detail))


def gen_ents(ent_specs, ns, rng, box, dim):
    Pa = Qa = Ca = None
    r_seg, r_sph = [], []
    for (kind, r, ln), n in zip(ent_specs, ns):
        if kind == 'seg':
            if dim == 2:
                P, Q = vk.gen_config_2d(n, rng, box, ln, kind='seg')
            else:
                P, Q = vk.gen_config(n, rng, box, ln)
            Pa = P if Pa is None else np.vstack([Pa, P])
            Qa = Q if Qa is None else np.vstack([Qa, Q])
            r_seg += [r] * n
        else:
            if dim == 2:
                C = vk.gen_config_2d(n, rng, box, 0.0, radius=r, kind='sph')
            else:
                C = vk.gen_config_sph(n, rng, box, r)
            Ca = C if Ca is None else np.vstack([Ca, C])
            r_sph += [r] * n
    return (Pa, Qa, np.asarray(r_seg, dtype=float) if r_seg else 0.0,
            Ca, np.asarray(r_sph, dtype=float) if r_sph else 0.0)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20260816
    print('adversarial_check.py  seed=%d' % seed)

    # ---- 1. 本地副本 _candidate_pairs_all 是否带跨盒漏边（E10a 案例走旧实现）----
    print('\n[1] 本地 verify_kernel.py 副本 _candidate_pairs_all 跨盒漏边检查')
    box = 500.0
    half = box / 2.0
    rng = np.random.default_rng(7)
    Ca = np.vstack([np.array([[91.6, 155.12, -239.21]]),
                    vk.gen_config_sph(59, rng, box, 30.0)])
    pts = np.array([[101.62, 178.85, 244.1]])
    # 用旧实现 _candidate_pairs_all 分桶（覆盖判定里只留候选对 <-> 全对）
    def cov_with_cand(cand_fn, delta=1.8):
        cov = np.zeros(len(pts), dtype=bool)
        a, b = cand_fn.T
        i_sph = a
        j_pt = b - 60  # 采样点全局编号 → 检测点下标（E10a 单点 → 0）
        d = np.abs(Ca[i_sph] - pts[j_pt])
        d[:, 1] = np.minimum(d[:, 1], box - d[:, 1])
        d[:, 2] = np.minimum(d[:, 2], box - d[:, 2])
        dist = np.sqrt((d * d).sum(axis=1))
        hit = dist - 30.0 <= delta
        cov[j_pt[hit]] = True
        return cov.mean()
    # 全对：sph(60) 在前、点在后（对齐旧函数输入格式）
    # 注意：必须传 cell=2*rmax+delta=61.8 复现跨盒条件（nb=9，桶 0<->7）；
    # 用默认 spacing 会得到 cell=311.8、nb=2，不触发跨盒
    samp_all = np.vstack([Ca, pts])
    own_all = np.arange(61)  # 60 球 + 1 点
    cand_old = vk._candidate_pairs_all(samp_all, own_all, 30.0, half, 1.8,
                                       spacing=250.0, cell=61.8)
    # 关键断言：候选对必须包含 (球0, 点60)——球0 z=-239.21 与点 z=244.1
    # min-image z 差 16.69 真实覆盖，但取模后桶距 2（0<->7）超出旧偏移 ±1
    has_pair = any(c[0] == 0 and c[1] == 60 for c in cand_old.tolist())
    check('1a 旧副本分桶在 E10a 跨盒案例含 (球0,点) 候选对', has_pair,
          '旧副本漏掉跨盒对 (0,60)（候选对 %d 条，key 差 7 不在 ±1 取模偏移内）' % len(cand_old))

    # ---- 2. parse_spec：grid 模式非 grid.entity 缺 count ----
    print('\n[2] parse_spec 缺口')
    spec2 = {'dim': 3, 'box': 400.0, 'periodic': [1, 2],
             'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.25},
                          {'type': 'sph', 'r': 20.0, 'frac': 0.1}],
             'grid': {'var': 'phi', 'values': [0.2, 0.3], 'entity': 0},
             'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}}
    try:
        gk.parse_spec(spec2)
        ok = False
    except KeyError:
        ok = False
        print('  [BUG] 2a grid 模式非 grid.entity 缺 count → KeyError 崩溃')
        BUGS.append(('2a grid 模式非 grid.entity 缺 count', 'KeyError'))
    except ValueError as e:
        ok = True
    check('2a grid 模式非 grid.entity 实体缺 count → 友好 ValueError', ok)
    # 2b: phi values >= 1
    spec2b = dict(spec2)
    spec2b['grid'] = {'var': 'phi', 'values': [0.2, 1.5], 'entity': 0}
    try:
        gk.parse_spec(spec2b)
        ok = False
    except ValueError:
        ok = True
    check('2b grid.var=phi 时 values >= 1 应拒绝', ok)
    # 2c: box 缺失
    spec2c = {'dim': 3, 'entities': [{'type': 'sph', 'r': 30.0, 'count': 10}],
              'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}}
    try:
        gk.parse_spec(spec2c)
        ok = False
    except TypeError as e:
        ok = False
        print('  [BUG] 2c box 缺失 → TypeError: %r（应为 ValueError）' % e)
        BUGS.append(('2c box 缺失', 'TypeError'))
    except ValueError:
        ok = True
    check('2c box 缺失 → 友好 ValueError', ok)

    # ---- 3. _threshold 除零（平线恰好等于阈值）----
    print('\n[3] _threshold 除零防御')
    pts3 = [{'x': 0.1, 'stats': {'p_hat': 0.9}},
            {'x': 0.2, 'stats': {'p_hat': 0.9}},
            {'x': 0.3, 'stats': {'p_hat': 0.9}}]
    cfg3 = {'grid': {'var': 'phi', 'values': [0.1, 0.2, 0.3], 'entity': 0},
            'target': {'type': 'cond'}}
    try:
        thr = gk._threshold(cfg3, pts3)
        ok = True
        print('  [INFO] 3a 平线 0.9==阈值: thr=%s' % (thr,))
    except ZeroDivisionError:
        ok = False
        print('  [BUG] 3a 平线恰好等于阈值 → ZeroDivisionError')
        BUGS.append(('3a 阈值除零', 'ZeroDivisionError'))
    check('3a 平线==阈值不崩溃', ok)
    # 单调跨越正常
    pts3b = [{'x': 0.1, 'stats': {'p_hat': 0.5}}, {'x': 0.2, 'stats': {'p_hat': 0.7}}]
    try:
        thr = gk._threshold(cfg3, pts3b)
        ok = thr is None  # 未跨 0.9 → None
    except Exception:
        ok = False
    check('3b 未跨越 → None', ok)

    # ---- 4. seg len > box 剪枝 vs 全对（未覆盖域）----
    print('\n[4] seg len>box（默认 len=5000 vs box=500）剪枝 vs 全对')
    rng = np.random.default_rng(seed)
    div = 0
    for i in range(100):
        Pa, Qa, r_seg, Ca, r_sph = gen_ents([('seg', 30.0, 5000.0)], [25],
                                            rng, 500.0, 3)
        shifts = vk.make_periodic_shifts(500.0, (1, 2))
        pruned = gk.is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, 250.0, 1.8,
                                    shifts, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
        brute = gk.is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, 250.0, 1.8,
                                   shifts, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]},
                                   use_kdtree=False)
        div += (pruned != brute)
    check('4a seg len=5000>box 剪枝 vs 全对 100 次 0 分歧', div == 0, '分歧 %d' % div)

    # ---- 5. nb 退化（cell 极大 / 极小）----
    print('\n[5] 分桶退化：cell>box（nb=1）与 cell≈box/2（nb=2）')
    rng = np.random.default_rng(seed)
    div = 0
    for i in range(100):
        Ca = vk.gen_config_sph(30, rng, 500.0, 300.0)
        shifts = vk.make_periodic_shifts(500.0, (1, 2))
        pruned = gk.is_conn_generic(None, None, 0.0, Ca, 300.0, 250.0, 1.8,
                                    shifts, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
        brute = gk.is_conn_generic(None, None, 0.0, Ca, 300.0, 250.0, 1.8,
                                   shifts, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]},
                                   use_kdtree=False)
        div += (pruned != brute)
    check('5a r=300>box/2（nb=1 退化）剪枝 vs 全对 0 分歧', div == 0, '分歧 %d' % div)

    # ---- 6. run_solver 端到端冒烟（极小 n_mc 全目标）----
    print('\n[6] run_solver 端到端冒烟（n_mc=5）')
    ok = True
    for tgt in [{'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
                {'type': 'coverage', 'K': 30},
                {'type': 'cluster'}]:
        spec6 = {'name': 'smoke-%s' % tgt['type'], 'dim': 3, 'box': 400.0,
                 'periodic': [1, 2],
                 'entities': [{'type': 'sph', 'r': 30.0, 'count': 60}],
                 'target': tgt, 'mc': {'n': 5, 'seed': 1}}
        try:
            r = gk.run_solver(spec6)
            if len(r['points']) != 1 or r['points'][0]['stats']['n_mc'] != 5:
                ok = False
        except Exception as e:
            ok = False
            print('  [BUG] 6 %s 崩溃: %r' % (tgt['type'], e))
            BUGS.append(('6 %s' % tgt['type'], repr(e)))
    check('6 cond/coverage/cluster 单点冒烟', ok)
    # grid 模式冒烟
    spec6b = {'name': 'smoke-grid', 'dim': 3, 'box': 400.0, 'periodic': [1, 2],
              'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.1}],
              'grid': {'var': 'phi', 'values': [0.05, 0.1], 'entity': 0},
              'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
              'mc': {'n': 5, 'seed': 1}}
    try:
        r = gk.run_solver(spec6b)
        # phi=0.05/0.1 导通率低，大概率不跨 0.9 → threshold 可能为 None
        ok = len(r['points']) == 2
        if ok and 'threshold' in r:
            ok = 0.0 < r['threshold']['x_star'] < 1.0
    except Exception as e:
        ok = False
        print('  [BUG] 6b grid 冒烟崩溃: %r' % e)
        BUGS.append(('6b grid 冒烟', repr(e)))
    check('6b grid 模式 2 档运行正常', ok)
    # 6c: 高 phi 档跨越 0.9 → 阈值反解必须出现
    spec6c = {'name': 'smoke-thr', 'dim': 3, 'box': 400.0, 'periodic': [1, 2],
              'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.3}],
              'grid': {'var': 'phi', 'values': [0.2, 0.4], 'entity': 0},
              'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
              'mc': {'n': 10, 'seed': 1}}
    try:
        r = gk.run_solver(spec6c)
        ok = 'threshold' in r
    except Exception as e:
        ok = False
        print('  [BUG] 6c 阈值反解冒烟崩溃: %r' % e)
        BUGS.append(('6c 阈值反解', repr(e)))
    check('6c 高 phi 跨越 → 阈值反解出现', ok)

    if BUGS:
        print('\nBUG 汇总 (%d 项):' % len(BUGS))
        for name, d in BUGS:
            print('  %s  %s' % (name, d))
        sys.exit(1)
    print('\nALL CHECKS PASSED: %d 项对抗检查通过' % PASS)


if __name__ == '__main__':
    main()
