# -*- coding: utf-8 -*-
"""通用答题内核 0 分歧验证（compare_generic.py）。

方法论（核验优先）：泛化层必须证明「与已验证路径逐次 0 分歧」。
参考侧：
  - verify_kernel.py 本体（已与 scipy 参考版 / 独立朴素 ref 验证过 0 分歧）
  - verify_kernel_ref.py 独立朴素参考（shifts 枚举，任意周期轴通用）

测试矩阵：
  A. 回归·导通（x 带电面）：generic vs is_conn_ref —— 纯球 / 纯 seg / 混合 / 2D
  B. 回归·覆盖率（y/z 周期）：generic vs coverage_ref —— sph / seg 路径
  C. 新功能·任意周期轴导通：剪枝 vs 全对 —— periodic=(0,) / (0,1) / (0,1,2) / 混合
  D. 新功能·任意周期轴覆盖率：generic（注入 pts）vs coverage_ref
  E. 解析小案例（手算已知答案）：面接触 / min-image / y 法向导通 / x 周期导通 /
     cluster 统计 / 2D 覆盖率 / 统计层 / 阈值反解 / spec 校验
输出：'ALL PASS: 0 divergence (generic kernel)'

用法：python compare_generic.py [n_mc] [seed]  （默认 n_mc=200, seed=20260816）
"""
import importlib.util
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

import generic_kernel as gk
import verify_kernel as vk

# verify_kernel_ref.py 与本脚本同目录（verify/），Python 自动加入 sys.path
import verify_kernel_ref as vkr

PASS = 0
FAIL = []


def check(name, cond, detail=''):
    global PASS
    if cond:
        PASS += 1
        print('  [PASS] %s' % name)
    else:
        FAIL.append((name, detail))
        print('  [FAIL] %s  %s' % (name, detail))


def count_diverge(name, a, b, n):
    a = np.asarray(a); b = np.asarray(b)
    d = int(np.count_nonzero(a != b))
    check(name, d == 0, '分歧 %d/%d 次' % (d, n))
    return d


# ---------------------------------------------------------------------------
# 构型生成（与 run_solver 相同的生成路径，供逐次对比）
# ---------------------------------------------------------------------------

def gen_ents(ent_specs, ns, rng, box, dim):
    """ent_specs: [(kind, r, len)]；返回 (Pa, Qa, r_seg, Ca, r_sph)。"""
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


def ents_to_ref(Pa, Qa, r_seg, Ca, r_sph):
    seg_ends = [tuple(map(tuple, (p, q))) for p, q in zip(Pa, Qa)] if Pa is not None else []
    sph = [tuple(map(float, c)) for c in Ca] if Ca is not None else []
    rs = float(np.asarray(r_seg).max()) if Pa is not None else 0.0
    rp = float(np.asarray(r_sph).max()) if Ca is not None else 0.0
    return seg_ends, sph, rs, rp


# ---------------------------------------------------------------------------
# A. 回归·导通（x 带电面）vs is_conn_ref
# ---------------------------------------------------------------------------

def run_reg_cond(n, seed):
    print('\n[A] 回归·导通（x 带电面，generic vs 独立 ref）')
    total = 0
    cases = [
        ('纯球 3D', [('sph', 30.0, 0.0)], [80], 400.0, 3, (1, 2)),
        ('纯seg 3D', [('seg', 15.0, 200.0)], [40], 400.0, 3, (1, 2)),
        ('混合 3D', [('seg', 20.0, 250.0), ('sph', 25.0, 0.0)], [20, 20], 400.0, 3, (1, 2)),
        ('纯球 2D', [('sph', 30.0, 0.0)], [50], 300.0, 2, (1,)),
    ]
    for name, ents, ns, box, dim, per in cases:
        rng = np.random.default_rng(seed)
        div = 0
        for i in range(n):
            Pa, Qa, r_seg, Ca, r_sph = gen_ents(ents, ns, rng, box, dim)
            half = box / 2.0
            shifts = vk.make_periodic_shifts(box, per)
            mine = gk.is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, half, 1.8,
                                      shifts, per, {'A': [(0, -1)], 'B': [(0, 1)]})
            seg_ends, sph, rs, rp = ents_to_ref(Pa, Qa, r_seg, Ca, r_sph)
            ref = vkr.is_conn_ref(seg_ends, sph, rs, rp, half, 1.8, per, box)
            div += (mine != ref)
        total += div
        check('A-%s 逐次对比 %d 次' % (name, n), div == 0, '分歧 %d 次' % div)
    return total


# ---------------------------------------------------------------------------
# B. 回归·覆盖率 vs coverage_ref
# ---------------------------------------------------------------------------

def run_reg_cov(n, seed):
    print('\n[B] 回归·覆盖率（y/z 周期，generic vs 独立 ref）')
    total = 0
    for case in [('sph 路径', [('sph', 30.0, 0.0)], [60], 500.0, 3, (1, 2), 150),
                 ('seg 路径', [('seg', 20.0, 300.0)], [20], 500.0, 3, (1, 2), 100)]:
        name, ents, ns, box, dim, per, K = case
        rng = np.random.default_rng(seed)
        rng_pts = np.random.default_rng(seed + 999999)
        div = 0
        for i in range(n):
            Pa, Qa, r_seg, Ca, r_sph = gen_ents(ents, ns, rng, box, dim)
            half = box / 2.0
            shifts = vk.make_periodic_shifts(box, per)
            pts = rng_pts.uniform(-half, half, size=(K, 3))
            mine = gk.coverage_generic(Pa, Qa, r_seg, Ca, r_sph, K, None, half,
                                       1.8, shifts, per, dim, pts=pts)
            seg_ends, sph, rs, rp = ents_to_ref(Pa, Qa, r_seg, Ca, r_sph)
            ref = vkr.coverage_ref(seg_ends, sph, rs, rp,
                                   [tuple(map(float, p)) for p in pts],
                                   half, 1.8, per, box)
            div += (abs(mine - ref) > 1e-9)
        total += div
        check('B-%s 逐次对比 %d 次' % (name, n), div == 0, '分歧 %d 次' % div)
    return total


# ---------------------------------------------------------------------------
# C. 新功能·任意周期轴导通（剪枝 vs 全对）
# ---------------------------------------------------------------------------

def run_any_periodic_cond(n, seed):
    print('\n[C] 新功能·任意周期轴导通（剪枝 vs 全对枚举）')
    total = 0
    cases = [
        ('periodic=(0,)', [('sph', 30.0, 0.0)], [80], 400.0, (0,)),
        ('periodic=(0,1)', [('sph', 30.0, 0.0)], [80], 400.0, (0, 1)),
        ('periodic=(0,1,2)', [('sph', 30.0, 0.0)], [80], 400.0, (0, 1, 2)),
        ('periodic=(1,)', [('sph', 30.0, 0.0)], [80], 400.0, (1,)),
        ('periodic=(0,1,2) 混合', [('seg', 20.0, 250.0), ('sph', 25.0, 0.0)],
         [20, 20], 400.0, (0, 1, 2)),
        ('periodic=(2,) 纯seg', [('seg', 15.0, 200.0)], [40], 400.0, (2,)),
    ]
    for name, ents, ns, box, per in cases:
        rng = np.random.default_rng(seed)
        div = 0
        for i in range(n):
            Pa, Qa, r_seg, Ca, r_sph = gen_ents(ents, ns, rng, box, 3)
            half = box / 2.0
            shifts = vk.make_periodic_shifts(box, per)
            pruned = gk.is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, half, 1.8,
                                        shifts, per, {'A': [(0, -1)], 'B': [(0, 1)]})
            brute = gk.is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, half, 1.8,
                                       shifts, per, {'A': [(0, -1)], 'B': [(0, 1)]},
                                       use_kdtree=False)
            div += (pruned != brute)
        total += div
        check('C-%s 逐次对比 %d 次' % (name, n), div == 0, '分歧 %d 次' % div)
    return total


# ---------------------------------------------------------------------------
# D. 新功能·任意周期轴覆盖率（注入 pts vs 独立 ref）
# ---------------------------------------------------------------------------

def run_any_periodic_cov(n, seed):
    print('\n[D] 新功能·任意周期轴覆盖率（注入 pts vs 独立 ref）')
    total = 0
    cases = [
        ('periodic=(0,1)', [('sph', 30.0, 0.0)], [60], 500.0, 3, (0, 1)),
        ('periodic=(0,2)', [('sph', 30.0, 0.0)], [60], 500.0, 3, (0, 2)),
        ('periodic=(0,1,2)', [('sph', 30.0, 0.0)], [60], 500.0, 3, (0, 1, 2)),
        ('periodic=(0,) seg', [('seg', 20.0, 300.0)], [20], 500.0, 3, (0,)),
        ('2D periodic=(1,)', [('sph', 30.0, 0.0)], [50], 300.0, 2, (1,)),
    ]
    for name, ents, ns, box, dim, per in cases:
        rng = np.random.default_rng(seed)
        rng_pts = np.random.default_rng(seed + 999999)
        K = 150 if dim == 3 else 100
        div = 0
        for i in range(n):
            Pa, Qa, r_seg, Ca, r_sph = gen_ents(ents, ns, rng, box, dim)
            half = box / 2.0
            shifts = vk.make_periodic_shifts(box, per)
            pts = np.column_stack([rng_pts.uniform(-half, half, size=(K, 2)),
                                   np.zeros(K)]) if dim == 2 else \
                rng_pts.uniform(-half, half, size=(K, 3))
            mine = gk.coverage_generic(Pa, Qa, r_seg, Ca, r_sph, K, None, half,
                                       1.8, shifts, per, dim, pts=pts)
            seg_ends, sph, rs, rp = ents_to_ref(Pa, Qa, r_seg, Ca, r_sph)
            ref = vkr.coverage_ref(seg_ends, sph, rs, rp,
                                   [tuple(map(float, p)) for p in pts],
                                   half, 1.8, per, box)
            div += (abs(mine - ref) > 1e-9)
        total += div
        check('D-%s 逐次对比 %d 次' % (name, n), div == 0, '分歧 %d 次' % div)
    return total


# ---------------------------------------------------------------------------
# E. 解析小案例（手算已知答案）
# ---------------------------------------------------------------------------

def run_analytic():
    print('\n[E] 解析小案例（手算已知答案）')
    bad = 0

    # E1. 面接触距离 _face_dist（seg / sph × 两 side）
    Pa = np.array([[-100.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    Qa = np.array([[100.0, 0.0, 0.0], [150.0, 0.0, 0.0]])
    Ca = np.array([[-80.0, 10.0, 0.0], [95.0, -5.0, 0.0]])
    r_seg = np.array([30.0, 40.0])
    r_sph = np.array([20.0, 25.0])
    half = 200.0
    # seg0: x∈[-130,130] -> x- 面距 70, x+ 面距 70
    # seg1: x∈[-40,190]  -> x- 面距 160, x+ 面距 10
    # sph0: x∈[-100, -60]-> x- 面距 100, x+ 面距 260
    # sph1: x∈[70,120]   -> x- 面距 270, x+ 面距 80
    dL = gk._face_dist(Pa, Qa, r_seg, Ca, r_sph, half, 0, -1)
    dR = gk._face_dist(Pa, Qa, r_seg, Ca, r_sph, half, 0, 1)
    dY = gk._face_dist(Pa, Qa, r_seg, Ca, r_sph, half, 1, -1)  # y 面
    expL = np.array([70.0, 160.0, 100.0, 270.0])
    expR = np.array([70.0, 10.0, 260.0, 80.0])
    ok = np.allclose(dL, expL, atol=1e-9) and np.allclose(dR, expR, atol=1e-9)
    # y- 面：seg0 y∈[-30,30]->170；seg1 y∈[-40,40]->160；
    #       sph0 y∈[-10,30]->190；sph1 y∈[-30,20]->170
    ok = ok and np.allclose(dY, np.array([170.0, 160.0, 190.0, 170.0]), atol=1e-9)
    check('E1 面接触距离（_face_dist 4 实体 × 3 面）', ok)
    bad += 0 if ok else 1

    # E2. min-image 纯函数
    P1 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    P2 = np.array([[0.0, 29.0, 0.0], [0.0, 380.0, 0.0], [350.0, 200.0, 0.0]])
    d = gk.min_image_dists(P1, P2, (1, 2), 400.0)
    ok = (np.allclose(d[0], [0, 29, 0]) and np.allclose(d[1], [0, 20, 0])
          and np.allclose(d[2], [350, 200, 0]))
    check('E2 min-image 距离（y/z 周期：380→20 镜像；x 非周期 350）', ok)
    bad += 0 if ok else 1

    # E3. y 法向导通：5 球 y 链贴 y± 面；同构型 x 面不导通
    half = 150.0
    ys = [-120.0, -59.5, 1.0, 61.5, 120.0]
    Ca = np.array([[0.0, y, 0.0] for y in ys])
    r = 30.0
    shifts = vk.make_periodic_shifts(300.0, (1,))
    conn_y = gk.is_conn_generic(None, None, 0.0, Ca, r, half, 1.8, shifts,
                                (1,), {'A': [(1, -1)], 'B': [(1, 1)]})
    conn_x = gk.is_conn_generic(None, None, 0.0, Ca, r, half, 1.8, shifts,
                                (1,), {'A': [(0, -1)], 'B': [(0, 1)]})
    check('E3 y 法向导通链（5 球贴 y± 面，间距 60.5 链）导通=True', conn_y)
    check('E3b 同构型 x 面导通=False（球 x=0 不贴 x 面）', not conn_x)
    bad += 0 if conn_y and not conn_x else 1

    # E4. x 周期导通：两球 x 边界两侧；周期含 0 → 导通，不含 → 断开
    Ca = np.array([[-199.5, 0.0, 0.0], [199.5, 0.0, 0.0]])
    r = 30.0
    half = 200.0
    sh12 = vk.make_periodic_shifts(400.0, (1, 2))
    c_nop = gk.is_conn_generic(None, None, 0.0, Ca, r, half, 1.8, sh12,
                               (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
    sh012 = vk.make_periodic_shifts(400.0, (0, 1, 2))
    c_per = gk.is_conn_generic(None, None, 0.0, Ca, r, half, 1.8, sh012,
                               (0, 1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
    check('E4 x 周期：x 边界两球 周期含 0 → 导通', c_per)
    check('E4b x 周期：x 非周期 → 断开（表面距 339>1.8）', not c_nop)
    bad += 0 if c_per and not c_nop else 1

    # E5. cluster 统计：3 球链 + 1 孤立 → max_frac=0.75, iso=0.25
    Ca = np.array([[0.0, 0.0, 0.0], [60.5, 0.0, 0.0], [121.0, 0.0, 0.0],
                   [0.0, 150.0, 0.0]])
    r = 30.0
    half = 200.0
    shifts = vk.make_periodic_shifts(400.0, (1, 2))
    _, mf, iso = gk.is_conn_generic(None, None, 0.0, Ca, r, half, 1.8, shifts,
                                    (1, 2), {'A': [], 'B': []}, detail=True)
    ok = (abs(mf - 0.75) < 1e-12 and abs(iso - 0.25) < 1e-12)
    check('E5 cluster：3 球链+1 孤立 → max=0.75, iso=0.25', ok, 'mf=%s iso=%s' % (mf, iso))
    bad += 0 if ok else 1

    # E6. 2D 覆盖率（dim=2, y 周期）：注入 pts 断言覆盖/未覆盖
    Ca = np.array([[0.0, 0.0, 0.0]])
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 285.0, 0.0],
                    [0.0, 100.0, 0.0], [100.0, 0.0, 0.0]])
    half = 150.0
    shifts = vk.make_periodic_shifts(300.0, (1,))
    cov = gk.coverage_generic(None, None, 0.0, Ca, 30.0, 5, None, half, 1.8,
                              shifts, (1,), 2, pts=pts)
    # 期望：pt0 覆盖(0)；pt1 覆盖(30≤31.8)；pt2 覆盖(y 周期镜像 15)；pt3 未覆盖(100)；pt4 未覆盖(x)
    # → 3/5 = 0.6
    check('E6 2D 覆盖率：y 周期 285→镜像 15 覆盖，x=100 未覆盖 → 3/5',
          abs(cov - 0.6) < 1e-12, 'cov=%s' % cov)
    bad += 0 if abs(cov - 0.6) < 1e-12 else 1

    # E7. 统计层：binary Wilson / continuous 正态 CI / hist
    s = gk.summarize_binary([1] * 450 + [0] * 50, hist_bins=2)
    ok = abs(s['p_hat'] - 0.9) < 1e-12 and abs(s['n_hit'] - 450) == 0 and \
         sum(s['hist']['counts']) == 500
    # Wilson: p=0.9, n=500, z=1.96 → [0.8714, 0.9237]
    lo, hi = s['ci95']
    ok = ok and abs(lo - 0.871404) < 1e-3 and abs(hi - 0.923707) < 1e-3
    check('E7a 统计：binary p_hat/Wilson CI/直方图总数', ok, 'ci=%s' % (s['ci95'],))
    bad += 0 if ok else 1
    arr = np.linspace(0.05, 0.95, 100)
    s2 = gk.summarize_continuous(arr, hist_bins=10)
    ok = abs(s2['mean'] - 0.5) < 1e-12 and sum(s2['hist']['counts']) == 100
    check('E7b 统计：continuous 均值/直方图总数', ok)
    bad += 0 if ok else 1

    # E8. 阈值反解（线性插值跨 0.9）
    pts_cfg = [{'x': 0.2, 'stats': {'p_hat': 0.3}}, {'x': 0.3, 'stats': {'p_hat': 0.8}},
               {'x': 0.4, 'stats': {'p_hat': 0.97}}]
    cfg = {'grid': {'var': 'phi', 'values': [0.2, 0.3, 0.4], 'entity': 0},
           'target': {'type': 'cond'}}
    thr = gk._threshold(cfg, pts_cfg)
    # 0.3 到 0.4 跨 0.9：t=(0.9-0.8)/(0.97-0.8)=0.588235 → x*=0.3588235
    ok = thr is not None and abs(thr['x_star'] - 0.3588235) < 1e-6
    check('E8 阈值反解：线性插值 0.8→0.97 跨 0.9 → x*=0.3588', ok, 'thr=%s' % (thr,))
    bad += 0 if ok else 1

    # E9. spec 校验：合法 / 非法
    spec_ok = {'dim': 3, 'box': 400.0, 'periodic': [1, 2],
               'entities': [{'type': 'sph', 'r': 30.0, 'count': 100}],
               'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
               'mc': {'n': 500, 'seed': 1}}
    try:
        gk.parse_spec(spec_ok)
        ok = True
    except ValueError as e:
        ok = False
        print('  [INFO] 合法 spec 被拒: %s' % e)
    check('E9a spec 校验：合法 spec 通过', ok)
    bad += 0 if ok else 1
    for bad_spec, why in [
        ({'dim': 2, 'box': 300.0, 'periodic': [2], 'entities': [{'type': 'sph', 'r': 1, 'count': 5}],
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}}, 'dim=2 periodic 含 z'),
        ({'dim': 3, 'box': 400.0, 'periodic': [1, 2],
          'entities': [{'type': 'sph', 'r': 30.0, 'count': 100}],
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['q+']}}}, '非法面 q+'),
        ({'dim': 3, 'box': 400.0, 'periodic': [1, 2],
          'entities': [{'type': 'sph', 'r': 30.0}],
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}}, '实体缺 count/frac'),
    ]:
        try:
            gk.parse_spec(bad_spec)
            ok = False
        except ValueError:
            ok = True
        check('E9b spec 校验拒绝：%s' % why, ok)
        bad += 0 if ok else 1

    # E10. 跨盒分桶回归（历史 bug：接触 ⇒ 每维 min-image 差 ≤ cell 时，
    #       取模后周期桶距可达 2 —— 0<->nb-2 与多周期轴组合；偏移必须
    #       key 差直加 {0,±1,±2,±(nb-1),±(nb-2)} 才不漏边）
    box10 = 500.0
    half10 = box10 / 2.0
    delta10 = 1.8
    # 关键球（固定坐标，来自实测分歧构型）+ 58 个随机球填充 → 60 球使
    # n_ent+K > 60 触发分桶
    rng10 = np.random.default_rng(7)
    Ca10 = np.vstack([np.array([[91.6, 155.12, -239.21],
                                [242.71, -25.91, 94.41]]),
                      vk.gen_config_sph(58, rng10, box10, 30.0)])
    # 案例 1（y/z 周期）：球 z=-239.21 <-> 点 z=244.1，min-image z 差 16.69，
    #   z 桶 0 <-> 7（nb=9，桶距 2）
    sh10 = vk.make_periodic_shifts(box10, (1, 2))
    cov1 = gk.coverage_generic(None, None, 0.0, Ca10, 30.0, 1, None, half10,
                               delta10, sh10, (1, 2), 3,
                               pts=np.array([[101.62, 178.85, 244.1]]))
    ok = abs(cov1 - 1.0) < 1e-9
    check('E10a 跨盒覆盖（z 桶 0<->7 距 2，y/z 周期）不漏边', ok, 'cov=%s' % cov1)
    bad += 0 if ok else 1
    # 案例 2（x+y 周期组合）：球 x=242.71,y=-25.91 <-> 点 x=-246.39,y=-1.31，
    #   需偏移 (x=+7, y=-1) 组合 —— 多周期轴无向性失效场景
    sh10b = vk.make_periodic_shifts(box10, (0, 1))
    cov2 = gk.coverage_generic(None, None, 0.0, Ca10, 30.0, 1, None, half10,
                               delta10, sh10b, (0, 1), 3,
                               pts=np.array([[-246.39, -1.31, 95.08]]))
    ok = abs(cov2 - 1.0) < 1e-9
    check('E10b 跨盒覆盖（x 桶 0<->7 + y 桶 4<->3，x/y 周期组合）不漏边', ok, 'cov=%s' % cov2)
    bad += 0 if ok else 1

    # E11. 本地 verify_kernel.py 副本必须与上游同步（含跨盒修复）：
    #      副本 _candidate_pairs_all 在 E10a 案例（桶 0<->7 距 2）必须含 (球0,点) 对。
    #      显式从本地路径加载（sys.path 中 workbench 在上，直接 import 会拿到上游）。
    vk_local = _load_local('verify_kernel.py')
    samp11 = np.vstack([Ca10, np.array([[101.62, 178.85, 244.1]])])
    cand11 = vk_local._candidate_pairs_all(samp11, np.arange(61), 30.0, half10,
                                           delta10, 250.0, 61.8)
    has11 = any(int(c[0]) == 0 and int(c[1]) == 60 for c in cand11.tolist())
    check('E11 本地 verify_kernel 副本跨盒（桶 0<->7 距 2）含 (球0,点) 候选对', has11,
          '副本漏边（候选 %d 条）' % len(cand11))
    bad += 0 if has11 else 1

    # E12. spec 校验缺口（grid 模式非 grid.entity 缺 count / phi 网格值 >=1 / box 缺失）
    for bad_spec, why in [
        ({'dim': 3, 'box': 400.0, 'periodic': [1, 2],
          'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.25},
                       {'type': 'sph', 'r': 20.0, 'frac': 0.1}],
          'grid': {'var': 'phi', 'values': [0.2, 0.3], 'entity': 0},
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}},
         'grid 模式非 grid.entity 缺 count'),
        ({'dim': 3, 'box': 400.0, 'periodic': [1, 2],
          'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.25}],
          'grid': {'var': 'phi', 'values': [0.2, 1.5], 'entity': 0},
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}},
         'phi 网格值 >=1'),
        ({'dim': 3, 'entities': [{'type': 'sph', 'r': 30.0, 'count': 10}],
          'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}}},
         'box 缺失'),
    ]:
        try:
            gk.parse_spec(bad_spec)
            ok = False
        except ValueError:
            ok = True
        check('E12 spec 校验拒绝：%s' % why, ok)
        bad += 0 if ok else 1

    # E13. 阈值反解除零防御（平线恰好等于阈值 → 取档中点）
    pts13 = [{'x': 0.1, 'stats': {'p_hat': 0.9}},
             {'x': 0.2, 'stats': {'p_hat': 0.9}},
             {'x': 0.3, 'stats': {'p_hat': 0.9}}]
    cfg13 = {'grid': {'var': 'phi', 'values': [0.1, 0.2, 0.3], 'entity': 0},
             'target': {'type': 'cond'}}
    try:
        thr13 = gk._threshold(cfg13, pts13)
        ok = thr13 is not None and abs(thr13['x_star'] - 0.15) < 1e-9
    except ZeroDivisionError:
        ok = False
    check('E13 阈值反解：平线==阈值 不除零且取中点 0.15', ok, 'thr=%s' % (thr13,))
    bad += 0 if ok else 1

    # E14. seg len>box（默认 len=5000 vs box=500，端点盒外）剪枝 vs 全对
    rng14 = np.random.default_rng(20260816)
    div14 = 0
    for _ in range(100):
        Pa14, Qa14, r_seg14, Ca14, r_sph14 = gen_ents(
            [('seg', 30.0, 5000.0)], [25], rng14, 500.0, 3)
        sh14 = vk.make_periodic_shifts(500.0, (1, 2))
        p14 = gk.is_conn_generic(Pa14, Qa14, r_seg14, Ca14, r_sph14, 250.0, 1.8,
                                 sh14, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
        b14 = gk.is_conn_generic(Pa14, Qa14, r_seg14, Ca14, r_sph14, 250.0, 1.8,
                                 sh14, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]},
                                 use_kdtree=False)
        div14 += (p14 != b14)
    check('E14 seg len=5000>box 剪枝 vs 全对 100 次 0 分歧', div14 == 0,
          '分歧 %d 次' % div14)
    bad += 0 if div14 == 0 else 1

    # E15. 分桶退化：r>box/2（cell>box，nb=1）剪枝 vs 全对
    rng15 = np.random.default_rng(20260816)
    div15 = 0
    for _ in range(100):
        Ca15 = vk.gen_config_sph(30, rng15, 500.0, 300.0)
        sh15 = vk.make_periodic_shifts(500.0, (1, 2))
        p15 = gk.is_conn_generic(None, None, 0.0, Ca15, 300.0, 250.0, 1.8,
                                 sh15, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]})
        b15 = gk.is_conn_generic(None, None, 0.0, Ca15, 300.0, 250.0, 1.8,
                                 sh15, (1, 2), {'A': [(0, -1)], 'B': [(0, 1)]},
                                 use_kdtree=False)
        div15 += (p15 != b15)
    check('E15 分桶退化 r=300>box/2（nb=1）剪枝 vs 全对 100 次 0 分歧', div15 == 0,
          '分歧 %d 次' % div15)
    bad += 0 if div15 == 0 else 1

    return bad


def _load_local(fname):
    """从 math-model-runner 根目录显式加载模块（绕过 sys.path 中 workbench 优先）。"""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), fname)
    spec = importlib.util.spec_from_file_location('vk_local', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260816
    print('compare_generic.py  n_mc=%d seed=%d' % (n, seed))
    total = 0
    total += run_reg_cond(n, seed)
    total += run_reg_cov(n, seed)
    total += run_any_periodic_cond(n, seed)
    total += run_any_periodic_cov(n, seed)
    total += run_analytic()
    if FAIL:
        print('\nFAILED (%d 项):' % len(FAIL))
        for name, d in FAIL:
            print('  %s  %s' % (name, d))
        sys.exit(1)
    print('\nALL PASS: 0 divergence (generic kernel)  共 %d 个检查项' % PASS)


if __name__ == '__main__':
    main()
