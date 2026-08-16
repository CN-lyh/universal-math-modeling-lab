# -*- coding: utf-8 -*-
"""独立朴素参考实现：verify_kernel（numpy 向量化内核）的对照参考侧。

方法论要求（核验优先）：不读对方代码、不共享实现地独立写数学，
本文件与 verify_kernel.py 无任何代码共享（各自写距离公式、各自写
周期平移、各自写并查集），用于新路径（球/混合/覆盖率）的 0 分歧对比。

实现风格：纯 Python 循环 + 全对枚举（无剪枝、无向量化）。
性能远差于 verify_kernel，仅用于验证（几百次构型的对比）。

接口对齐 verify_kernel：
  is_conn_ref(seg_ends, sph_centers, r_seg, r_sph, half, delta, periodic, box)
      -> bool  （实体 = 线段轴±半径 / 球心±半径；接触 = 表面距<=delta 周期 min-image；
                导通 = 左带电面 <-> 右带电面并查集连通）
  coverage_ref(seg_ends, sph_centers, r_seg, r_sph, pts, half, delta_cov, periodic, box)
      -> float （检测点被任一实体覆盖的比例；检测点视为半径 0 的球）
输入均为 Python list / float，坐标与 verify_kernel 的 numpy 数组同值。
"""
import math

_EPS = 1e-12


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def point_seg_dist(p, a, b):
    """点到线段距离（退化段返回端点距）——独立实现，不复用线段-线段公式。"""
    ab = _sub(b, a)
    t = _dot(_sub(p, a), ab) / max(_dot(ab, ab), _EPS)
    t = _clamp(t, 0.0, 1.0)
    return _norm(_sub(p, _add(a, _scale(ab, t))))


def seg_seg_dist(p1, q1, p2, q2):
    """线段-线段最短距离（Ericson 闭式，独立实现，含退化分支）。"""
    d1 = _sub(q1, p1)
    d2 = _sub(q2, p2)
    r = _sub(p1, p2)
    a = _dot(d1, d1)
    e = _dot(d2, d2)
    f = _dot(d2, r)
    if a <= _EPS and e <= _EPS:
        return _norm(r)
    if a <= _EPS:                      # p1q1 退化 -> 点 p1 到线段 p2q2
        return point_seg_dist(p1, p2, q2)
    if e <= _EPS:                      # p2q2 退化 -> 点 p2 到线段 p1q1
        return point_seg_dist(p2, p1, q1)
    c = _dot(d1, r)
    b = _dot(d1, d2)
    denom = a * e - b * b
    s = _clamp((b * f - c * e) / denom, 0.0, 1.0) if denom > _EPS else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = _clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = _clamp((b - c) / a, 0.0, 1.0)
    return _norm(_add(r, _sub(_scale(d1, s), _scale(d2, t))))


def _shifts(periodic, box):
    """周期平移集合：非周期轴固定 0，周期轴 {-box, 0, box}。"""
    opts = []
    for ax in range(3):
        opts.append((0.0,) if ax not in periodic else (-box, 0.0, box))
    out = []
    for x in opts[0]:
        for y in opts[1]:
            for z in opts[2]:
                out.append((x, y, z))
    return out


class _UF:
    """并查集（独立实现）。"""

    def __init__(self, n):
        self.p = list(range(n))
        self.rk = [0] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rk[ra] < self.rk[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.rk[ra] == self.rk[rb]:
            self.rk[ra] += 1


def _surface_dist(kind_a, a, kind_b, b, shifts):
    """两种实体的表面距（min-image）。kind: 'seg'(端点对) / 'sph'(球心)。"""
    best = float('inf')
    for sh in shifts:
        if kind_a == 'seg' and kind_b == 'seg':
            d = seg_seg_dist(a[0], a[1], _add(b[0], sh), _add(b[1], sh))
        elif kind_a == 'sph' and kind_b == 'sph':
            d = _norm(_sub(_add(b, sh), a))
        elif kind_a == 'seg':
            d = point_seg_dist(_add(b, sh), a[0], a[1])
        else:
            d = point_seg_dist(_add(a, sh), b[0], b[1])
        if d < best:
            best = d
    return best


def is_conn_ref(seg_ends, sph_centers, r_seg, r_sph, half, delta, periodic, box):
    """整体导通判定（全对朴素）：表面距<=delta 视为接触边；sL/sR 并查集连通。"""
    n_seg = len(seg_ends) if seg_ends else 0
    n_sph = len(sph_centers) if sph_centers else 0
    n = n_seg + n_sph
    if n == 0:
        return False
    shs = _shifts(periodic, box)
    uf = _UF(n + 2)
    sL, sR = n, n + 1
    # 实体对象与半径
    kinds, geoms, rads = [], [], []
    if seg_ends:
        for p, q in seg_ends:
            kinds.append('seg'); geoms.append((p, q)); rads.append(r_seg)
    if sph_centers:
        for c in sph_centers:
            kinds.append('sph'); geoms.append(c); rads.append(r_sph)
    # 面接触（带电面在 ±half，法向为 x 轴）
    for k in range(n):
        if kinds[k] == 'seg':
            xmin = min(geoms[k][0][0], geoms[k][1][0]) - rads[k]
            xmax = max(geoms[k][0][0], geoms[k][1][0]) + rads[k]
        else:
            xmin = geoms[k][0] - rads[k]
            xmax = geoms[k][0] + rads[k]
        if xmin + half <= delta:
            uf.union(k, sL)
        if half - xmax <= delta:
            uf.union(k, sR)
    if uf.find(sL) == uf.find(sR):
        return True
    # 实体-实体接触（全对）
    for i in range(n):
        for j in range(i + 1, n):
            if _surface_dist(kinds[i], geoms[i], kinds[j], geoms[j], shs) \
                    - rads[i] - rads[j] <= delta:
                uf.union(i, j)
                if uf.find(sL) == uf.find(sR):
                    return True
    return False


def coverage_ref(seg_ends, sph_centers, r_seg, r_sph, pts, half, delta_cov,
                 periodic, box):
    """覆盖率（全对朴素）：检测点被任一实体覆盖（表面距<=delta_cov）。"""
    shs = _shifts(periodic, box)
    covered = 0
    for pt in pts:
        hit = False
        if seg_ends:
            for p, q in seg_ends:
                for sh in shs:
                    if point_seg_dist(_add(pt, sh), p, q) - r_seg <= delta_cov:
                        hit = True
                        break
                if hit:
                    break
        if not hit and sph_centers:
            for c in sph_centers:
                for sh in shs:
                    if _norm(_sub(_add(c, sh), pt)) - r_sph <= delta_cov:
                        hit = True
                        break
                if hit:
                    break
        if hit:
            covered += 1
    return covered / len(pts) if pts else 0.0
