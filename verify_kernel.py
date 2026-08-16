# -*- coding: utf-8 -*-
"""数模工作台 —— 纯 NumPy 验证内核（浏览器/本地通用，无 scipy 依赖）。

多实体类型通用判定内核：
  实体 = 节点（带半径的几何：圆柱 SEGMENT / 球体 SPHERE / 传感器点 POINT）
  接触 = 边（表面-表面最短距离 <= 阈值 delta）
  目标 = 导通（带电面间连通路径，并查集）或 覆盖率（检测点被覆盖比例）

统一抽象「带半径的几何实体」：
  SEGMENT: 线段轴（端点 P,Q）+ 半径 r（圆柱/纤维）
  SPHERE:  球心 C + 半径 r（球体颗粒；r 可为数组=尺寸分布）
  POINT:   传感器点 = SPHERE 特例（r 取覆盖半径），接触即覆盖相交

通用参数化，不绑定任何具体竞赛题目：
  box / cyl_len / cyl_r / delta / periodic / charged_axis（默认 X 轴）

已验证：
  - 圆柱路径：与 scipy 版内核（workspace 验证版 verify_mc.py）同种子逐次对比
    0 分歧（见 compare_kernel.py）
  - 球/混合/覆盖率路径：与独立朴素参考实现（verify_kernel_ref.py）逐次对比
    0 分歧 + 解析案例验证（见 compare_kernel.py）
"""
import math
import numpy as np


def make_periodic_shifts(box, periodic):
    """周期方向的最小镜像平移集合（(m,3) 数组，非周期轴锁 0）。"""
    dims = []
    for ax in range(3):
        dims.append((0.0,) if ax not in periodic else (-box, 0.0, box))
    out = []
    for x in dims[0]:
        for y in dims[1]:
            for z in dims[2]:
                out.append((x, y, z))
    return np.array(out, dtype=float)


def seg_seg_dist(P1, Q1, P2, Q2):
    """两线段最短距离（Ericson 闭式，批量向量化）。P1..Q2: (...,3)。"""
    d1 = Q1 - P1
    d2 = Q2 - P2
    r = P1 - P2
    a = np.einsum('...i,...i->...', d1, d1)
    e = np.einsum('...i,...i->...', d2, d2)
    f = np.einsum('...i,...i->...', d2, r)
    c = np.einsum('...i,...i->...', d1, r)
    b = np.einsum('...i,...i->...', d1, d2)
    denom = a * e - b * b
    eps = 1e-12
    s = np.zeros_like(a)
    ok = denom > eps
    s[ok] = np.clip((b * f - c * e)[ok] / denom[ok], 0.0, 1.0)
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)
    m0 = t < 0
    s = np.where(m0, np.clip(-c / np.where(a > eps, a, 1.0), 0.0, 1.0), s)
    t = np.where(m0, 0.0, t)
    m1 = t > 1
    s = np.where(m1, np.clip((b - c) / np.where(a > eps, a, 1.0), 0.0, 1.0), s)
    t = np.where(m1, 1.0, t)
    c1 = P1 + d1 * s[..., None]
    c2 = P2 + d2 * t[..., None]
    return np.sqrt(np.einsum('...i,...i->...', c1 - c2, c1 - c2))


def fold_out_part(A, B, half):
    """盒外段 [A,B]（B 在盒子表面）分段 fold 回盒内。

    盒外段可能斜穿盒角（横跨其他坐标方向的边界平面），整段单次平移无法回盒，
    故在边界平面处断开（凸性保证段内越界方向一致），每段按越界方向平移 ±L。
    """
    d = B - A
    box = 2.0 * half
    ts = [0.0, 1.0]
    for c in range(3):
        if abs(d[c]) < 1e-12:
            continue
        for bound in (-half, half):
            t = (bound - A[c]) / d[c]
            if 1e-9 < t < 1 - 1e-9:
                ts.append(t)
    ts = sorted(set(ts))
    segs = []
    for k in range(len(ts) - 1):
        t0, t1 = ts[k], ts[k + 1]
        if t1 - t0 < 1e-9:
            continue
        p0 = A + d * t0
        p1 = A + d * t1
        mid = (p0 + p1) / 2.0
        shift = np.zeros(3)
        for c in range(3):
            if mid[c] > half:
                shift[c] = -box
            elif mid[c] < -half:
                shift[c] = +box
        segs.append((p0 + shift, p1 + shift))
    return segs


def clip_and_fold(P, Q, half):
    """完整截断：轴-盒求交 -> 主体段 + 0~2 个碎片节点（fold 回盒内，独立节点）。

    轴参数化 R(t) = P + t*(Q-P), t∈[0,1]；盒子为凸集 => 交集单个区间 [t0,t1]。
    盒外两端碎片：fold_out_part 分段平移回盒内（每段为独立节点）。
    返回 [(Pa,Qa), ...] 节点端点列表（每个都是盒内线段）。
    """
    d = Q - P
    segs = []
    t_lo, t_hi = 0.0, 1.0
    for c in range(3):
        dc = d[c]
        pc = P[c]
        if abs(dc) < 1e-12:
            if pc < -half or pc > half:
                return segs
            continue
        t1 = (-half - pc) / dc
        t2 = (half - pc) / dc
        lo, hi = min(t1, t2), max(t1, t2)
        t_lo = max(t_lo, lo)
        t_hi = min(t_hi, hi)
    if t_hi - t_lo < 1e-9:
        return segs
    segs.append((P + d * t_lo, P + d * t_hi))
    if t_lo > 1e-9:
        segs.extend(fold_out_part(P, P + d * t_lo, half))
    if t_hi < 1.0 - 1e-9:
        segs.extend(fold_out_part(Q, P + d * t_hi, half))
    return segs


class UF:
    def __init__(self, n):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def _candidate_pairs_all(samp_pts, samp_own, rmax, half, delta, spacing=250.0,
                         cell=None):
    """候选对（网格分桶，全向量化，替代 scipy cKDTree）。

    输入：采样点集合 + 实体归属（seg 实体多点、sph/pt 实体单点=球心）。
    超集保证：两实体若接触则表面距 <= 2*rmax + delta，其采样点对距
    <= 2*rmax + delta + spacing（seg 采样间距 <= spacing）。取 cell >= 该值，
    则每维 min-image 坐标差 <= cell ⇒ 每维周期桶距 <= 2：
      - 非跨盒（坐标差 <= cell）：桶差 <= 1（±1）
      - 跨盒（坐标差 >= box-cell，两端坐标距盒边均 < cell）：桶对为
        0 ↔ nb-1 或 0 ↔ nb-2（nb*cell > box 使末桶部分占位），差 ±(nb-1)/±(nb-2)
    偏移用「取模后 idx 的 key 差直加」：周期轴 {0, ±1, ±2, ±(nb-1), ±(nb-2)}，
    非周期轴 {0, ±1}。注意不能只用「正取模偏移」——y/z 双周期组合时无向性
    失效（一端需 dy 负向、另一端需 dz 负向，正偏移集合无解）。
    cell: 覆盖默认值（纯球/点实体单点采样时传 2*rmax+delta，避免 spacing
    下限把桶撑大导致高密度下候选对爆炸）。
    """
    n_ent = int(samp_own.max()) + 1
    if n_ent <= 1:
        return np.zeros((0, 2), dtype=np.int64)

    cell = (max(2.0 * rmax + delta + spacing, spacing) if cell is None
            else cell)
    nb = int(np.ceil(2.0 * half / cell))
    nb2 = nb * nb
    # x 为面法向（非周期，不取模，桶差 <= 1 由 ±1 邻桶覆盖）；y/z 周期取模
    idx_x = np.floor((samp_pts[:, 0] + half) / cell).astype(np.int64)
    idx_y = np.floor((samp_pts[:, 1] + half) / cell).astype(np.int64)
    idx_z = np.floor((samp_pts[:, 2] + half) / cell).astype(np.int64)
    idx_y = np.mod(idx_y, nb)
    idx_z = np.mod(idx_z, nb)
    key = idx_x * nb2 + idx_y * nb + idx_z

    order = np.argsort(key, kind='stable')
    skey = key[order]
    sown = samp_own[order]
    m = len(skey)

    # 邻居偏移（key 差直加）：x（非周期）±1；y/z（周期）±1/±2/±(nb-1)/±(nb-2)
    #（同侧距 <= 2 + 跨盒 0↔nb-1、0↔nb-2；见 docstring）
    pd = tuple(sorted(set((-2, -1, 0, 1, 2,
                           -(nb - 1), nb - 1, -(nb - 2), nb - 2))))
    offs = sorted({dx * nb2 + dy * nb + dz
                   for dx in (-1, 0, 1)
                   for dy in pd
                   for dz in pd})
    ea_all, eb_all = [], []
    for off in offs:
        tgt = skey if off == 0 else skey + off
        st = np.searchsorted(skey, tgt, side='left')
        en = np.searchsorted(skey, tgt, side='right')
        lens = en - st
        nz = np.flatnonzero(lens)
        if len(nz) == 0:
            continue
        lens = lens[nz]
        a = np.repeat(nz, lens)
        cum0 = np.cumsum(lens) - lens
        b = np.repeat(st[nz], lens) + (np.arange(lens.sum()) - np.repeat(cum0, lens))
        ea, eb = sown[a], sown[b]
        keep = ea != eb
        ea, eb = ea[keep], eb[keep]
        ea_all.append(np.minimum(ea, eb))
        eb_all.append(np.maximum(ea, eb))
    if not ea_all:
        return np.zeros((0, 2), dtype=np.int64)
    # 点对 → 实体对去重（候选实体对数量远小于点对，Python set 比 np.unique 快）
    ea = np.concatenate(ea_all)
    eb = np.concatenate(eb_all)
    cand = np.array(sorted(set(zip(ea.tolist(), eb.tolist()))), dtype=np.int64)
    return cand


def _candidate_pairs(Pa, Qa, half, cyl_r, delta, spacing=250.0):
    """线段实体候选对（seg 专用包装：每实体按最长段统一采样 npts 点）。"""
    n = len(Pa)
    if n <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    max_len = float(np.max(np.linalg.norm(Qa - Pa, axis=1)))
    npts = max(2, int(math.ceil(max_len / spacing)) + 1)
    ts = np.linspace(0.0, 1.0, npts)
    pts = Pa[:, None, :] + (Qa - Pa)[:, None, :] * ts[None, :, None]
    pts = pts.reshape(-1, 3)
    own = np.repeat(np.arange(n), npts)
    return _candidate_pairs_all(pts, own, cyl_r, half, delta, spacing)


def seg_seg_dist_shifts(P1, Q1, P2, Q2, shifts):
    """两两线段距离对全部镜像平移取最小：min_j seg_seg_dist(P1,Q1,P2+sh_j,Q2+sh_j)。"""
    m = len(shifts)
    n1 = len(P1)
    P1e = np.repeat(P1, m, axis=0)
    Q1e = np.repeat(Q1, m, axis=0)
    P2e = np.repeat(P2, m, axis=0) + np.tile(shifts, (n1, 1))
    Q2e = np.repeat(Q2, m, axis=0) + np.tile(shifts, (n1, 1))
    return seg_seg_dist(P1e, Q1e, P2e, Q2e).reshape(n1, m).min(axis=1)


def seg_sph_dist(P1, Q1, C2, r1, r2):
    """批量线段-球表面距：点到线段距离 - r1 - r2（可负=相交/包含）。P1..Q1: (...,3)。"""
    d1 = Q1 - P1
    a = np.einsum('...i,...i->...', d1, d1)
    t = np.zeros_like(a)
    ok = a > 1e-12
    t[ok] = np.clip(np.einsum('...i,...i->...', C2 - P1, d1)[ok] / a[ok], 0.0, 1.0)
    c = P1 + d1 * t[..., None]
    return np.linalg.norm(c - C2, axis=-1) - r1 - r2


def seg_sph_dist_shifts(P1, Q1, C2, r1, r2, shifts):
    """线段-球表面距对全部镜像平移取最小（球心 C2 平移）。

    r1/r2 可为标量或 (n1,) 数组（标量经 broadcast 对齐——覆盖检测点 r2=0.0 的用法）。
    """
    m = len(shifts)
    n1 = len(P1)
    P1e = np.repeat(P1, m, axis=0)
    Q1e = np.repeat(Q1, m, axis=0)
    C2e = np.repeat(C2, m, axis=0) + np.tile(shifts, (n1, 1))
    r1e = np.repeat(np.broadcast_to(np.asarray(r1, dtype=float), (n1,)), m)
    r2e = np.repeat(np.broadcast_to(np.asarray(r2, dtype=float), (n1,)), m)
    return seg_sph_dist(P1e, Q1e, C2e, r1e, r2e).reshape(n1, m).min(axis=1)


def sph_sph_dist_shifts(C1, C2, r1, r2, shifts):
    """球-球表面距对全部镜像平移取最小：|C1-C2+sh| - r1 - r2。"""
    m = len(shifts)
    n1 = len(C1)
    C1e = np.repeat(C1, m, axis=0)
    C2e = np.repeat(C2, m, axis=0) + np.tile(shifts, (n1, 1))
    r1e = np.repeat(r1, m)
    r2e = np.repeat(r2, m)
    return (np.linalg.norm(C1e - C2e, axis=1) - r1e - r2e).reshape(n1, m).min(axis=1)


def is_conn_ents(Pa, Qa, r_seg, Ca, r_sph, half, delta, shifts,
                 use_kdtree=True, spacing=250.0):
    """混合实体导通判定（并查集）：面接触 + 实体-实体（周期 min-image）。

    实体编号：seg 0..n_seg-1；sph n_seg..n_seg+n_sph-1。
    Pa, Qa: (n_seg,3) 线段端点或 None；r_seg: 标量或 (n_seg,)（半径可含尺寸分布）
    Ca: (n_sph,3) 球心或 None；r_sph: 标量或 (n_sph,)（传感器点=覆盖半径）
    判定条件：表面-表面最短距离 <= delta。
    """
    n_seg = len(Pa) if Pa is not None else 0
    n_sph = len(Ca) if Ca is not None else 0
    n = n_seg + n_sph
    if n == 0:
        return False
    rmax = 0.0
    if n_seg:
        r_seg = np.broadcast_to(np.asarray(r_seg, dtype=float), (n_seg,))
        rmax = max(rmax, float(r_seg.max()))
    if n_sph:
        r_sph = np.broadcast_to(np.asarray(r_sph, dtype=float), (n_sph,))
        rmax = max(rmax, float(r_sph.max()))
    uf = UF(n + 2)
    sL, sR = n, n + 1

    # 面接触（带电面在 ±half，法向轴为第 0 轴）
    dL = np.zeros(n)
    dR = np.zeros(n)
    if n_seg:
        xmin_s = np.minimum(Pa[:, 0], Qa[:, 0]) - np.asarray(r_seg)
        xmax_s = np.maximum(Pa[:, 0], Qa[:, 0]) + np.asarray(r_seg)
        dL[:n_seg] = np.maximum(xmin_s + half, 0.0)
        dR[:n_seg] = np.maximum(half - xmax_s, 0.0)
    if n_sph:
        dL[n_seg:] = np.maximum(Ca[:, 0] - np.asarray(r_sph) + half, 0.0)
        dR[n_seg:] = np.maximum(half - np.asarray(r_sph) - Ca[:, 0], 0.0)
    touchL = dL <= delta
    touchR = dR <= delta

    # 先接带电面：实体边 union 过程中即可提前判定连通（union 顺序不影响结果）
    for k in range(n):
        if touchL[k]:
            uf.union(k, sL)
        if touchR[k]:
            uf.union(k, sR)
    if uf.find(sL) == uf.find(sR):
        return True

    # 候选对（混合实体：统一采样点集合，seg 多点、sph 单点=球心）
    if use_kdtree and n > 60:
        samp_pts, samp_own = [], []
        if n_seg:
            max_len = float(np.max(np.linalg.norm(Qa - Pa, axis=1)))
            npts = max(2, int(math.ceil(max_len / spacing)) + 1)
            ts = np.linspace(0.0, 1.0, npts)
            pts = Pa[:, None, :] + (Qa - Pa)[:, None, :] * ts[None, :, None]
            samp_pts.append(pts.reshape(-1, 3))
            samp_own.append(np.repeat(np.arange(n_seg), npts))
        if n_sph:
            samp_pts.append(Ca)
            samp_own.append(n_seg + np.arange(n_sph))
        cell_eff = None if n_seg else max(2.0 * rmax + delta, 1e-9)
        cand = _candidate_pairs_all(
            np.concatenate(samp_pts), np.concatenate(samp_own),
            rmax, half, delta, spacing, cell_eff)
    else:
        i, j = np.triu_indices(n, k=1)
        cand = np.stack([i, j], axis=1)

    # 接触判定按类型查表（seg-seg / sph-sph / seg-sph / sph-seg）
    if len(cand):
        a, b = cand[:, 0], cand[:, 1]
        isa, isb = a < n_seg, b < n_seg
        connect = np.zeros(len(cand), dtype=bool)
        m_ss = isa & isb  # seg-seg
        if m_ss.any():
            r1 = np.asarray(r_seg)[a[m_ss]]
            r2 = np.asarray(r_seg)[b[m_ss]]
            d = seg_seg_dist_shifts(Pa[a[m_ss]], Qa[a[m_ss]],
                                    Pa[b[m_ss]], Qa[b[m_ss]], shifts)
            connect[m_ss] = (d - r1 - r2) <= delta
        m_sp = (~isa) & (~isb)  # sph-sph
        if m_sp.any():
            ia, ib = a[m_sp] - n_seg, b[m_sp] - n_seg
            d = sph_sph_dist_shifts(Ca[ia], Ca[ib],
                                    np.asarray(r_sph)[ia], np.asarray(r_sph)[ib], shifts)
            connect[m_sp] = d <= delta
        m_sg = isa & (~isb)  # seg-sph
        if m_sg.any():
            ib = b[m_sg] - n_seg
            d = seg_sph_dist_shifts(Pa[a[m_sg]], Qa[a[m_sg]], Ca[ib],
                                    np.asarray(r_seg)[a[m_sg]],
                                    np.asarray(r_sph)[ib], shifts)
            connect[m_sg] = d <= delta
        m_gs = (~isa) & isb  # sph-seg
        if m_gs.any():
            ia = a[m_gs] - n_seg
            d = seg_sph_dist_shifts(Pa[b[m_gs]], Qa[b[m_gs]], Ca[ia],
                                    np.asarray(r_seg)[b[m_gs]],
                                    np.asarray(r_sph)[ia], shifts)
            connect[m_gs] = d <= delta
        for k in np.flatnonzero(connect):
            uf.union(int(a[k]), int(b[k]))
            if uf.find(sL) == uf.find(sR):
                return True
    return False


def is_conn_nodes(segs, half, cyl_r, delta, shifts, use_kdtree=True):
    """线段实体（圆柱）导通判定：兼容原签名，内部走泛化实现。segs: [(P,Q),...]"""
    if len(segs) == 0:
        return False
    Pa = np.array([s[0] for s in segs])
    Qa = np.array([s[1] for s in segs])
    return is_conn_ents(Pa, Qa, cyl_r, None, None, half, delta, shifts, use_kdtree)


def gen_config(n, rng, box, cyl_len):
    """各向同性圆柱构型（中心均匀 + cosθ~U[-1,1]）。返回整根圆柱端点 (P, Q)。"""
    half = box / 2.0
    m = rng.uniform(-half, half, size=(n, 3))
    cos_t = rng.uniform(-1.0, 1.0, size=n)
    phi = rng.uniform(0.0, 2 * np.pi, size=n)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t ** 2, 0.0))
    u = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
    return m - (cyl_len / 2.0) * u, m + (cyl_len / 2.0) * u


def gen_config_sph(n, rng, box, radius):
    """各向同性球体构型：球心均匀分布。返回 (n,3) 球心数组。"""
    half = box / 2.0
    return rng.uniform(-half, half, size=(n, 3))


def gen_config_2d(n, rng, box2, cyl_len, radius=0.0, kind='seg'):
    """二维（z=0 平面）构型：实体 z 坐标固定 0。

    box2: 二维边长（x/y 方向，盒高 z 由调用方定）。kind='seg' 圆柱方向在 xy 平面；
    kind='sph' 球心 z=0。与三维共用判定内核（periodic 只开 y，带电面为 x 左右边）。
    """
    half = box2 / 2.0
    m = rng.uniform(-half, half, size=(n, 2))
    if kind == 'sph':
        return np.column_stack([m, np.zeros(n)])
    phi = rng.uniform(0.0, 2 * np.pi, size=n)
    u2 = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    m3 = np.column_stack([m, np.zeros(n)])
    u3 = np.column_stack([u2, np.zeros(n)])
    return m3 - (cyl_len / 2.0) * u3, m3 + (cyl_len / 2.0) * u3


def coverage_rate(Pa, Qa, r_seg, Ca, r_sph, K, rng, half, delta_cov, shifts,
                  use_kdtree=True, spacing=250.0):
    """覆盖率：K 个均匀随机检测点被任一实体覆盖（表面距 <= delta_cov）的比例。

    检测点视为半径 0 的球。实现：实体采样点（seg 多点 / sph 球心）与检测点
    统一分桶（cell 超集保证不漏），候选对按类型判定：
      sph-pt: min-image 球心距 - r_sph <= delta_cov（x 非周期直接差；
              y/z 周期逐维取 min(|d|, box-|d|)，与 shifts 枚举数学等价）
      seg-pt: seg_sph_dist_shifts（r=0，shifts 枚举）
    分桶使 n（球/检测点）很大时内存与时间均为 O((n+K) 邻居对数) 而非 O(n*K*27)。
    """
    pts = rng.uniform(-half, half, size=(K, 3))
    n_seg = len(Pa) if Pa is not None else 0
    n_sph = len(Ca) if Ca is not None else 0
    n_ent = n_seg + n_sph
    if n_ent == 0 or K == 0:
        return 0.0
    box = 2.0 * half
    rmax = 0.0
    if n_seg:
        r_seg = np.broadcast_to(np.asarray(r_seg, dtype=float), (n_seg,))
        rmax = max(rmax, float(r_seg.max()))
    if n_sph:
        r_sph = np.broadcast_to(np.asarray(r_sph, dtype=float), (n_sph,))
        rmax = max(rmax, float(r_sph.max()))
    # 采样点集合（实体 + 检测点）；owner: <n_ent 实体编号，>=n_ent 检测点
    if use_kdtree and (n_ent + K) > 60:
        samp_pts, samp_own = [], []
        if n_seg:
            max_len = float(np.max(np.linalg.norm(Qa - Pa, axis=1)))
            npts = max(2, int(math.ceil(max_len / spacing)) + 1)
            ts = np.linspace(0.0, 1.0, npts)
            p_seg = Pa[:, None, :] + (Qa - Pa)[:, None, :] * ts[None, :, None]
            samp_pts.append(p_seg.reshape(-1, 3))
            samp_own.append(np.repeat(np.arange(n_seg), npts))
        if n_sph:
            samp_pts.append(Ca)
            samp_own.append(n_seg + np.arange(n_sph))
        samp_pts.append(pts)
        samp_own.append(n_ent + np.arange(K))
        cell = None if n_seg else max(2.0 * rmax + delta_cov, 1e-9)
        cand = _candidate_pairs_all(
            np.concatenate(samp_pts), np.concatenate(samp_own),
            rmax, half, delta_cov, spacing, cell)
    else:
        n = n_ent + K
        i, j = np.triu_indices(n, k=1)
        cand = np.stack([i, j], axis=1)
    covered = np.zeros(K, dtype=bool)
    if len(cand):
        a, b = cand[:, 0], cand[:, 1]
        pe = (a < n_ent) & (b >= n_ent)   # 只保留实体-检测点对
        if pe.any():
            aa, bb = a[pe], b[pe]
            j_pt = bb - n_ent
            isa = aa < n_seg             # True=seg 实体
            ms = ~isa                    # sph 实体-检测点
            if ms.any():
                i_sph = aa[ms]
                d = np.abs(Ca[i_sph] - pts[j_pt[ms]])
                d[:, 1] = np.minimum(d[:, 1], box - d[:, 1])  # y/z 周期 min-image
                d[:, 2] = np.minimum(d[:, 2], box - d[:, 2])
                dist = np.sqrt((d * d).sum(axis=1))
                hit = dist - np.asarray(r_sph)[i_sph] <= delta_cov
                covered[j_pt[ms][hit]] = True
            mg = isa                     # seg 实体-检测点
            if mg.any():
                i_seg = aa[mg]
                d = seg_sph_dist_shifts(Pa[i_seg], Qa[i_seg], pts[j_pt[mg]],
                                        np.asarray(r_seg)[i_seg], 0.0, shifts)
                hit = d <= delta_cov
                covered[j_pt[mg][hit]] = True
    return float(covered.mean())


def run_coverage_mc(n_grid, n_mc, seed, box=10000.0, radius=30.0, delta_cov=0.0,
                    periodic=(1, 2), K=500, ent_type='sph', seed_pts=None, z=1.96):
    """覆盖率随实体数量变化 MC。n_grid: 数量网格（传感器/颗粒按数量计）。

    ent_type='sph' 球形颗粒/传感器点（球心均匀）；每档输出平均覆盖率 cov_hat
    与正态近似 95% CI（覆盖率是连续值，不用二项 Wilson）。
    检测点种子 seed_pts 与构型种子独立可复现。
    """
    half = box / 2.0
    shifts = make_periodic_shifts(box, periodic)
    out = []
    # 检测点种子必须与构型种子独立：同种子同状态下 uniform 序列逐位相同，
    # 检测点集合会与前 n 个球心重合（结构性偏差）。默认派生独立种子。
    seed_pts_eff = seed_pts if seed_pts is not None else seed + 999999
    for n_ent in n_grid:
        rng = np.random.default_rng(seed)
        rng_pts = np.random.default_rng(seed_pts_eff)
        covs = np.empty(n_mc)
        for i in range(n_mc):
            if ent_type == 'sph':
                Ca = gen_config_sph(n_ent, rng, box, radius)
                Pa = Qa = None
                r_sph = radius
            else:  # 'seg'（细棒覆盖，少见，保留接口）
                Pa, Qa = gen_config(n_ent, rng, box, radius)
                Ca = None
                r_sph = 0.0
            covs[i] = coverage_rate(Pa, Qa, radius if Pa is not None else 0.0,
                                    Ca, r_sph, K, rng_pts, half, delta_cov, shifts)
        cov_hat = float(covs.mean())
        se = float(covs.std(ddof=1)) / math.sqrt(n_mc) if n_mc > 1 else 0.0
        ci = [max(0.0, cov_hat - z * se), min(1.0, cov_hat + z * se)]
        out.append({'n': n_ent, 'n_mc': n_mc, 'n_covered': None,
                    'cov_hat': cov_hat, 'ci95': ci})
    return out


def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [centre - half, centre + half]


def run_mc(phi_grid, n_mc, seed, box=10000.0, cyl_len=5000.0, cyl_r=30.0,
           delta=1.8, truncate=False, periodic=(1, 2), ent_type='seg'):
    """体积分数网格上的导通概率 MC。返回每档 {phi, n, p_hat, ci95, n_conn}。

    truncate: True=完整截断（主体段+碎片节点）；False=整根圆柱节点。
    ent_type: 'seg'（圆柱，默认）/ 'sph'（球体，体积 4/3πr³，无截断概念）。
    periodic: 周期边界方向（默认 Y/Z；带电面法向为剩余方向）。
    """
    half = box / 2.0
    vol_box = box ** 3
    if ent_type == 'sph':
        vol_ent = 4.0 / 3.0 * math.pi * cyl_r ** 3
    else:
        vol_ent = math.pi * cyl_r ** 2 * cyl_len
    shifts = make_periodic_shifts(box, periodic)
    out = []
    for phi in phi_grid:
        n_A = int(round(phi * vol_box / vol_ent))
        rng = np.random.default_rng(seed)
        k = 0
        for _ in range(n_mc):
            if ent_type == 'sph':
                Ca = gen_config_sph(n_A, rng, box, cyl_r)
                conn = is_conn_ents(None, None, 0.0, Ca, cyl_r,
                                    half, delta, shifts)
            else:
                P, Q = gen_config(n_A, rng, box, cyl_len)
                if truncate:
                    segs = []
                    for i in range(n_A):
                        segs.extend(clip_and_fold(P[i], Q[i], half))
                    if not segs:
                        continue
                    Pa = np.array([s[0] for s in segs])
                    Qa = np.array([s[1] for s in segs])
                    conn = is_conn_ents(Pa, Qa, cyl_r, None, None,
                                        half, delta, shifts)
                else:
                    conn = is_conn_nodes(list(zip(P, Q)), half, cyl_r,
                                         delta, shifts)
            if conn:
                k += 1
        ci = wilson_ci(k, n_mc)
        out.append({'phi': phi, 'n_cyl': n_A, 'n_mc': n_mc,
                    'n_conn': k, 'p_hat': k / n_mc, 'ci95': ci})
    return out


def phi_star_from_curve(pts, target=0.90):
    """线性插值反解达到 target 概率的体积分数。pts: run_mc 输出。"""
    phis = [p['phi'] for p in pts]
    ps = [p['p_hat'] for p in pts]
    for i in range(len(phis) - 1):
        if (ps[i] - target) * (ps[i + 1] - target) <= 0:
            t = (target - ps[i]) / (ps[i + 1] - ps[i])
            return phis[i] + t * (phis[i + 1] - phis[i])
    return None
