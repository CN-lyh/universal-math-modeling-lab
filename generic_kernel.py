# -*- coding: utf-8 -*-
"""通用答题内核（generic_kernel.py）—— 随机模拟类问题的参数化求解器。

输入：结构化问题定义（JSON 字典 spec），输出：500 次 MC 的统计结果。
与 math-model-workbench 的关系：
  - 距离/分桶/并查集/生成器等数学函数 import 自 verify_kernel.py（已验证 0 分歧，
    与 math-model-workbench/verify/verify_kernel.py 逐字节同步，含跨盒分桶修复），
    不重复实现
  - 本文件泛化三个「硬编码」点（泛化层独立实现 + 0 分歧对比验证，见 verify/compare_generic.py）：
    1) 周期边界任意轴子集（verify_kernel 分桶假设 x 非周期、y/z 周期）
    2) 带电面任意集合（verify_kernel 面接触硬编码 x 轴 ±half）
    3) 覆盖率 min-image 任意周期轴 + 2D 检测点

支持的目标（target.type）：
  - "cond"     导通概率：两个面集合 A/B 之间是否存在实体连通路径（并查集）
  - "coverage" 覆盖率：K 个随机检测点被任一实体覆盖的比例（连续值）
  - "cluster"  连通簇统计：最大簇相对大小 + 孤立（size=1）实体占比

支持的网格（grid）：
  - var="phi"   体积分数（3D）或面积分数（2D）网格，指定实体按分数换算数量
  - var="count" 实体数量网格
  - 无 grid：单次实验

约定：
  - dim=2：实体 z 坐标固定 0；2D 盒边长 = box；面积分数按 圆盘 πr²（sph）/
    矩形 2r·L（seg）计
  - 每档 MC 用同一种子（可复现），档间独立；覆盖率检测点种子独立派生（seed+999999）
"""
import math
import numpy as np
import verify_kernel as vk

# ---------------------------------------------------------------------------
# 泛化 1：任意周期轴子集的分桶候选对（verify_kernel._candidate_pairs_all 的泛化）
# ---------------------------------------------------------------------------

def _candidate_pairs_generic(samp_pts, samp_own, rmax, half, delta,
                             periodic_axes, spacing=250.0, cell=None):
    """候选对（网格分桶，全向量化），支持任意周期轴子集。

    超集保证（同 verify_kernel 推理，对任意轴子集成立）：
    接触 ⇒ 表面距 ≤ 2*rmax+delta ⇒ 采样点对距 ≤ 2*rmax+delta+spacing ≤ cell
    ⇒ 每维 min-image 坐标差 ≤ cell ⇒ 每维周期桶距 ≤ 2：
      - 非跨盒（坐标差 ≤ cell）：桶差 ≤ 1（±1）
      - 跨盒（坐标差 ≥ box-cell，两端坐标距盒边均 < cell）：桶对为
        0 ↔ nb-1 或 0 ↔ nb-2（nb*cell > box 使末桶部分占位），差 ±(nb-1)/±(nb-2)
    偏移用「取模后 idx 的 key 差直加」：周期轴 {0, ±1, ±2, ±(nb-1), ±(nb-2)}，
    非周期轴 {0, ±1}。注意不能像单周期轴那样只用「正取模偏移」——多周期轴
    组合时无向性失效（例：x 桶 0→7 需 +7 而 y 桶 4→3 需 -1，两端各有一个
    负向分量，正偏移集合无解）。
    """
    n_ent = int(samp_own.max()) + 1
    if n_ent <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    cell = (max(2.0 * rmax + delta + spacing, spacing) if cell is None
            else cell)
    nb = int(np.ceil(2.0 * half / cell))
    nb2 = nb * nb
    idxs = [np.floor((samp_pts[:, ax] + half) / cell).astype(np.int64)
            for ax in range(3)]
    for ax in range(3):
        if ax in periodic_axes:
            idxs[ax] = np.mod(idxs[ax], nb)
    key = idxs[0] * nb2 + idxs[1] * nb + idxs[2]

    order = np.argsort(key, kind='stable')
    skey = key[order]
    sown = samp_own[order]
    m = len(skey)

    # 邻居偏移（key 差直加）：非周期轴 ±1；周期轴 ±1/±2/±(nb-1)/±(nb-2)
    #（同侧距 ≤ 2 + 跨盒 0↔nb-1、0↔nb-2；set 去重，nb 小时自然退化全桶）
    pd = tuple(sorted(set((-2, -1, 0, 1, 2,
                           -(nb - 1), nb - 1, -(nb - 2), nb - 2))))
    drng = {True: pd, False: (-1, 0, 1)}
    offs = set()
    for d0 in drng[0 in periodic_axes]:
        for d1 in drng[1 in periodic_axes]:
            for d2 in drng[2 in periodic_axes]:
                offs.add(d0 * nb2 + d1 * nb + d2)
    offs = sorted(offs)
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
    ea = np.concatenate(ea_all)
    eb = np.concatenate(eb_all)
    cand = np.array(sorted(set(zip(ea.tolist(), eb.tolist()))), dtype=np.int64)
    return cand


# ---------------------------------------------------------------------------
# 泛化 2：任意面集合（axis, side）的接触判定
# ---------------------------------------------------------------------------

def _face_dist(Pa, Qa, r_seg, Ca, r_sph, half, axis, side):
    """实体到面 (axis, side) 的表面距（≥0），≤ delta 即接触。

    side=-1: 面在 -half；side=+1: 面在 +half。
    seg: 轴投影范围 [min(P,Q)-r, max(P,Q)+r]；sph: [C-r, C+r]。
    """
    n_seg = len(Pa) if Pa is not None else 0
    n_sph = len(Ca) if Ca is not None else 0
    n = n_seg + n_sph
    d = np.full(n, np.inf)
    if n_seg:
        r_s = np.asarray(r_seg, dtype=float)
        lo = np.minimum(Pa[:, axis], Qa[:, axis]) - r_s
        hi = np.maximum(Pa[:, axis], Qa[:, axis]) + r_s
        if side == -1:
            d[:n_seg] = np.maximum(lo + half, 0.0)
        else:
            d[:n_seg] = np.maximum(half - hi, 0.0)
    if n_sph:
        r_p = np.asarray(r_sph, dtype=float)
        if side == -1:
            d[n_seg:] = np.maximum(Ca[:, axis] - r_p + half, 0.0)
        else:
            d[n_seg:] = np.maximum(half - r_p - Ca[:, axis], 0.0)
    return d


def is_conn_generic(Pa, Qa, r_seg, Ca, r_sph, half, delta, shifts,
                    periodic_axes, face_groups, use_kdtree=True,
                    spacing=250.0, detail=False):
    """泛化导通判定：面集合 face_groups = {'A': [(axis,side),...], 'B': [...]}。

    导通 = A 组任一面的接触实体与 B 组任一面的接触实体经实体链连通。
    detail=True 时返回 (conn, max_frac, iso_frac)（max_frac: 最大连通簇
    相对大小；iso_frac: 孤立实体占比；虚拟面节点不计入簇统计）。
    """
    n_seg = len(Pa) if Pa is not None else 0
    n_sph = len(Ca) if Ca is not None else 0
    n = n_seg + n_sph
    if n == 0:
        return (False, 0.0, 0.0) if detail else False
    rmax = 0.0
    if n_seg:
        r_seg = np.broadcast_to(np.asarray(r_seg, dtype=float), (n_seg,))
        rmax = max(rmax, float(r_seg.max()))
    if n_sph:
        r_sph = np.broadcast_to(np.asarray(r_sph, dtype=float), (n_sph,))
        rmax = max(rmax, float(r_sph.max()))
    uf = vk.UF(n + 2)
    sL, sR = n, n + 1

    # 面接触：A 组全部面并入 sL，B 组全部面并入 sR
    for (ax, sd) in face_groups['A']:
        touch = _face_dist(Pa, Qa, r_seg, Ca, r_sph, half, ax, sd) <= delta
        for k in np.flatnonzero(touch):
            uf.union(int(k), sL)
    for (ax, sd) in face_groups['B']:
        touch = _face_dist(Pa, Qa, r_seg, Ca, r_sph, half, ax, sd) <= delta
        for k in np.flatnonzero(touch):
            uf.union(int(k), sR)
    if uf.find(sL) == uf.find(sR):
        return (True, 0.0, 0.0) if detail else True

    # 候选对（同 verify_kernel：seg 多点采样、sph 单点=球心，统一分桶）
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
        cand = _candidate_pairs_generic(
            np.concatenate(samp_pts), np.concatenate(samp_own),
            rmax, half, delta, periodic_axes, spacing, cell_eff)
    else:
        i, j = np.triu_indices(n, k=1)
        cand = np.stack([i, j], axis=1)

    if len(cand):
        a, b = cand[:, 0], cand[:, 1]
        isa, isb = a < n_seg, b < n_seg
        connect = np.zeros(len(cand), dtype=bool)
        m_ss = isa & isb
        if m_ss.any():
            r1 = np.asarray(r_seg)[a[m_ss]]
            r2 = np.asarray(r_seg)[b[m_ss]]
            d = vk.seg_seg_dist_shifts(Pa[a[m_ss]], Qa[a[m_ss]],
                                       Pa[b[m_ss]], Qa[b[m_ss]], shifts)
            connect[m_ss] = (d - r1 - r2) <= delta
        m_sp = (~isa) & (~isb)
        if m_sp.any():
            ia, ib = a[m_sp] - n_seg, b[m_sp] - n_seg
            d = vk.sph_sph_dist_shifts(Ca[ia], Ca[ib],
                                       np.asarray(r_sph)[ia],
                                       np.asarray(r_sph)[ib], shifts)
            connect[m_sp] = d <= delta
        m_sg = isa & (~isb)
        if m_sg.any():
            ib = b[m_sg] - n_seg
            d = vk.seg_sph_dist_shifts(Pa[a[m_sg]], Qa[a[m_sg]], Ca[ib],
                                       np.asarray(r_seg)[a[m_sg]],
                                       np.asarray(r_sph)[ib], shifts)
            connect[m_sg] = d <= delta
        m_gs = (~isa) & isb
        if m_gs.any():
            ia = a[m_gs] - n_seg
            d = vk.seg_sph_dist_shifts(Pa[b[m_gs]], Qa[b[m_gs]], Ca[ia],
                                       np.asarray(r_seg)[b[m_gs]],
                                       np.asarray(r_sph)[ia], shifts)
            connect[m_gs] = d <= delta
        for k in np.flatnonzero(connect):
            uf.union(int(a[k]), int(b[k]))
            if uf.find(sL) == uf.find(sR):
                return (True, 0.0, 0.0) if detail else True

    if not detail:
        return False
    # 簇统计：不计虚拟面节点
    sizes = {}
    for i in range(n):
        r = uf.find(i)
        if r in (sL, sR) or uf.find(sL) == r or uf.find(sR) == r:
            continue  # 与面连通的实体不算独立簇（属于导通路径）
        sizes[r] = sizes.get(r, 0) + 1
    if not sizes:
        return False, 0.0, 0.0
    max_frac = max(sizes.values()) / n
    iso_frac = sum(1 for v in sizes.values() if v == 1) / n
    return False, float(max_frac), float(iso_frac)


# ---------------------------------------------------------------------------
# 泛化 3：任意周期轴的覆盖率（sph-pt 通用 min-image；seg-pt 用 shifts 枚举）
# ---------------------------------------------------------------------------

def min_image_dists(P1, P2, periodic_axes, box):
    """两位置差向量的每维最小镜像距离（(...,3)）：非周期轴 |d|，周期轴 min(|d|, box-|d|)。"""
    d = np.abs(P1 - P2)
    for ax in periodic_axes:
        d[..., ax] = np.minimum(d[..., ax], box - d[..., ax])
    return d


def coverage_generic(Pa, Qa, r_seg, Ca, r_sph, K, rng, half, delta_cov,
                     shifts, periodic_axes, dim=3, use_kdtree=True,
                     spacing=250.0, pts=None):
    """覆盖率：K 个随机检测点被任一实体覆盖（表面距 ≤ delta_cov）的比例。

    dim=2：检测点 z 固定 0（面内覆盖问题）。
    pts: 外部注入检测点（(K,3) 数组）时使用之（测试/解析验证用）；None 时 rng 生成。
    sph-pt: 通用 min-image（周期轴逐维 min(|d|, box-|d|)，与 shifts 枚举等价）；
    seg-pt: vk.seg_sph_dist_shifts（shifts 由 make_periodic_shifts 生成，天然任意轴）。
    """
    if pts is None:
        if dim == 2:
            pts = np.column_stack([rng.uniform(-half, half, size=(K, 2)),
                                   np.zeros(K)])
        else:
            pts = rng.uniform(-half, half, size=(K, 3))
    K = len(pts)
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
        cand = _candidate_pairs_generic(
            np.concatenate(samp_pts), np.concatenate(samp_own),
            rmax, half, delta_cov, periodic_axes, spacing, cell)
    else:
        n = n_ent + K
        i, j = np.triu_indices(n, k=1)
        cand = np.stack([i, j], axis=1)
    covered = np.zeros(K, dtype=bool)
    if len(cand):
        a, b = cand[:, 0], cand[:, 1]
        pe = (a < n_ent) & (b >= n_ent)
        if pe.any():
            aa, bb = a[pe], b[pe]
            j_pt = bb - n_ent
            isa = aa < n_seg
            ms = ~isa
            if ms.any():
                i_sph = aa[ms]
                d = min_image_dists(Ca[i_sph], pts[j_pt[ms]], periodic_axes, box)
                dist = np.sqrt((d * d).sum(axis=1))
                hit = dist - np.asarray(r_sph)[i_sph] <= delta_cov
                covered[j_pt[ms][hit]] = True
            mg = isa
            if mg.any():
                i_seg = aa[mg]
                d = vk.seg_sph_dist_shifts(Pa[i_seg], Qa[i_seg], pts[j_pt[mg]],
                                           np.asarray(r_seg)[i_seg], 0.0, shifts)
                hit = d <= delta_cov
                covered[j_pt[mg][hit]] = True
    return float(covered.mean())


# ---------------------------------------------------------------------------
# 统计：500 次样本 → 均值 / CI / 直方图
# ---------------------------------------------------------------------------

def _hist(samples, bins, lo=0.0, hi=1.0):
    counts, edges = np.histogram(samples, bins=bins, range=(lo, hi))
    return {'counts': counts.astype(int).tolist(),
            'edges': [float(e) for e in edges]}


def summarize_binary(samples, hist_bins=20, z=1.96):
    """二值样本（导通 0/1）→ p_hat + Wilson 95% CI + 命中计数。"""
    samples = np.asarray(samples, dtype=int)
    n = len(samples)
    k = int(samples.sum())
    return {'kind': 'binary', 'n_mc': n, 'n_hit': k,
            'p_hat': k / n, 'ci95': vk.wilson_ci(k, n, z),
            'hist': _hist(samples, hist_bins)}


def summarize_continuous(samples, hist_bins=20, z=1.96):
    """连续样本（覆盖率/簇占比）→ 均值 + 正态近似 95% CI + 直方图。"""
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    mean = float(samples.mean())
    se = float(samples.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    return {'kind': 'continuous', 'n_mc': n,
            'mean': mean, 'ci95': [max(0.0, mean - z * se), min(1.0, mean + z * se)],
            'hist': _hist(samples, hist_bins)}


# ---------------------------------------------------------------------------
# 问题规格解析与求解器
# ---------------------------------------------------------------------------

_VALID_FACE = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')


def parse_spec(spec):
    """校验并规范化问题规格。返回规范化 dict，错误抛 ValueError（中文信息）。"""
    out = {}
    dim = spec.get('dim', 3)
    if dim not in (2, 3):
        raise ValueError('dim 只支持 2 或 3，收到 %r' % dim)
    if spec.get('box') is None:
        raise ValueError('box 必填（正数）')
    box = float(spec.get('box'))
    if box <= 0:
        raise ValueError('box 必须为正数')
    periodic = sorted(set(int(a) for a in spec.get('periodic', [])))
    if any(a < 0 or a > 2 for a in periodic):
        raise ValueError('periodic 轴必须在 {0,1,2} 内')
    if dim == 2 and any(a == 2 for a in periodic):
        raise ValueError('dim=2 时 z 轴固定 0，periodic 不能含 2')
    out['dim'], out['box'], out['periodic'] = dim, box, periodic

    entities = spec.get('entities')
    if not entities or not isinstance(entities, list):
        raise ValueError('entities 必须为非空列表')
    ents = []
    for i, e in enumerate(entities):
        t = e.get('type')
        if t not in ('seg', 'sph'):
            raise ValueError('entities[%d].type 必须为 seg 或 sph' % i)
        r = float(e.get('r', 30.0))
        if r <= 0:
            raise ValueError('entities[%d].r 必须为正数' % i)
        item = {'type': t, 'r': r}
        if 'len' in e and e['len'] is not None:
            if t != 'seg':
                raise ValueError('entities[%d]: 只有 seg 可以指定 len' % i)
            item['len'] = float(e['len'])
        elif t == 'seg':
            item['len'] = float(e.get('len', spec.get('cyl_len', 5000.0)))
        if 'count' in e and e['count'] is not None:
            item['count'] = int(e['count'])
            if item['count'] <= 0:
                raise ValueError('entities[%d].count 必须为正整数' % i)
        if 'frac' in e and e['frac'] is not None:
            item['frac'] = float(e['frac'])
            if not (0.0 < item['frac'] < 1.0):
                raise ValueError('entities[%d].frac 必须在 (0,1) 内' % i)
        if 'count' not in item and 'frac' not in item:
            raise ValueError('entities[%d] 必须给 count 或 frac' % i)
        if 'count' in item and 'frac' in item:
            raise ValueError('entities[%d] 不能同时给 count 和 frac' % i)
        ents.append(item)
    out['entities'] = ents

    grid = spec.get('grid')
    if grid is not None:
        var = grid.get('var')
        if var not in ('phi', 'count'):
            raise ValueError('grid.var 必须为 phi 或 count')
        values = [float(v) for v in grid.get('values', [])]
        if not values or any(v <= 0 for v in values):
            raise ValueError('grid.values 必须为正数列表')
        if var == 'phi' and any(v >= 1.0 for v in values):
            raise ValueError('grid.var=phi 时 values 必须在 (0,1) 内（体积/面积分数）')
        ei = int(grid.get('entity', 0))
        if not (0 <= ei < len(ents)):
            raise ValueError('grid.entity 越界')
        if var == 'phi':
            if 'frac' not in ents[ei]:
                raise ValueError('grid.var=phi 时 grid.entity 必须用 frac 定义')
        else:
            if 'frac' in ents[ei]:
                raise ValueError('grid.var=count 时 grid.entity 不能用 frac（数量由网格给定）')
            # count 可作初始值（被网格值覆盖）
        out['grid'] = {'var': var, 'values': values, 'entity': ei}
    else:
        for i, ent in enumerate(ents):
            if 'count' not in ent:
                raise ValueError('entities[%d]: 无 grid 时必须用 count（frac 需配合 grid.var=phi）' % i)
        out['grid'] = None
    if out['grid'] is not None:
        gi = out['grid']['entity']
        for i, ent in enumerate(ents):
            if i != gi and 'count' not in ent:
                raise ValueError('entities[%d]: grid 模式下非 grid.entity 实体必须用 count（只有 grid.entity 用 frac）' % i)

    target = spec.get('target')
    if not target or 'type' not in target:
        raise ValueError('target.type 必填：cond / coverage / cluster')
    ttype = target['type']
    if ttype not in ('cond', 'coverage', 'cluster'):
        raise ValueError('target.type 必须为 cond / coverage / cluster')
    tgt = {'type': ttype}
    if ttype == 'cond':
        faces = target.get('faces')
        if not faces or 'A' not in faces or 'B' not in faces:
            raise ValueError('target.faces 必须含 A 与 B 两组面')
        for grp in ('A', 'B'):
            fs = [str(f) for f in faces[grp]]
            for f in fs:
                if f not in _VALID_FACE:
                    raise ValueError('target.faces.%s 含非法面 %r（合法：x-/x+/y-/y+/z-/z+）' % (grp, f))
            tgt[grp] = fs
    elif ttype == 'coverage':
        tgt['K'] = int(target.get('K', 500))
        if tgt['K'] <= 0:
            raise ValueError('target.K 必须为正整数')
        tgt['delta_cov'] = float(target.get('delta_cov', 0.0))
    if 'threshold' in target and target['threshold'] is not None:
        tgt['threshold'] = float(target['threshold'])
        if not (0.0 < tgt['threshold'] <= 1.0):
            raise ValueError('target.threshold 必须在 (0,1] 内')
    out['target'] = tgt

    connect = spec.get('connect', {})
    delta = float(connect.get('delta', 0.0))
    if delta < 0:
        raise ValueError('connect.delta 必须 ≥ 0')
    out['delta'] = delta

    mc = spec.get('mc', {})
    out['n_mc'] = int(mc.get('n', 500))
    if out['n_mc'] <= 0:
        raise ValueError('mc.n 必须为正整数')
    out['seed'] = int(mc.get('seed', 20260816))
    out['seed_pts'] = mc.get('seed_pts', None)
    out['hist_bins'] = int(spec.get('output', {}).get('hist_bins', 20))
    out['name'] = spec.get('name', '未命名问题')
    return out


def _gen_entities(ents, ns, rng, box, dim, periodic):
    """按数量生成全部实体，返回 (Pa, Qa, r_seg, Ca, r_sph)。ns: 每实体数量列表。"""
    Pa, Qa, r_seg, Ca, r_sph = None, None, [], None, []
    for i, (ent, n) in enumerate(zip(ents, ns)):
        if ent['type'] == 'seg':
            if dim == 2:
                P, Q = vk.gen_config_2d(n, rng, box, ent['len'], kind='seg')
            else:
                P, Q = vk.gen_config(n, rng, box, ent['len'])
            if Pa is None:
                Pa, Qa = P, Q
                r_seg = [ent['r']] * n
            else:
                Pa = np.vstack([Pa, P]); Qa = np.vstack([Qa, Q])
                r_seg = r_seg + [ent['r']] * n
        else:
            if dim == 2:
                C = vk.gen_config_2d(n, rng, box, 0.0, radius=ent['r'], kind='sph')
            else:
                C = vk.gen_config_sph(n, rng, box, ent['r'])
            if Ca is None:
                Ca = C
            else:
                Ca = np.vstack([Ca, C])
            r_sph = r_sph + [ent['r']] * n
    if r_seg:
        r_seg = np.asarray(r_seg, dtype=float)
    else:
        r_seg = 0.0
    if r_sph:
        r_sph = np.asarray(r_sph, dtype=float)
    else:
        r_sph = 0.0
    return Pa, Qa, r_seg, Ca, r_sph


def _count_from_frac(ent, frac, box, dim):
    """按体积/面积分数换算实体数量。"""
    if dim == 3:
        vol_ent = (4.0 / 3.0) * math.pi * ent['r'] ** 3 if ent['type'] == 'sph' \
            else math.pi * ent['r'] ** 2 * ent['len']
        return int(round(frac * box ** 3 / vol_ent))
    area_ent = math.pi * ent['r'] ** 2 if ent['type'] == 'sph' \
        else 2.0 * ent['r'] * ent['len']
    return int(round(frac * box ** 2 / area_ent))


def run_solver(spec):
    """求解：网格 → n_mc 次 MC → 统计 → （可选）阈值反解。返回结果 dict。"""
    cfg = parse_spec(spec)
    dim, box, periodic = cfg['dim'], cfg['box'], cfg['periodic']
    half = box / 2.0
    shifts = vk.make_periodic_shifts(box, periodic)
    n_mc, seed = cfg['n_mc'], cfg['seed']
    seed_pts_eff = cfg['seed_pts'] if cfg['seed_pts'] is not None else seed + 999999
    target = cfg['target']
    delta = cfg['delta']

    # 每个网格点的固定实体数量（grid.entity 之外）
    grid = cfg['grid']
    gi = grid['entity'] if grid else 0
    fixed_ns = []
    for i, ent in enumerate(cfg['entities']):
        if grid is not None and i == gi:
            fixed_ns.append(None)
        else:
            fixed_ns.append(ent['count'])

    _FAX = {'x': 0, 'y': 1, 'z': 2}

    def parse_faces(fs):
        return [(_FAX[f[0]], -1 if f[1] == '-' else 1) for f in fs]

    def run_one_point(ns):
        rng = np.random.default_rng(seed)
        if target['type'] == 'coverage':
            rng_pts = np.random.default_rng(seed_pts_eff)
        if target['type'] == 'cluster':
            samples = np.empty((n_mc, 2))
        else:
            samples = np.empty(n_mc)
        if target['type'] == 'cond':
            fa, fb = parse_faces(target['A']), parse_faces(target['B'])
        for i in range(n_mc):
            Pa, Qa, r_seg, Ca, r_sph = _gen_entities(
                cfg['entities'], ns, rng, box, dim, periodic)
            if target['type'] == 'cond':
                samples[i] = is_conn_generic(
                    Pa, Qa, r_seg, Ca, r_sph, half, delta, shifts,
                    periodic, {'A': fa, 'B': fb})
            elif target['type'] == 'coverage':
                samples[i] = coverage_generic(
                    Pa, Qa, r_seg, Ca, r_sph, target['K'], rng_pts, half,
                    target['delta_cov'], shifts, periodic, dim)
            else:
                _, mf, iso = is_conn_generic(
                    Pa, Qa, r_seg, Ca, r_sph, half, delta, shifts,
                    periodic, {'A': [], 'B': []}, detail=True)
                samples[i] = (mf, iso)
        return samples

    points = []
    if grid is None:
        ns = [ent['count'] for ent in cfg['entities']]
        samples = run_one_point(ns)
        points.append(_pack_point(cfg, None, ns, samples))
    else:
        for gv in grid['values']:
            ns = list(fixed_ns)
            ent = cfg['entities'][gi]
            if grid['var'] == 'phi':
                ns[gi] = _count_from_frac(ent, gv, box, dim)
            else:
                ns[gi] = int(round(gv))
            samples = run_one_point(ns)
            points.append(_pack_point(cfg, gv, ns, samples))

    result = {'name': cfg['name'], 'dim': dim, 'box': box,
              'periodic': periodic, 'n_mc': n_mc, 'seed': seed,
              'target': target, 'grid': grid, 'points': points}
    thr = _threshold(cfg, points)
    if thr is not None:
        result['threshold'] = thr
    return result


def _pack_point(cfg, gv, ns, samples):
    """单档结果打包：样本 → 统计 + 直方图。"""
    target = cfg['target']
    t = target['type']
    if t == 'cond':
        stats = summarize_binary(samples, cfg['hist_bins'])
    elif t == 'coverage':
        stats = summarize_continuous(samples, cfg['hist_bins'])
    else:
        stats = summarize_continuous(samples[:, 0], cfg['hist_bins'])
        iso = summarize_continuous(samples[:, 1], cfg['hist_bins'])
    pt = {'n_entities': ns, 'stats': stats}
    if gv is not None:
        pt['x'] = gv
    if t == 'cluster':
        pt['iso'] = iso
    return pt


def _threshold(cfg, points):
    """阈值反解：p̂/mean 曲线线性插值到 target.threshold（默认 cond 0.9 / 其他 0.95）。"""
    target = cfg['target']
    if cfg['grid'] is None:
        return None
    tv = target.get('threshold', 0.9 if target['type'] == 'cond' else 0.95)
    xs = [p['x'] for p in points]
    if target['type'] == 'cluster':
        ys = [p['iso']['mean'] for p in points]  # 孤立占比
    elif target['type'] == 'coverage':
        ys = [p['stats']['mean'] for p in points]
    else:
        ys = [p['stats']['p_hat'] for p in points]
    for i in range(len(xs) - 1):
        if (ys[i] - tv) * (ys[i + 1] - tv) <= 0:
            # 平线恰好等于阈值：任意 x 都是解，取档中点（防除零）
            if ys[i + 1] == ys[i]:
                x_star = (xs[i] + xs[i + 1]) / 2.0
            else:
                t = (tv - ys[i]) / (ys[i + 1] - ys[i])
                x_star = xs[i] + t * (xs[i + 1] - xs[i])
            return {'x_name': cfg['grid']['var'], 'x_star': x_star,
                    'target': tv}
    return None
