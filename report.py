# -*- coding: utf-8 -*-
"""报告生成器（report.py）：run_solver 结果 → 文本报告 + matplotlib PNG。

- render_text(result) -> str：问题参数、每档统计（均值 / 95%CI / 命中数）、阈值反解
- render_png(result, path)：主曲线图（均值±CI + 阈值线 + x*）+ 每档分布直方图
所有文本输出 UTF-8（写文件）；控制台打印避免依赖 locale。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 中文字体候选：Windows（Microsoft YaHei / SimHei）→ Linux Docker 镜像
# （Noto Sans CJK SC，由 Dockerfile 安装 fonts-noto-cjk）
for _f in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'):
    try:
        plt.rcParams['font.sans-serif'] = [_f]
        plt.rcParams['axes.unicode_minus'] = False
        break
    except Exception:
        continue

_PTYPE = {'cond': '导通概率', 'coverage': '覆盖率', 'cluster': '连通簇统计'}


def _fmt_ci2(ci):
    if ci is None:
        return 'N/A'
    lo, hi = ci
    return '[%.4f, %.4f]' % (lo, hi)


def _stat_value(st):
    return st['p_hat'] if st['kind'] == 'binary' else st['mean']


def render_text(result):
    """文本报告（UTF-8 字符串，写文件用）。"""
    L = []
    L.append('=' * 72)
    L.append('问题：%s' % result['name'])
    L.append('=' * 72)
    L.append('维度 dim=%d   盒长 box=%s   周期轴 periodic=%s' % (
        result['dim'], result['box'], result['periodic']))
    L.append('MC 次数 n_mc=%d   种子 seed=%d' % (result['n_mc'], result['seed']))
    tgt = result['target']
    L.append('目标：%s（%s）' % (_PTYPE.get(tgt['type'], tgt['type']), tgt['type']))
    if tgt['type'] == 'cond':
        L.append('  面集合 A=%s  B=%s' % (tgt.get('A'), tgt.get('B')))
    elif tgt['type'] == 'coverage':
        L.append('  检测点 K=%d   覆盖阈值 delta_cov=%s' % (tgt['K'], tgt.get('delta_cov', 0)))
    L.append('')
    grid = result['grid']
    xname = '体积分数 φ' if grid and grid['var'] == 'phi' else ('实体数量 n' if grid else None)
    if grid:
        L.append('%s：' % xname)
        L.append('  %-16s %-10s %-22s %s' % ('x', '实体数', '均值（95%CI）', '直方图'))
    for p in result['points']:
        st = p['stats']
        if grid:
            xv = p.get('x')
            tag = ('φ=%.4f' % xv) if grid['var'] == 'phi' else ('n=%d' % int(xv))
        else:
            tag = '单次实验'
        val = _stat_value(st)
        ci = _fmt_ci2(st['ci95'])
        extra = ''
        if st['kind'] == 'binary':
            extra = '（命中 %d/%d）' % (st['n_hit'], st['n_mc'])
        if tgt['type'] == 'cluster':
            iso = p['iso']
            extra = '  [孤立占比 %s %s]' % ('%.4f' % iso['mean'], _fmt_ci2(iso['ci95']))
        ne = p['n_entities']
        ne_s = str(ne[0]) if isinstance(ne, list) and len(ne) == 1 else str(ne)
        L.append('  %-16s %-10s %-22s %s%s' % (
            tag, ne_s, '%.4f %s' % (val, ci), extra, ''))
    thr = result.get('threshold')
    if thr:
        L.append('')
        L.append('阈值反解：%s 达到 %.3f 的临界值 → %s = %.6f' % (
            xname, thr['target'], thr['x_name'], thr['x_star']))
    L.append('')
    L.append('说明：二值目标用 Wilson 95% CI；连续目标用正态近似 95% CI；')
    L.append('每档 MC 同种子可复现；覆盖率检测点种子独立派生（seed+999999）。')
    L.append('=' * 72)
    return '\n'.join(L)


def render_png(result, path):
    """结果 → PNG。多子图：主曲线图 + 每档分布直方图。"""
    points = result['points']
    grid = result['grid']
    tgt = result['target']
    n_pts = len(points)
    n_hist = max(n_pts, 1)
    fig = plt.figure(figsize=(6.4 * (1 if n_hist == 1 else 2), 3.2 * (1 + n_hist)))
    gs = fig.add_gridspec(1 + n_hist, 1, height_ratios=[1.4] + [1.0] * n_hist,
                          hspace=0.45)

    # ---- 主曲线图（grid 存在时）----
    ax0 = fig.add_subplot(gs[0])
    if grid and n_pts > 1:
        xs = [p['x'] for p in points]
        vals = [_stat_value(p['stats']) for p in points]
        # yerr 上/下段 clamp ≥ 0：p_hat 全 0/1 时 Wilson CI 端点存在 ±1e-16 级
        # 浮点越界（如上界 0.9999999999999999 < 1.0），matplotlib 会拒绝负 yerr
        lo = [max(0.0, v - c[0]) for v, c in zip(vals, [p['stats']['ci95'] for p in points])]
        hi = [max(0.0, c[1] - v) for v, c in zip(vals, [p['stats']['ci95'] for p in points])]
        ax0.errorbar(xs, vals, yerr=[lo, hi], fmt='o-', capsize=4,
                     label='均值（95%CI）')
        thr = result.get('threshold')
        if thr:
            ax0.axhline(thr['target'], color='gray', ls='--', lw=1)
            ax0.axvline(thr['x_star'], color='red', ls='--', lw=1)
            ax0.annotate('x* = %.4g' % thr['x_star'], xy=(thr['x_star'], thr['target']),
                         xytext=(8, -12), textcoords='offset points', color='red')
        xlab = '体积分数 φ' if grid['var'] == 'phi' else '实体数量 n'
        ax0.set_xlabel(xlab)
        ax0.set_ylabel(_PTYPE.get(tgt['type'], tgt['type']))
        ax0.set_title('%s（%s）  n_mc=%d' % (result['name'], _PTYPE.get(tgt['type'], tgt['type']),
                                            result['n_mc']))
        ax0.grid(alpha=0.3)
    else:
        st = points[0]['stats']
        val = _stat_value(st)
        ci = st['ci95']
        ax0.text(0.5, 0.6, '均值 = %.4f\n95%% CI = [%.4f, %.4f]' % (val, ci[0], ci[1]),
                 transform=ax0.transAxes, ha='center', va='center', fontsize=14)
        ax0.text(0.5, 0.25, '%s  n_mc=%d' % (_PTYPE.get(tgt['type'], tgt['type']), result['n_mc']),
                 transform=ax0.transAxes, ha='center', va='center', fontsize=11)
        ax0.axis('off')

    # ---- 每档直方图 ----
    for i, p in enumerate(points):
        ax = fig.add_subplot(gs[1 + i])
        st = p['stats']
        hist = st['hist']
        counts, edges = hist['counts'], hist['edges']
        centers = 0.5 * (np.array(edges[:-1]) + np.array(edges[1:]))
        ax.bar(centers, counts, width=np.diff(edges), alpha=0.7,
               edgecolor='black', linewidth=0.5)
        val = _stat_value(st)
        ax.axvline(val, color='red', ls='--', lw=1.2,
                   label='均值 %.4f' % val)
        if grid:
            xv = p.get('x')
            tag = 'φ=%.4f' % xv if grid['var'] == 'phi' else 'n=%d' % int(xv)
        else:
            tag = '单次实验'
        if st['kind'] == 'binary':
            tag += '  (命中 %d/%d)' % (st['n_hit'], st['n_mc'])
        if tgt['type'] == 'cluster':
            tag += '  孤立 %.4f' % p['iso']['mean']
        ax.set_title(tag, fontsize=10)
        ax.set_xlabel('样本值', fontsize=9)
        ax.set_ylabel('次数', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)


def write_report(result, out_dir):
    """文本报告（.txt） + PNG 全部写入 out_dir。返回文件路径列表。"""
    os.makedirs(out_dir, exist_ok=True)
    base = result['name']
    # 文件名安全化
    for ch in '\\/:*?"<>|':
        base = base.replace(ch, '_')
    txt = os.path.join(out_dir, base + '_report.txt')
    png = os.path.join(out_dir, base + '_hist.png')
    with open(txt, 'w', encoding='utf-8') as f:
        f.write(render_text(result))
    render_png(result, png)
    return [txt, png]
