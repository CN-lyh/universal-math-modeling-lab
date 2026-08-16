# -*- coding: utf-8 -*-
"""通用答题引擎 CLI（run_problem.py）：读 JSON 问题定义 → 500 次 MC → 报告。

用法：
  python run_problem.py problem.json            # 输出到 output/（问题名）
  python run_problem.py problem.json -o out/    # 指定输出目录
  python run_problem.py -                         # 从 stdin 读 JSON

问题定义（JSON，schema 详见 README）：
{
  "name": "示例：球形颗粒导电",
  "dim": 3,                          // 2 或 3（dim=2 时 z 固定 0）
  "box": 500.0,                      // 盒边长（周期轴方向取模）
  "periodic": [1, 2],                // 周期边界轴子集，可为 [0],[0,1],[0,1,2],[] 等
  "entities": [
    {"type": "sph", "r": 30.0, "count": 100},          // 固定数量
    {"type": "seg", "r": 15.0, "len": 200.0, "frac": 0.1}  // 或体积分数（grid.var=phi 时）
  ],
  "grid": {"var": "phi", "values": [0.01, 0.02, ...], "entity": 0},  // 可选；无 grid 单次实验
  "target": {"type": "cond", "faces": {"A": ["x-"], "B": ["x+"]}},
  // 或 {"type": "coverage", "K": 500, "delta_cov": 0.0}
  // 或 {"type": "cluster"}
  "connect": {"delta": 1.8},         // 接触判定阈值（表面距 ≤ delta 视为接触）
  "mc": {"n": 500, "seed": 20260816},
  "output": {"hist_bins": 20}
}
"""
import argparse
import json
import os
import sys

import generic_kernel as gk
import report


def main():
    ap = argparse.ArgumentParser(description='通用答题引擎：随机模拟类问题的参数化求解')
    ap.add_argument('problem', help='问题 JSON 文件路径（或 - 从 stdin 读）')
    ap.add_argument('-o', '--out', default=None, help='输出目录（默认 output/<问题名>/）')
    args = ap.parse_args()

    if args.problem == '-':
        spec = json.load(sys.stdin)
    else:
        with open(args.problem, 'r', encoding='utf-8') as f:
            spec = json.load(f)

    # 校验（parse_spec 抛 ValueError 带中文信息）
    cfg = gk.parse_spec(spec)

    out_dir = args.out or os.path.join('output', _safe(cfg['name']))
    print('求解：%s' % cfg['name'])
    print('  实体: %s' % [(e['type'], e.get('count'), e.get('frac'), e['r']) for e in cfg['entities']])
    print('  grid: %s  目标: %s' % (cfg['grid'], cfg['target']['type']))
    result = gk.run_solver(spec)
    files = report.write_report(result, out_dir)
    # 控制台摘要（ASCII 安全；完整报告在 txt）
    print('\n求解完成，输出：')
    for f in files:
        print('  %s' % f)
    print('\n--- 控制台摘要 ---')
    for p in result['points']:
        st = p['stats']
        if cfg['grid']:
            xv = p.get('x')
            tag = ('phi=%.4f' % xv) if cfg['grid']['var'] == 'phi' else ('n=%d' % int(xv))
        else:
            tag = 'single'
        val = st['p_hat'] if st['kind'] == 'binary' else st['mean']
        print('  %-12s %8.4f  ci=%s' % (tag, val, ['%.4f,%.4f' % tuple(st['ci95'])]))
    thr = result.get('threshold')
    if thr:
        print('\n阈值反解: %s* = %.6f (达到 %.3f)' % (thr['x_name'], thr['x_star'], thr['target']))
    print('\n完整报告（含直方图）见: %s' % files[0])


def _safe(name):
    for ch in '\\/:*?"<>|':
        name = name.replace(ch, '_')
    return name


if __name__ == '__main__':
    main()
