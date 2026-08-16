# -*- coding: utf-8 -*-
"""输入与资源限制校验（modeling/validation.py）。

规则（docs/result-semantics.md 与 README 有对应说明）：
- Monte Carlo / Bootstrap / 置换检验等随机模拟：n 下限 500，默认 1000
- 确定性模型（方程/优化/回归/检验）：不机械重复 500 次；
  通过数值容差、多初值、参数扰动给出误差界/敏感性区间
- 缺依赖显式报错，禁止静默降级或伪造结果
"""
from .schema import ModelSpec, ModelSpecError, num, num_list

# ---- 资源限制常量 ----
MIN_N_MC = 500          # 随机模拟 n 下限
DEFAULT_N_MC = 1000     # 随机模拟默认 n
DEFAULT_SEED = 20260816
MAX_N_MC = 1000000      # 防滥用上限
DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_ITERS = 1000    # 迭代上限


def validate_simulation(sim, min_n=MIN_N_MC):
    """校验/规范化 simulation 配置。返回 (n, seed)。"""
    sim = sim or {}
    if not isinstance(sim, dict):
        raise ModelSpecError('simulation 必须是对象')
    if sim.get('enabled'):
        n = sim.get('n', DEFAULT_N_MC)
        n = int(num(n, 'simulation.n'))
        if n < min_n:
            raise ModelSpecError(
                '随机模拟次数 n=%d 低于下限 %d（蒙特卡洛/自助法要求 n ≥ %d）'
                % (n, min_n, min_n))
        if n > MAX_N_MC:
            raise ModelSpecError('simulation.n=%d 超过上限 %d' % (n, MAX_N_MC))
    else:
        n = 0
    seed = sim.get('seed', DEFAULT_SEED)
    if seed is None:
        seed = DEFAULT_SEED
    return n, int(seed)


def check_no_simulation(spec, min_n=MIN_N_MC):
    """确定性模型：不允许开启随机模拟（不机械重复 500 次）。
    若用户开了 simulation.enabled 且 n>=min_n，则忽略并记录警告；
    返回 (warnings, n) —— n 供参数扰动 MC 使用（可选）。"""
    if spec.sim_enabled:
        n, _ = validate_simulation(spec.simulation, min_n=min_n)
        return ['该模型为确定性求解，不执行 %d 次重复模拟；'
                '不确定性通过参数扰动/误差界表达' % n], n
    return [], 0


def require_param(spec, key, desc=None):
    if key not in spec.parameters:
        raise ModelSpecError('缺少参数 %s%s' % (key, ('（' + desc + '）') if desc else ''))
    return spec.parameters[key]


def require_data(spec, key, desc=None):
    if key not in spec.data:
        raise ModelSpecError('缺少数据 %s%s' % (key, ('（' + desc + '）') if desc else ''))
    return spec.data[key]


def check_equal_len(*pairs, name='数组'):
    """多数组等长校验。pairs = [(arr, 标签), ...]。"""
    if not pairs:
        return
    n = len(pairs[0][0])
    for arr, tag in pairs[1:]:
        if len(arr) != n:
            raise ModelSpecError('%s长度不一致：%s 有 %d 个，%s 有 %d 个'
                                 % (name, pairs[0][1], n, tag, len(arr)))


def check_finite_matrix(mat, name='矩阵'):
    if not isinstance(mat, (list, tuple)):
        raise ModelSpecError('%s 必须是二维数组' % name)
    rows = len(mat)
    for i, row in enumerate(mat):
        if len(row) != rows:
            raise ModelSpecError('%s 必须是方阵（第 %d 行长度 %d ≠ %d）'
                                 % (name, i, len(row), rows))
        for v in row:
            num(v, '%s[%d][%d]' % (name, i, row.index(v)))
    return rows
