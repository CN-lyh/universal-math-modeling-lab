# -*- coding: utf-8 -*-
"""模型模板（modeling/skeletons.py）：每个已实现模型一个真实可运行示例
+ 字段中文说明。前端 ModelSpec 编辑器按此渲染「示例」与「字段帮助」。
所有示例都是真实可求解的（有真实算法与测试背书）。
"""
from .schema import SCHEMA_VERSION

SEED = 20260816


def _base(mtype, question, simulation=False):
    return {
        'schema_version': SCHEMA_VERSION,
        'model_type': mtype,
        'question': question,
        'variables': [],
        'parameters': {},
        'data': {},
        'objective': {},
        'constraints': [],
        'simulation': {'enabled': simulation, 'n': 1000, 'seed': SEED},
    }


SKELETONS = {
    'geometry.monte_carlo': {
        'example': {
            **_base('geometry.monte_carlo',
                    '在 500×500×500 的空间中随机放置半径 30 的球形颗粒，'
                    '研究 x- 到 x+ 是否形成导电通路', simulation=True),
            'parameters': {
                'name': '球导电蒙特卡洛',
                'dim': 3, 'box': 500.0, 'periodic': [1, 2],
                'entities': [{'type': 'sph', 'r': 30.0, 'frac': 0.1}],
                'grid': {'var': 'phi', 'values': [0.05, 0.1, 0.15],
                         'entity': 0},
            },
            'target': {'type': 'cond', 'faces': {'A': ['x-'], 'B': ['x+']}},
        },
        'fields': {
            'parameters.dim': '维度：2 或 3',
            'parameters.box': '盒子边长（三维 500 即 500³ 空间）',
            'parameters.periodic': '周期边界轴（如 [1,2] 表示 y、z 轴周期）',
            'parameters.entities': '实体数组：[{"type":"sph","r":30,"count":50}] '
                                   '或 frac 体积分数；type ∈ sph/seg',
            'parameters.grid': '扫描网格：{"var":"phi","values":[...],"entity":0} '
                               '或 var="count" 数量网格',
            'target.type': 'cond（导通）/ coverage（覆盖率，需 K）/ '
                           'cluster（连通簇统计）',
            'target.faces': 'cond 专用：{"A":["x-"],"B":["x+"]} 两端面',
            'target.K': 'coverage 专用：检测点数量',
        },
    },
    'equation.univariate': {
        'example': {
            **_base('equation.univariate', '求方程 x² - 2 = 0 的根（黄金数验证）'),
            'parameters': {'f': 'x**2 - 2', 'x0': [1.0], 'bracket': [0, 2]},
        },
        'fields': {
            'parameters.f': '方程表达式 f(x)（支持 x**2、sin(x)、exp(x)、pi、e）',
            'parameters.x0': '初值数组（多初值自动使用）',
            'parameters.bracket': '可选：根区间 [a, b]（brentq 更稳）',
            'parameters.tolerance': '可选：求解容差（默认 1e-10）',
        },
    },
    'equation.nonlinear': {
        'example': {
            **_base('equation.nonlinear', '求单位圆与直线 x=y 的交点'),
            'parameters': {'F': ['x**2 + y**2 - 1', 'x - y'], 'x0': [1.0, 1.0]},
        },
        'fields': {
            'parameters.F': '方程组表达式数组（每个元素一个方程 = 0）',
            'parameters.x0': '初值数组，长度=变量数',
        },
    },
    'ode.ivp': {
        'example': {
            **_base('ode.ivp', '指数增长模型 dx/dt = 0.3x，x(0)=1，t∈[0,10]'),
            'parameters': {'rhs': '0.3*x', 't0': 0.0, 't1': 10.0, 'x0': [1.0]},
        },
        'fields': {
            'parameters.rhs': '右侧表达式 dx/dt（多元用数组；支持参数 p 参与）',
            'parameters.params': '可选：参数字典，如 {"p": 0.3}（参与敏感性分析）',
            'parameters.t0/t1': '求解时间区间',
            'parameters.x0': '初值数组',
            'parameters.rtol/atol': '可选：求解容差（默认 1e-6/1e-9）',
        },
    },
    'optimization.linear': {
        'example': {
            **_base('optimization.linear', '最大化利润 3x+2y，受 x+y≤4, x+3y≤6, x,y≥0'),
            'objective': {'type': 'max', 'coeffs': [3, 2]},
            'constraints': [
                {'type': '<=', 'coeffs': [1, 1], 'rhs': 4},
                {'type': '<=', 'coeffs': [1, 3], 'rhs': 6},
                {'type': 'bounds', 'lo': [0, 0], 'hi': [None, None]},
            ],
        },
        'fields': {
            'objective.type': 'min 或 max',
            'objective.coeffs': '目标系数数组 c（长度=变量数）',
            'constraints[].type': '<= / >= / == / bounds',
            'constraints[].coeffs': '约束系数行',
            'constraints[].rhs': '约束右端常数',
        },
    },
    'optimization.milp': {
        'example': {
            **_base('optimization.milp', '0-1 背包：容量 50，三件物品'
                                         '（价值 60/100/120，重量 10/20/30）'),
            'objective': {'type': 'max', 'coeffs': [60, 100, 120],
                          'integrality': [1, 1, 1]},
            'constraints': [
                {'type': '<=', 'coeffs': [10, 20, 30], 'rhs': 50},
                {'type': 'bounds', 'lo': [0, 0, 0], 'hi': [1, 1, 1]},
            ],
        },
        'fields': {
            'objective.integrality': '逐变量：0=连续 1=整数 2=非负整数',
            'objective.coeffs': '目标系数（其余同线性规划）',
        },
    },
    'optimization.nonlinear': {
        'example': {
            **_base('optimization.nonlinear', '最小化 x1² + x2²（圆内最小点）'),
            'objective': {'type': 'min', 'f_expr': 'x1**2 + x2**2',
                          'vars': ['x1', 'x2']},
            'parameters': {'x0': [1.0, 1.0]},
            'constraints': [{'type': '<=', 'f_expr': 'x1**2 + x2**2 - 4'}],
        },
        'fields': {
            'objective.f_expr': '目标函数表达式（sympy 语法，自动微分）',
            'objective.vars': '变量名数组',
            'parameters.x0': '初值数组',
            'constraints[].f_expr': '约束表达式：<=0 / >=0 / =0',
        },
    },
    'regression.linear': {
        'example': {
            **_base('regression.linear', '身高-体重线性回归（示例数据）'),
            'data': {
                'X': [[150], [160], [170], [180], [190], [155], [165], [175]],
                'y': [45, 52, 62, 71, 80, 48, 58, 67],
                'x_new': [[165], [175]],
            },
        },
        'fields': {
            'data.X': '自变量矩阵 N×k（k=1 为一元回归）',
            'data.y': '因变量数组 N',
            'data.x_new': '可选：预测点（输出均值 CI 与预测区间）',
            'simulation.enabled': '开启后 Bootstrap ≥500 复验系数区间',
        },
    },
    'regression.logistic': {
        'example': {
            **_base('regression.logistic', '学习时长对考试通过概率的 Logistic 回归'),
            'data': {
                'X': [[2], [3], [4], [5], [6], [7], [8], [9],
                      [2.5], [3.5], [4.5], [5.5], [6.5], [7.5], [8.5], [1.5]],
                'y': [0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0],
            },
        },
        'fields': {
            'data.X': '自变量矩阵（可多列）',
            'data.y': '二值因变量（0/1）',
        },
    },
    'statistics.inference': {
        'example': {
            **_base('statistics.inference', '两组样本均值是否显著不同（Welch t 检验）'),
            'parameters': {'test': 't_two', 'mu': 0.0},
            'data': {'x1': [5.1, 5.2, 5.0, 5.3, 5.1, 5.4, 5.2],
                     'x2': [4.8, 4.9, 5.0, 4.7, 4.9, 4.8, 4.6]},
        },
        'fields': {
            'parameters.test': 't_one / t_two / t_paired / z_one / '
                               'chi2_indep / chi2_goodness',
            'parameters.mu': '原假设均值（t_one/z_one）',
            'parameters.sigma': 'z_one 专用：总体标准差',
            'data.x/x1/x2': '样本数组（t_two 需 x1、x2）',
            'data.table': 'chi2_indep 专用：列联表二维数组',
            'data.observed/expected': 'chi2_goodness 专用：观测/期望频数',
        },
    },
    'statistics.anova': {
        'example': {
            **_base('statistics.anova', '三种肥料对产量的影响（单因素 ANOVA）'),
            'data': {
                'groups': [[20.1, 19.8, 21.2, 20.5, 20.9],
                           [22.3, 21.9, 22.6, 22.0, 22.4],
                           [19.5, 19.9, 20.2, 19.7, 20.0]],
            },
        },
        'fields': {
            'data.groups': '≥2 组样本数组（每组一个数组）',
        },
    },
    'simulation.bootstrap': {
        'example': {
            **_base('simulation.bootstrap', '样本均值的 Bootstrap 置信区间',
                    simulation=True),
            'parameters': {'mode': 'bootstrap', 'statistic': 'mean'},
            'data': {'x': [5.1, 5.2, 5.0, 5.3, 5.1, 5.4, 5.2, 4.9,
                           5.0, 5.3, 5.1, 5.2, 5.5, 4.8, 5.2]},
        },
        'fields': {
            'parameters.mode': 'bootstrap（重采样）/ permutation（置换检验，'
                               '需 data.y）/ mc_estimate',
            'parameters.statistic': 'mean / median / prop / std',
            'data.x': '样本数组（permutation 时还需 data.y）',
            'simulation.n': '重采样次数（≥500，默认 1000）',
            'simulation.seed': '随机种子（复现用）',
        },
    },
}


def skeleton(model_type):
    """→ {example, fields}；未知类型返回 None。"""
    return SKELETONS.get(model_type)
