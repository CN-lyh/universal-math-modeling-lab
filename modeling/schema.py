# -*- coding: utf-8 -*-
"""统一数据模型（modeling/schema.py）：ModelSpec（输入）与 ResultSpec（输出）。

- ModelSpec：所有模型类型的统一输入结构（schema_version 1.0）
- ResultSpec：所有模型类型的统一输出结构

区间/误差语义（禁止混用，详见 docs/result-semantics.md）：
- confidence_interval   统计置信区间（回归、检验、Monte Carlo）
- prediction_interval   预测区间（回归）
- numerical_error_bound 数值误差界（方程、ODE 的离散/收敛误差）
- sensitivity_range     敏感性区间（参数扰动导致的解变化范围）
- optimality_gap        优化最优性间隙（LP/MILP/NLP）
"""
import json
import math
import numbers
from collections import OrderedDict

SCHEMA_VERSION = '1.0'

# 区间类型常量
INTERVAL_TYPES = (
    'confidence_interval',      # 统计置信区间
    'prediction_interval',      # 预测区间
    'numerical_error_bound',    # 数值误差界
    'sensitivity_range',        # 敏感性区间
    'optimality_gap',           # 最优性 gap
)

# 模型状态
STATUS_IMPLEMENTED = 'implemented'
STATUS_EXPERIMENTAL = 'experimental'
STATUS_UNSUPPORTED = 'unsupported'
STATUS_MISSING_DEP = 'missing_dependency'

# 运行结果状态
RESULT_OK = 'solved'
RESULT_ERROR = 'error'


class ModelSpecError(ValueError):
    """ModelSpec 结构/值非法。"""


class _Field:
    """字段声明：必填/类型/默认值。"""

    def __init__(self, types=None, default=None, required=False, desc=''):
        self.types = types if isinstance(types, tuple) else (types,)
        self.default = default
        self.required = required
        self.desc = desc


_MODELSPEC_FIELDS = OrderedDict([
    ('schema_version', _Field(types=str, default=SCHEMA_VERSION)),
    ('model_type', _Field(types=str, required=True, desc='注册表中的模型类型，如 equation.univariate')),
    ('question', _Field(types=str, default='', desc='自然语言问题描述（可空，用于可核验展示）')),
    ('variables', _Field(types=(list, tuple), default=[], desc='决策/未知变量名列表')),
    ('parameters', _Field(types=dict, default={}, desc='模型参数（数值、初值、边界等）')),
    ('data', _Field(types=dict, default={}, desc='输入数据（样本、序列、距离矩阵等）')),
    ('objective', _Field(types=dict, default={}, desc='目标函数（优化类）')),
    ('constraints', _Field(types=(list, tuple), default=[], desc='约束列表（优化类）')),
    ('simulation', _Field(types=dict, default={}, desc='随机模拟配置 {enabled,n,seed}')),
    ('target', _Field(types=dict, default=None, desc='几何模拟目标（geometry.monte_carlo 专用）')),
])


class ModelSpec:
    """统一输入。字段语义见 _MODELSPEC_FIELDS。"""

    __slots__ = tuple(_MODELSPEC_FIELDS.keys())

    def __init__(self, **kw):
        for name, f in _MODELSPEC_FIELDS.items():
            setattr(self, name, f.default if kw.get(name) is None else kw.get(name))

    # ---------- 序列化 ----------
    def to_dict(self):
        d = OrderedDict()
        for name in _MODELSPEC_FIELDS:
            d[name] = getattr(self, name)
        return d

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise ModelSpecError('ModelSpec 必须是 JSON 对象')
        return cls(**d)

    # ---------- 校验 ----------
    def validate(self):
        """基础结构校验（模型专属校验在各适配器 validate()）。"""
        for name, f in _MODELSPEC_FIELDS.items():
            val = getattr(self, name)
            if f.required and val in (None, '', [], {}):
                raise ModelSpecError('缺少必填字段: %s（%s）' % (name, f.desc))
            if f.types and val is not None and val != '' and not isinstance(val, f.types):
                raise ModelSpecError(
                    '字段 %s 类型应为 %s，实际 %s'
                    % (name, '/'.join(t.__name__ for t in f.types), type(val).__name__))
        if self.schema_version != SCHEMA_VERSION:
            raise ModelSpecError(
                'schema_version 应为 %s，实际 %r' % (SCHEMA_VERSION, self.schema_version))
        self._validate_simulation()

    def _validate_simulation(self):
        sim = self.simulation or {}
        if not isinstance(sim, dict):
            raise ModelSpecError('simulation 必须是对象')
        for key in ('enabled', 'n', 'seed'):
            if key not in sim:
                continue
            val = sim[key]
            if key == 'enabled':
                if not isinstance(val, bool):
                    raise ModelSpecError('simulation.enabled 必须是布尔值')
            elif isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ModelSpecError('simulation.%s 类型非法' % key)
        if 'n' in sim and isinstance(sim['n'], (int, float)):
            if int(sim['n']) != sim['n'] or sim['n'] < 1:
                raise ModelSpecError('simulation.n 必须是正整数')

    # ---------- 便捷 ----------
    @property
    def sim_n(self):
        sim = self.simulation or {}
        return sim.get('n', 0)

    @property
    def sim_seed(self):
        sim = self.simulation or {}
        return sim.get('seed')

    @property
    def sim_enabled(self):
        sim = self.simulation or {}
        return bool(sim.get('enabled', False))

    def json(self, indent=2):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class ResultSpec:
    """统一输出。适配器通过 builder 方法填充，字段见 docs/result-semantics.md。"""

    __slots__ = (
        'schema_version', 'model_type', 'status', 'estimate',
        'confidence_interval', 'prediction_interval', 'numerical_error_bound',
        'sensitivity_range', 'optimality_gap',
        'diagnostics', 'assumptions', 'warnings', 'evidence', 'error',
        'model_name', 'run_time_sec',
    )

    def __init__(self, model_type):
        self.schema_version = SCHEMA_VERSION
        self.model_type = model_type
        self.status = RESULT_OK
        self.estimate = None
        self.confidence_interval = None        # {'value','lower','upper','level','method'}
        self.prediction_interval = None        # {'value','lower','upper','level'}
        self.numerical_error_bound = None      # {'value','method','tolerance'}
        self.sensitivity_range = None          # {'variable','range','method'}
        self.optimality_gap = None             # {'value','bound','method'}
        self.diagnostics = None                # dict：模型专属诊断
        self.assumptions = []                  # [str]
        self.warnings = []                     # [str]
        self.evidence = None                   # dict：可核验依据
        self.error = None                      # {'kind','message'}
        self.model_name = None
        self.run_time_sec = None

    # ---------- builder ----------
    def fail(self, kind, message):
        self.status = RESULT_ERROR
        self.error = {'kind': kind, 'message': message}
        return self

    def set_estimate(self, value, unit=None, label=None):
        self.estimate = {'value': value, 'unit': unit, 'label': label}
        return self

    def set_ci(self, value, lower, upper, level=0.95, method=''):
        self.confidence_interval = {
            'value': value, 'lower': lower, 'upper': upper,
            'level': level, 'method': method}
        return self

    def set_pi(self, value, lower, upper, level=0.95):
        self.prediction_interval = {
            'value': value, 'lower': lower, 'upper': upper, 'level': level}
        return self

    def set_neb(self, value, method='', tolerance=None):
        """数值误差界（方程的残差/收敛误差、ODE 离散误差）。"""
        self.numerical_error_bound = {
            'value': value, 'method': method, 'tolerance': tolerance}
        return self

    def set_sens(self, variable, lo, hi, method='', note=''):
        self.sensitivity_range = {
            'variable': variable, 'lower': lo, 'upper': hi,
            'method': method, 'note': note}
        return self

    def set_gap(self, value, bound=None, method=''):
        self.optimality_gap = {'value': value, 'bound': bound, 'method': method}
        return self

    def set_diag(self, **kw):
        self.diagnostics = kw
        return self

    def add_assumption(self, text):
        self.assumptions.append(text)
        return self

    def add_warning(self, text):
        self.warnings.append(text)
        return self

    def set_evidence(self, **kw):
        self.evidence = kw
        return self

    # ---------- 序列化 ----------
    def to_dict(self):
        d = OrderedDict()
        for slot in self.__slots__:
            d[slot] = getattr(self, slot)
        return d

    def json(self, indent=2):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def num(value, name='参数'):
    """校验为有限数值并返回 float。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Number):
        raise ModelSpecError('%s 必须是数值' % name)
    v = float(value)
    if not math.isfinite(v):
        raise ModelSpecError('%s 不是有限数值' % name)
    return v


def num_list(values, name='参数', min_len=0):
    if not isinstance(values, (list, tuple)):
        raise ModelSpecError('%s 必须是数值数组' % name)
    out = [num(v, name) for v in values]
    if len(out) < min_len:
        raise ModelSpecError('%s 至少需要 %d 个值' % (name, min_len))
    return out
