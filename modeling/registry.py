# -*- coding: utf-8 -*-
"""模型注册表（modeling/registry.py）。

- Adapter：所有模型适配器的统一基类（固定协议，禁止为每个模型另立接口）
- Registry：注册/解析/能力矩阵生成

每个适配器必须实现：
    validate(spec)      -> 校验 ModelSpec，非法抛 ModelSpecError（中文信息）
    solve(spec)         -> ResultSpec
    summarize(result)   -> dict：前端答案卡片展示的数据（纯数据，可 JSON 序列化）
    diagnostics(result) -> dict：诊断指标（残差、R²、p 值等）
    plot(result)        -> dict：SVG 图元描述（前端原生渲染，无第三方图表库）
    report(result)      -> str：中文文本报告

统一输出中区间类型按 docs/result-semantics.md 区分：
confidence_interval / prediction_interval / numerical_error_bound /
sensitivity_range / optimality_gap —— 禁止全部返回泛化 95% CI。
"""
import importlib
import json
import os

from .schema import (STATUS_IMPLEMENTED, STATUS_EXPERIMENTAL,
                     STATUS_MISSING_DEP, STATUS_UNSUPPORTED)


class MissingDependencyError(RuntimeError):
    """适配器依赖缺失（缺依赖必须显式报错，不得静默降级/伪造结果）。"""


class Adapter:
    """模型适配器基类。子类覆盖元信息与 6 个接口方法。"""

    # ---- 元信息（子类必须覆盖） ----
    model_type = None            # 唯一注册键，如 'equation.univariate'
    display_name = ''            # 前端显示名
    category = ''                # 分类：equation/optimization/regression/statistics/simulation/network/geometry...
    status = STATUS_IMPLEMENTED  # implemented | experimental
    intervals = ()               # 该模型真实返回的区间类型（INTERVAL_TYPES 子集）
    dependencies = ()            # 可选依赖包名（base 依赖不计入）
    description = ''             # 中文说明
    default_spec = None          # 空 ModelSpec 模板（前端编辑器用）

    # ---- 运行协议 ----
    def validate(self, spec):
        raise NotImplementedError

    def solve(self, spec):
        raise NotImplementedError

    def summarize(self, result):
        """→ dict：答案卡片数据，如 {'解': 1.618, '残差': 1e-12}。"""
        raise NotImplementedError

    def diagnostics(self, result):
        """→ dict：诊断指标（区别于 summarize：如 R²、p 值、收敛迭代数）。"""
        raise NotImplementedError

    def plot(self, result):
        """→ dict：SVG 图元描述，{'kind': ..., 'series': [...], ...}。
        前端用原生 JS 渲染，不引入第三方图表库。"""
        return {'kind': 'none'}

    def report(self, result):
        """→ str：中文文本报告（可核验：数值来源、算法、假设、区间含义）。"""
        raise NotImplementedError

    # ---- 依赖检查 ----
    def require(self):
        """检查可选依赖；缺失抛 MissingDependencyError。"""
        for dep in self.dependencies:
            try:
                importlib.import_module(dep)
            except ImportError:
                raise MissingDependencyError(
                    '模型 %s 需要可选依赖 %s：请先安装（pip install "%s[all]" 或 pip install %s）'
                    % (self.model_type, dep, 'math-model-runner', dep))

    def check_status(self):
        """返回实际运行状态：依赖缺失 → missing_dependency。"""
        try:
            self.require()
        except MissingDependencyError:
            return STATUS_MISSING_DEP
        return self.status

    # ---- 便捷工具 ----
    def _result(self):
        from .schema import ResultSpec
        return ResultSpec(self.model_type)

    def _reject(self, spec, msg):
        from .schema import ModelSpecError
        raise ModelSpecError(msg)


class Registry:
    def __init__(self):
        self._adapters = {}
        self._aliases = {}

    def register(self, adapter_cls):
        ad = adapter_cls()
        key = ad.model_type
        if not key or key in self._adapters:
            raise ValueError('模型类型冲突或为空: %r' % key)
        self._adapters[key] = ad
        return ad

    def has(self, model_type):
        return model_type in self._adapters

    def get(self, model_type):
        """返回适配器；未注册抛 KeyError（中文信息）。"""
        ad = self._adapters.get(model_type)
        if ad is None:
            raise KeyError('未知模型类型: %s（可用类型见 /api/model-types）' % model_type)
        return ad

    def add_alias(self, alias, model_type):
        self._aliases[alias] = model_type

    def resolve(self, model_type):
        """别名/精确类型 → 适配器。"""
        if model_type in self._aliases:
            model_type = self._aliases[model_type]
        return self.get(model_type)

    def all(self):
        return sorted(self._adapters.values(), key=lambda a: a.model_type)

    def capabilities(self):
        """→ 能力矩阵（JSON 友好）。status 含依赖实际检查。"""
        rows = []
        for ad in self.all():
            rows.append({
                'model_type': ad.model_type,
                'display_name': ad.display_name,
                'category': ad.category,
                'status': ad.check_status(),
                'intervals': list(ad.intervals),
                'dependencies': list(ad.dependencies),
                'description': ad.description,
            })
        return {'schema_version': '1.0', 'models': rows}

    def dump_capabilities(self, path=None):
        """生成 modeling/capabilities.json。"""
        if path is None:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'capabilities.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.capabilities(), f, ensure_ascii=False, indent=2)
        return path

    def example_specs(self):
        """→ {model_type: 默认示例 spec}（前端示例展示/生成器用）。"""
        out = {}
        for ad in self.all():
            s = ad.default_spec
            if s is not None:
                out[ad.model_type] = s.to_dict()
        return out


# 全局注册表：adapters/__init__.py 在 import 时完成注册
REGISTRY = Registry()
