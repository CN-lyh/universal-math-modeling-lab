# -*- coding: utf-8 -*-
"""modeling 包：统一建模内核。

用法：
    import modeling
    modeling.import_adapters()   # 注册全部适配器
    ad = modeling.REGISTRY.get('equation.univariate')
    spec = modeling.ModelSpec.from_dict({...})
    ad.validate(spec)
    result = ad.solve(spec)      # ResultSpec
"""
from .schema import (ModelSpec, ResultSpec, ModelSpecError,
                     SCHEMA_VERSION, INTERVAL_TYPES)
from .registry import Registry, Adapter, MissingDependencyError, REGISTRY
from . import validation


def import_adapters():
    """导入并注册全部适配器（幂等）。"""
    from .adapters import register_all
    register_all()


__all__ = ['ModelSpec', 'ResultSpec', 'ModelSpecError', 'SCHEMA_VERSION',
           'INTERVAL_TYPES', 'Registry', 'Adapter', 'MissingDependencyError',
           'REGISTRY', 'validation', 'import_adapters']
