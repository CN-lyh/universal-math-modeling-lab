# -*- coding: utf-8 -*-
"""适配器包：每个模型一个文件，统一实现 Adapter 协议。

register_all() 在 import_adapters() 时调用，向全局 REGISTRY 注册。
幂等：重复调用（多测试文件各自 import）不重复注册。
"""
from ..registry import REGISTRY

def register_all():
    from .geometry_monte_carlo import GeometryMonteCarlo
    from .equation_univariate import EquationUnivariate
    from .equation_nonlinear import EquationNonlinear
    from .ode_ivp import OdeIVP
    from .optimization_linear import OptimizationLinear
    from .optimization_milp import OptimizationMILP
    from .optimization_nonlinear import OptimizationNonlinear
    from .regression_linear import RegressionLinear
    from .regression_logistic import RegressionLogistic
    from .statistics_inference import StatisticsInference
    from .statistics_anova import StatisticsANOVA
    from .simulation_bootstrap import SimulationBootstrap
    for cls in (GeometryMonteCarlo, EquationUnivariate, EquationNonlinear,
                OdeIVP, OptimizationLinear, OptimizationMILP,
                OptimizationNonlinear, RegressionLinear, RegressionLogistic,
                StatisticsInference, StatisticsANOVA, SimulationBootstrap):
        if REGISTRY.has(cls.model_type):
            continue  # 幂等：已注册
        REGISTRY.register(cls)
