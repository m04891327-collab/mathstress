"""MathStress: Procedural mathematical reasoning benchmark & practice toolkit."""

from mathstress.core import DifficultyConfig, Problem, ProblemGenerator
from mathstress.generators import (
    DynamicGraphGenerator,
    IntegralDerivativeGenerator,
    OdeDerivativeGenerator,
    PiecewiseSequenceGenerator,
    PiecewiseSmoothGenerator,
    TaylorLimitGenerator,
)

__all__ = [
    "DifficultyConfig",
    "Problem",
    "ProblemGenerator",
    "PiecewiseSequenceGenerator",
    "DynamicGraphGenerator",
    "TaylorLimitGenerator",
    "PiecewiseSmoothGenerator",
    "OdeDerivativeGenerator",
    "IntegralDerivativeGenerator",
]
__version__ = "0.5.0"
