"""Unit tests for MathStress procedural generators (including Calculus suite)."""

import math
import unittest
from fractions import Fraction

from mathstress import (
    DifficultyConfig,
    DynamicGraphGenerator,
    IntegralDerivativeGenerator,
    OdeDerivativeGenerator,
    PiecewiseSequenceGenerator,
    PiecewiseSmoothGenerator,
    TaylorLimitGenerator,
)
from mathstress.generators.calculus import TruncatedSeries


class TestPiecewiseSequenceGenerator(unittest.TestCase):
    def test_reproducibility_and_isomorphic_answers(self) -> None:
        gen = PiecewiseSequenceGenerator()
        p_math = gen.generate(DifficultyConfig(level=3, seed=100, skin="math"))
        p_func = gen.generate(DifficultyConfig(level=3, seed=100, skin="function"))
        p_story = gen.generate(DifficultyConfig(level=3, seed=100, skin="story"))

        self.assertEqual(p_math.answer, p_func.answer)
        self.assertEqual(p_math.answer, p_story.answer)
        self.assertNotEqual(p_math.prompt, p_func.prompt)
        self.assertNotEqual(p_math.prompt, p_story.prompt)
        self.assertTrue(p_math.check_answer(p_math.answer))

    def test_difficulty_scaling(self) -> None:
        gen = PiecewiseSequenceGenerator()
        easy = gen.generate(DifficultyConfig(level=1, seed=7))
        hard = gen.generate(DifficultyConfig(level=5, seed=7))
        self.assertLess(easy.metadata["steps"], hard.metadata["steps"])


class TestDynamicGraphGenerator(unittest.TestCase):
    def test_reproducibility_and_valid_node(self) -> None:
        gen = DynamicGraphGenerator()
        p1 = gen.generate(DifficultyConfig(level=2, seed=2026, skin="math"))
        p2 = gen.generate(DifficultyConfig(level=2, seed=2026, skin="story"))

        self.assertEqual(p1.answer, p2.answer)
        node_id = int(p1.answer)
        self.assertGreaterEqual(node_id, 0)
        self.assertLess(node_id, p1.metadata["num_nodes"])


class TestCalculusGenerators(unittest.TestCase):
    def test_truncated_series_identities(self) -> None:
        # sin^2(x) + cos^2(x) == 1 up to x^10
        s = TruncatedSeries.sin(10)
        c = TruncatedSeries.cos(10)
        one = s * s + c * c
        self.assertEqual(one.coeffs[0], Fraction(1))
        for k in range(1, 11):
            self.assertEqual(one.coeffs[k], Fraction(0))

        # exp(ln(1 + x)) == 1 + x up to x^8
        comp = TruncatedSeries.exp(8).compose(TruncatedSeries.log1p(8))
        self.assertEqual(comp.coeffs[0], Fraction(1))
        self.assertEqual(comp.coeffs[1], Fraction(1))
        for k in range(2, 9):
            self.assertEqual(comp.coeffs[k], Fraction(0))

    def test_taylor_limit_high_level(self) -> None:
        gen = TaylorLimitGenerator()
        p1 = gen.generate(DifficultyConfig(level=1, seed=11))
        p30 = gen.generate(DifficultyConfig(level=30, seed=11))
        self.assertGreater(p30.metadata["order"], p1.metadata["order"])
        # Ensure answer parses as exact Fraction
        Fraction(p30.answer)

    def test_piecewise_smooth_scaling(self) -> None:
        gen = PiecewiseSmoothGenerator()
        p = gen.generate(DifficultyConfig(level=12, seed=22))
        self.assertGreaterEqual(p.metadata["knots"], 4)
        self.assertEqual(p.metadata["smooth_order"], 3)
        Fraction(p.answer)

    def test_ode_ivp_exact_high_order(self) -> None:
        gen = OdeDerivativeGenerator()
        p = gen.generate(DifficultyConfig(level=20, seed=33))
        self.assertEqual(p.metadata["order"], 22)
        int(p.answer)  # Exact integer

    def test_integral_derivative_exact(self) -> None:
        gen = IntegralDerivativeGenerator()
        p = gen.generate(DifficultyConfig(level=100, seed=44))
        self.assertEqual(p.metadata["order"], 35)
        Fraction(p.answer)

    def test_all_generators_level_100(self) -> None:
        for gen in (
            TaylorLimitGenerator(),
            PiecewiseSmoothGenerator(),
            OdeDerivativeGenerator(),
            IntegralDerivativeGenerator(),
            PiecewiseSequenceGenerator(),
            DynamicGraphGenerator(),
        ):
            p = gen.generate(DifficultyConfig(level=100, seed=99))
            self.assertEqual(p.difficulty, 100)
            self.assertTrue(len(p.answer) > 0)


if __name__ == "__main__":
    unittest.main()
