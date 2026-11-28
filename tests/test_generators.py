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
from mathstress.adaptive import run_adaptive_probe
from mathstress.evaluator import extract_final_answer, render_multi_model_svg, render_svg_chart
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


class TestEvaluatorUtilities(unittest.TestCase):
    def test_extract_final_answer(self) -> None:
        self.assertEqual(extract_final_answer("推导略...\nFINAL_ANSWER: -211/8064"), "-211/8064")
        self.assertEqual(extract_final_answer(r"答案是 \boxed{-\frac{17}{42}}"), "-17/42")
        self.assertEqual(extract_final_answer("最终结果为 1024。"), "1024")

    def test_render_svg_chart(self) -> None:
        svg = render_svg_chart(
            {
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "task": "taylor_limit",
                "levels": [
                    {"level": 1, "accuracy": 100.0, "avg_elapsed_sec": 1.2},
                    {"level": 10, "accuracy": 50.0, "avg_elapsed_sec": 4.5},
                    {"level": 20, "accuracy": 0.0, "avg_elapsed_sec": 9.1},
                ],
            }
        )
        self.assertIn("<svg", svg)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", svg)

    def test_render_multi_model_svg(self) -> None:
        svg = render_multi_model_svg(
            [
                {"model": "org/Small-7B", "levels": [{"level": 1, "accuracy": 100.0}, {"level": 8, "accuracy": 0.0}]},
                {"model": "org/Large-2026", "levels": [{"level": 1, "accuracy": 100.0}, {"level": 8, "accuracy": 100.0}]},
            ],
            task="taylor_limit",
        )
        self.assertIn("Small-7B", svg)
        self.assertIn("Large-2026", svg)

    def test_adaptive_fibonacci_probing_logic(self) -> None:
        # Simulate a model that gets 100% for level <= 3, 40% at level 4, and 0% for level >= 5
        def mock_eval(lvl: int, seed: int, prob) -> dict:
            if lvl <= 3:
                ok = True
            elif lvl == 4:
                ok = (seed % 5) < 2
            else:
                ok = False
            return {
                "model": "mock/Model-X",
                "task": "taylor_limit",
                "problem_id": prob.problem_id,
                "level": lvl,
                "seed": seed,
                "ground_truth": prob.answer,
                "predicted": prob.answer if ok else "0",
                "correct": ok,
                "elapsed_sec": 0.1,
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "error": None,
            }

        res = run_adaptive_probe(
            model="mock/Model-X",
            task="taylor_limit",
            base_url="http://mock",
            api_key="mock",
            samples_per_level=5,
            eval_fn=mock_eval,
            verbose=False,
        )
        tested_lvls = [d["level"] for d in res["levels"]]
        # Coarse: 1, 2, 3, 5 (hits 0%); Fine from 3: 3(cached), 4(40%), 5(cached 0%), 6(0%) -> stops!
        self.assertEqual(tested_lvls, [1, 2, 3, 4, 5, 6])
        self.assertEqual(res["last_100_level"], 3)
        self.assertEqual(res["collapse_level"], 5)

    def test_adaptive_binary_narrowing_saves_calls(self) -> None:
        # Simulate a strong frontier model: 100% up to L48, 40% at L49, 0% for L>=50
        def strong_mock(lvl: int, seed: int, prob) -> dict:
            if lvl <= 48:
                ok = True
            elif lvl == 49:
                ok = (seed % 5) < 2
            else:
                ok = False
            return {
                "model": "mock/Frontier-2026",
                "task": "taylor_limit",
                "problem_id": prob.problem_id,
                "level": lvl,
                "seed": seed,
                "ground_truth": prob.answer,
                "predicted": prob.answer if ok else "0",
                "correct": ok,
                "elapsed_sec": 0.1,
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "error": None,
            }

        res = run_adaptive_probe(
            model="mock/Frontier-2026",
            task="taylor_limit",
            base_url="http://mock",
            api_key="mock",
            samples_per_level=5,
            max_fine_span=8,
            eval_fn=strong_mock,
            verbose=False,
        )
        tested_lvls = [d["level"] for d in res["levels"]]
        # Should find the exact transition around L48-L51 WITHOUT testing every level from 35..43!
        self.assertIn(49, tested_lvls)
        self.assertIn(50, tested_lvls)
        self.assertIn(51, tested_lvls)
        self.assertLess(len(tested_lvls), 20)

    def test_adaptive_cache_skips_transient_errors(self) -> None:
        import os
        import tempfile

        from mathstress.adaptive import _load_valid_cache

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "cache.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"model":"m","task":"t","level":1,"seed":1,"correct":true,"error":null}\n')
                f.write('{"model":"m","task":"t","level":2,"seed":2,"correct":false,"error":"SSL EOF"}\n')
            c = _load_valid_cache(p)
            self.assertIn(("m", "t", 1, 1), c)
            self.assertNotIn(("m", "t", 2, 2), c)

    def test_extra_cache_paths_reuse(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            legacy = os.path.join(tmp, "legacy.jsonl")
            # Pre-seed L1 (5 samples, all correct) in legacy cache
            with open(legacy, "w", encoding="utf-8") as f:
                for i in range(5):
                    f.write(
                        f'{{"model":"mock/Seeded","task":"taylor_limit","problem_id":"p","level":1,'
                        f'"seed":{2100 + i},"ground_truth":"1","predicted":"1","correct":true,'
                        f'"elapsed_sec":1.0,"prompt_tokens":10,"completion_tokens":20,"error":null}}\n'
                    )

            called_levels: list[int] = []

            def fail_after_l1(lvl: int, seed: int, prob) -> dict:
                called_levels.append(lvl)
                return {
                    "model": "mock/Seeded",
                    "task": "taylor_limit",
                    "problem_id": prob.problem_id,
                    "level": lvl,
                    "seed": seed,
                    "ground_truth": prob.answer,
                    "predicted": "0",
                    "correct": False,
                    "elapsed_sec": 0.1,
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "error": None,
                }

            res = run_adaptive_probe(
                model="mock/Seeded",
                task="taylor_limit",
                base_url="http://mock",
                api_key="mock",
                samples_per_level=5,
                base_seed=2000,
                extra_cache_paths=[legacy],
                eval_fn=fail_after_l1,
                verbose=False,
            )
            # L1 should be 100% reused from legacy cache, never calling eval_fn!
            self.assertNotIn(1, called_levels)
            self.assertEqual(res["last_100_level"], 1)

    def test_coarse_only_speculative_waves(self) -> None:
        # Model gets 100% up to L13, 0% at L21+ -> coarse_only should finish in 2 waves without fine sweep
        def mock_eval(lvl: int, seed: int, prob) -> dict:
            ok = lvl <= 13
            return {
                "model": "mock/XL-Fib",
                "task": "taylor_limit",
                "problem_id": prob.problem_id,
                "level": lvl,
                "seed": seed,
                "ground_truth": prob.answer,
                "predicted": prob.answer if ok else "0",
                "correct": ok,
                "elapsed_sec": 0.1,
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "error": None,
            }

        res = run_adaptive_probe(
            model="mock/XL-Fib",
            task="taylor_limit",
            base_url="http://mock",
            api_key="mock",
            samples_per_level=5,
            coarse_only=True,
            speculative_waves=True,
            eval_fn=mock_eval,
            verbose=False,
        )
        tested = [d["level"] for d in res["levels"]]
        # Only Fibonacci wave points tested: [1, 3, 8, 13, 21, 34, 55, 89], zero fine-sweep points!
        self.assertEqual(tested, [1, 3, 8, 13, 21, 34, 55, 89])
        self.assertEqual(res["last_100_level"], 13)
        self.assertEqual(res["collapse_level"], 21)


if __name__ == "__main__":
    unittest.main()
