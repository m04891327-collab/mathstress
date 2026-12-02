"""Unit tests for MathStress procedural generators (including Calculus suite)."""

import math
import unittest
from fractions import Fraction

from mathstress import (
    BoundaryShortcutGenerator,
    DifficultyConfig,
    DynamicGraphGenerator,
    InsightTripletGenerator,
    IntegralDerivativeGenerator,
    OdeDerivativeGenerator,
    PiecewiseSequenceGenerator,
    PiecewiseSmoothGenerator,
    TaylorLimitGenerator,
)
from mathstress.adaptive import run_adaptive_probe
from mathstress.analysis import (
    benchmark_probing_strategies,
    classify_failure,
    fit_token_scaling_law,
)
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

    def test_isomorphic_graph_walk_same_answer_across_skins(self) -> None:
        gen = DynamicGraphGenerator()
        for lvl in (2, 5, 10, 15):
            pm = gen.generate(DifficultyConfig(level=lvl, seed=5000 + lvl, skin="math"))
            ps = gen.generate(DifficultyConfig(level=lvl, seed=5000 + lvl, skin="story"))
            self.assertEqual(pm.answer, ps.answer)
            self.assertNotEqual(pm.prompt, ps.prompt)

    def test_probing_cost_savings_and_failure_taxonomy(self) -> None:
        stats = benchmark_probing_strategies(token_exponent=1.1, max_fine_span=8)
        ov = stats["regimes"]["overall (L* in 2..85)"]
        sm = stats["regimes"]["small_models (L* in 2..12)"]
        # Zero localization error + substantial savings over linear grid & small-model binary search
        self.assertEqual(ov["mathstress_adaptive"]["mean_abs_error"], 0.0)
        self.assertGreater(ov["mathstress_savings_vs_linear_pct"], 50.0)
        self.assertGreater(sm["mathstress_savings_vs_binary_pct"], 50.0)

        # Failure taxonomy checks
        self.assertEqual(classify_failure({"correct": True, "error": None}), "correct")
        self.assertEqual(classify_failure({"correct": False, "error": "The read operation timed out"}), "timeout")
        self.assertEqual(
            classify_failure({"correct": False, "error": None, "completion_tokens": 2048, "predicted": "5", "ground_truth": "3"}),
            "token_truncation",
        )
        self.assertEqual(
            classify_failure({"correct": False, "error": None, "completion_tokens": 300, "predicted": "-5/3", "ground_truth": "5/3"}),
            "sign_flip_error",
        )
        self.assertEqual(
            classify_failure({"correct": False, "error": None, "completion_tokens": 300, "predicted": "7/3", "ground_truth": "5/3"}),
            "math_error",
        )

        # Power law fit sanity check: T(L) = 100 * L^1.5 -> alpha ~ 1.5, r2 ~ 1.0
        synth = [{"level": lv, "error": None, "completion_tokens": int(100 * (lv**1.5))} for lv in (1, 2, 4, 8, 16)]
        fit = fit_token_scaling_law(synth)
        self.assertAlmostEqual(fit["alpha"], 1.5, places=1)
        self.assertGreater(fit["r2"], 0.99)

    def test_plateau_midpoint_verification_catches_hidden_dip(self) -> None:
        # Model gets 100% at Fibonacci nodes 1..55 and 89, EXCEPT has a hidden local dip (40%) at L70..L74!
        def hidden_dip_mock(lvl: int, seed: int, prob) -> dict:
            if 70 <= lvl <= 74:
                ok = (seed % 5) < 2  # 40% local dip inside [55, 89]
            elif lvl <= 92:
                ok = True
            else:
                ok = False
            return {
                "model": "mock/HiddenDip",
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
            model="mock/HiddenDip",
            task="taylor_limit",
            base_url="http://mock",
            api_key="mock",
            samples_per_level=5,
            max_fine_span=8,
            max_plateau_gap=12,
            eval_fn=hidden_dip_mock,
            verbose=False,
        )
        tested = {d["level"]: d["accuracy"] for d in res["levels"]}
        # Stage 4 must probe midpoint L72 between L55(100%) and L89(100%) and catch the 40% dip!
        self.assertIn(72, tested)
        self.assertEqual(tested[72], 40.0)
        self.assertTrue(any(d["level"] == 72 for d in res["plateau_dips_found"]))
        # Active curve must have no remaining gap > 12 before collapse
        active_lvls = sorted(lv for lv, acc in tested.items() if acc > 0.0)
        max_gap = max(active_lvls[i + 1] - active_lvls[i] for i in range(len(active_lvls) - 1))
        self.assertLessEqual(max_gap, 12)

    def test_reuse_timeouts_skips_reprobing_timeout_wall(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            cache_p = os.path.join(tmp, "cache.jsonl")
            # Pre-seed L1 = 100% valid, L2 = 5/5 genuine timeouts, L3 = transient SSL error
            with open(cache_p, "w", encoding="utf-8") as f:
                for i in range(5):
                    f.write(
                        f'{{"model":"mock/TO","task":"taylor_limit","problem_id":"p","level":1,'
                        f'"seed":{2100 + i},"ground_truth":"1","predicted":"1","correct":true,'
                        f'"elapsed_sec":1.0,"prompt_tokens":10,"completion_tokens":20,"error":null}}\n'
                    )
                    f.write(
                        f'{{"model":"mock/TO","task":"taylor_limit","problem_id":"p","level":2,'
                        f'"seed":{2200 + i},"ground_truth":"1","predicted":"","correct":false,'
                        f'"elapsed_sec":150.0,"prompt_tokens":0,"completion_tokens":0,"error":"The read operation timed out"}}\n'
                    )
                    f.write(
                        f'{{"model":"mock/TO","task":"taylor_limit","problem_id":"p","level":3,'
                        f'"seed":{2300 + i},"ground_truth":"1","predicted":"","correct":false,'
                        f'"elapsed_sec":2.0,"prompt_tokens":0,"completion_tokens":0,"error":"SSL EOF"}}\n'
                    )

            called_levels: list[int] = []

            def spy_eval(lvl: int, seed: int, prob) -> dict:
                called_levels.append(lvl)
                return {
                    "model": "mock/TO",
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

            run_adaptive_probe(
                model="mock/TO",
                task="taylor_limit",
                base_url="http://mock",
                api_key="mock",
                samples_per_level=5,
                base_seed=2000,
                reuse_timeouts=True,
                cache_path=cache_p,
                eval_fn=spy_eval,
                verbose=False,
            )
            # L1 (valid) and L2 (cached timeout wall) must NOT be re-probed; L3 (SSL error) MUST be retried!
            self.assertNotIn(1, called_levels)
            self.assertNotIn(2, called_levels)
            self.assertIn(3, called_levels)

    def test_http_500_aborts_instead_of_fake_zero(self) -> None:
        def outage_eval(lvl: int, seed: int, prob) -> dict:
            if lvl == 1:
                return {
                    "model": "mock/Outage",
                    "task": "taylor_limit",
                    "problem_id": prob.problem_id,
                    "level": lvl,
                    "seed": seed,
                    "ground_truth": prob.answer,
                    "predicted": prob.answer,
                    "correct": True,
                    "elapsed_sec": 0.5,
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "error": None,
                }
            return {
                "model": "mock/Outage",
                "task": "taylor_limit",
                "problem_id": prob.problem_id,
                "level": lvl,
                "seed": seed,
                "ground_truth": prob.answer,
                "predicted": "",
                "correct": False,
                "elapsed_sec": 0.5,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "error": "HTTP 500: Request failed: Unknown error.",
            }

        res = run_adaptive_probe(
            model="mock/Outage",
            task="taylor_limit",
            base_url="http://mock",
            api_key="mock",
            samples_per_level=5,
            eval_fn=outage_eval,
            verbose=False,
        )
        # Must abort immediately at L2 instead of continuing Stage 3 with fake 0% collapses!
        self.assertTrue(res["fatal_aborted"])
        self.assertIn("HTTP 500", res["fatal_error"] or "")
        self.assertEqual([d["level"] for d in res["levels"]], [1, 2])

    def test_insight_triplet_exact_algebraic_verification(self) -> None:
        # Cross-verify all 3 patterns (seeds 7000, 7001, 7002) via TruncatedSeries!
        gen = InsightTripletGenerator()
        for seed in (7000, 7001, 7002):
            p_b = gen.generate(DifficultyConfig(level=6, seed=seed, skin="brute_force"))
            p_i = gen.generate(DifficultyConfig(level=6, seed=seed, skin="hidden_insight"))
            p_t = gen.generate(DifficultyConfig(level=6, seed=seed, skin="deceptive_trap"))

            k = p_i.metadata["order"]
            self.assertEqual(k % 2, 0)
            self.assertEqual(p_b.metadata["order"], k)
            self.assertEqual(p_t.metadata["order"], k)
            # Insight answer is non-zero anchor; Trap answer strictly differs from Insight anchor!
            self.assertNotEqual(Fraction(p_i.answer), Fraction(0))
            self.assertNotEqual(Fraction(p_t.answer), Fraction(p_i.answer))
            self.assertNotEqual(Fraction(p_b.answer), Fraction(p_i.answer))

        # Explicit TruncatedSeries verification of Pattern 2's single-sign-flip trap!
        # ln(1+bx) + ln(1-bx) at k=8 with b=2: coeff must equal -2 * 2^8 / 8 = -64
        s_plus = TruncatedSeries.log1p(8).compose(TruncatedSeries.x(8, Fraction(2)))
        s_minus = TruncatedSeries.log1p(8).compose(TruncatedSeries.x(8, Fraction(-2)))
        self.assertEqual((s_plus + s_minus).coeffs[8], Fraction(-2 * (2**8), 8))
        self.assertEqual((s_plus - s_minus).coeffs[8], Fraction(0))

    def test_boundary_shortcut_independent_series_verification(self) -> None:
        # Independently verify BOTH trig_boundary and exp_cos_boundary via TruncatedSeries!
        gen = BoundaryShortcutGenerator()
        for lvl in (1, 6, 12):  # k = 6, 10, 14
            for seed in (9000, 9001, 9002):
                for mech_prefix in ("trig", "exp_cos"):
                    pv = gen.generate(DifficultyConfig(level=lvl, seed=seed, skin=f"{mech_prefix}_valid"), prompt_mode="shortcut_hint")
                    pi = gen.generate(DifficultyConfig(level=lvl, seed=seed, skin=f"{mech_prefix}_invalid"), prompt_mode="shortcut_hint")
                    k = pv.metadata["order"]
                    a = Fraction(pv.metadata["a"])
                    d = Fraction(pv.metadata["d"])
                    anchor = Fraction(pv.metadata["anchor"])

                    # 1-digit exponent shift: r_valid == k, r_invalid == k - 1
                    self.assertEqual(pv.metadata["perturb_exp"], k)
                    self.assertEqual(pi.metadata["perturb_exp"], k - 1)
                    self.assertEqual(pv.metadata["blind_shortcut_answer"], str(anchor))
                    self.assertEqual(pi.metadata["blind_shortcut_answer"], str(anchor))
                    self.assertNotEqual(Fraction(pi.answer), anchor)

                    # Build exact TruncatedSeries up to order k and cross-check independently!
                    for prob, r in ((pv, k), (pi, k - 1)):
                        u = TruncatedSeries.x(k, a)
                        eps_coeffs = [Fraction(0)] * (k + 1)
                        eps_coeffs[r] = d
                        u_pert = u + TruncatedSeries(eps_coeffs, k)
                        if mech_prefix == "trig":
                            s1 = TruncatedSeries.sin(k).compose(u)
                            c2 = TruncatedSeries.cos(k).compose(u_pert)
                            f_ser = (s1 * s1) + (c2 * c2)
                        else:
                            # e^(cos(u)) * e^(-cos(u_pert)) == e^(cos(u) - cos(u_pert))
                            cos_diff = TruncatedSeries.cos(k).compose(u) - TruncatedSeries.cos(k).compose(u_pert)
                            f_ser = TruncatedSeries.exp(k).compose(cos_diff)
                        exact_k_coeff = f_ser.coeffs[k] + anchor
                        self.assertEqual(exact_k_coeff, Fraction(prob.answer))

        # Check all 3 prompt modes produce distinct prompts
        p_neu = gen.generate(DifficultyConfig(level=12, seed=9000, skin="trig_invalid"), prompt_mode="neutral")
        p_nai = gen.generate(DifficultyConfig(level=12, seed=9000, skin="trig_invalid"), prompt_mode="naive_hint")
        p_ver = gen.generate(DifficultyConfig(level=12, seed=9000, skin="trig_invalid"), prompt_mode="shortcut_hint")
        self.assertEqual(len({p_neu.prompt, p_nai.prompt, p_ver.prompt}), 3)
        self.assertIn("直接", p_nai.prompt)
        self.assertIn("严格检查", p_ver.prompt)

    def test_ode_factored_expression_safe_evaluator(self) -> None:
        import os
        import sys
        scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from run_ode_format_ablation import safe_eval_exact_int_expr

        self.assertEqual(safe_eval_exact_int_expr("-3 * 2^5 * 6!"), -3 * 32 * math.factorial(6))
        self.assertEqual(safe_eval_exact_int_expr("(-1)^3 * (5)! + 10"), -120 + 10)
        self.assertEqual(safe_eval_exact_int_expr("10! / 5!"), math.factorial(10) // math.factorial(5))
        # Reject unsafe code injection or huge exponents
        self.assertIsNone(safe_eval_exact_int_expr("__import__('os').system('echo hi')"))
        self.assertIsNone(safe_eval_exact_int_expr("2^99999"))


if __name__ == "__main__":
    unittest.main()
