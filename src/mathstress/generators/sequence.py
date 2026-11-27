"""Exact piecewise recursive sequence & iterated function generator."""

from __future__ import annotations

import random
from fractions import Fraction

from mathstress.core import DifficultyConfig, Problem, ProblemGenerator


class PiecewiseSequenceGenerator(ProblemGenerator):
    """Generates exact piecewise-linear recurrence problems with isomorphic skins.

    Difficulty scales both the number of iteration steps K and the branching
    complexity, while exact rational arithmetic guarantees zero rounding error.
    """

    task_name = "sequence"
    supported_skins = ("math", "function", "story")

    def generate(self, config: DifficultyConfig) -> Problem:
        if config.skin not in self.supported_skins:
            raise ValueError(
                f"Unsupported skin '{config.skin}'. Choose from {self.supported_skins}."
            )

        rng = random.Random(config.seed)
        steps = 2 + 2 * config.level  # level 1 -> 4 steps, level 5 -> 12 steps, level 10 -> 22 steps
        threshold = Fraction(rng.randint(2, 8), 1)

        # Branch 1 (when x <= threshold): affine step a1*x + b1
        a1 = Fraction(rng.choice([2, 3]), rng.choice([1, 2]))
        b1 = Fraction(rng.randint(1, 5), 1)

        # Branch 2 (when x > threshold): contracting/shifting step a2*x - b2
        a2 = Fraction(1, rng.choice([2, 3]))
        b2 = Fraction(rng.randint(1, 4), 1)

        x0 = Fraction(rng.randint(1, 9), 1)

        # Exact simulation
        x = x0
        trace = [f"k=0: x_0 = {x}"]
        for k in range(1, steps + 1):
            if x <= threshold:
                next_x = a1 * x + b1
                branch = f"<= {threshold} -> ({a1})*({x}) + {b1}"
            else:
                next_x = a2 * x - b2
                branch = f"> {threshold} -> ({a2})*({x}) - {b2}"
            x = next_x
            trace.append(f"k={k}: x_{k-1} {branch} = {x}")

        prompt = self._render_prompt(config.skin, x0, threshold, a1, b1, a2, b2, steps)
        answer = str(x)
        pid = f"seq_L{config.level}_{config.skin}_S{config.seed}"

        return Problem(
            problem_id=pid,
            task=self.task_name,
            difficulty=config.level,
            skin=config.skin,
            prompt=prompt,
            answer=answer,
            trace=trace,
            metadata={
                "steps": steps,
                "x0": str(x0),
                "threshold": str(threshold),
                "a1": str(a1),
                "b1": str(b1),
                "a2": str(a2),
                "b2": str(b2),
                "seed": config.seed,
            },
        )

    @staticmethod
    def _render_prompt(
        skin: str,
        x0: Fraction,
        threshold: Fraction,
        a1: Fraction,
        b1: Fraction,
        a2: Fraction,
        b2: Fraction,
        steps: int,
    ) -> str:
        if skin == "math":
            return (
                f"已知数列 {{a_n}} 满足初值 a_0 = {x0}，递推关系为：\n"
                f"  - 当 a_n <= {threshold} 时，a_{{n+1}} = ({a1}) * a_n + {b1}；\n"
                f"  - 当 a_n >  {threshold} 时，a_{{n+1}} = ({a2}) * a_n - {b2}。\n"
                f"请精确计算 a_{steps} 的值（若为分数，请写成最简分数 p/q 的形式）。"
            )
        if skin == "function":
            return (
                f"定义分段函数 f(x)：\n"
                f"  - 若 x <= {threshold}，则 f(x) = ({a1})*x + {b1}；\n"
                f"  - 若 x >  {threshold}，则 f(x) = ({a2})*x - {b2}。\n"
                f"记 f^({steps})(x) 为函数 f 连续复合 {steps} 次的结果。"
                f"请精确计算 f^({steps})({x0}) 的值（最简分数形式 p/q 或整数）。"
            )
        # skin == "story"
        return (
            f"某智能温控装置初始读数为 {x0}。每过 1 分钟，控制器按以下规则精确更新读数：\n"
            f"  - 若当前读数不超过 {threshold}，则先乘以 {a1}，再加上 {b1}；\n"
            f"  - 若当前读数严格大于 {threshold}，则先乘以 {a2}，再减去 {b2}。\n"
            f"请问经过 {steps} 分钟后，装置的精确读数是多少（请用整数或最简分数 p/q 表示）？"
        )
