"""Exact Advanced Calculus procedural generators (zero external dependencies).

Includes a pure-Python exact rational truncated power series engine Q[x]/(x^(N+1))
powering four scalable Freshman-to-Frontier calculus benchmarks:
  1. TaylorLimitGenerator: High-order cancellation 0/0 limits.
  2. PiecewiseSmoothGenerator: Multi-knot C^k smoothness parameter inversion.
  3. OdeDerivativeGenerator: High-order derivatives y^(n)(0) of linear ODE IVPs.
  4. IntegralDerivativeGenerator: High-order derivatives of variable-limit integrals.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

from mathstress.core import DifficultyConfig, Problem, ProblemGenerator


class TruncatedSeries:
    """Exact truncated power series in Q[x] / (x^(order + 1))."""

    def __init__(self, coeffs: list[Fraction], order: int) -> None:
        self.order = order
        self.coeffs = [Fraction(c) for c in coeffs[: order + 1]]
        if len(self.coeffs) < order + 1:
            self.coeffs.extend([Fraction(0)] * (order + 1 - len(self.coeffs)))

    def __getitem__(self, idx: int) -> Fraction:
        return self.coeffs[idx]

    def __add__(self, other: TruncatedSeries) -> TruncatedSeries:
        n = min(self.order, other.order)
        return TruncatedSeries([self.coeffs[i] + other.coeffs[i] for i in range(n + 1)], n)

    def __sub__(self, other: TruncatedSeries) -> TruncatedSeries:
        n = min(self.order, other.order)
        return TruncatedSeries([self.coeffs[i] - other.coeffs[i] for i in range(n + 1)], n)

    def __mul__(self, other: TruncatedSeries | Fraction | int) -> TruncatedSeries:
        if isinstance(other, (int, Fraction)):
            c = Fraction(other)
            return TruncatedSeries([a * c for a in self.coeffs], self.order)
        n = min(self.order, other.order)
        out = [Fraction(0)] * (n + 1)
        for i in range(n + 1):
            if self.coeffs[i] == 0:
                continue
            for j in range(n + 1 - i):
                out[i + j] += self.coeffs[i] * other.coeffs[j]
        return TruncatedSeries(out, n)

    def compose(self, inner: TruncatedSeries) -> TruncatedSeries:
        """Compute self(inner(x)) assuming inner[0] == 0."""
        if inner.coeffs[0] != 0:
            raise ValueError("Inner series must have zero constant term for composition.")
        n = min(self.order, inner.order)
        result = TruncatedSeries([Fraction(0)], n)
        power = TruncatedSeries([Fraction(1)], n)  # inner^0
        for k in range(n + 1):
            if self.coeffs[k] != 0:
                result = result + (power * self.coeffs[k])
            if k < n:
                power = power * inner
        return result

    def derivative(self) -> TruncatedSeries:
        n = max(0, self.order - 1)
        return TruncatedSeries(
            [self.coeffs[i] * i for i in range(1, self.order + 1)], n
        )

    def integrate(self) -> TruncatedSeries:
        """Indefinite integral with constant term 0, truncated at self.order."""
        out = [Fraction(0)]
        for i in range(self.order):
            out.append(self.coeffs[i] / (i + 1))
        return TruncatedSeries(out, self.order)

    @staticmethod
    def x(order: int, scale: Fraction = Fraction(1)) -> TruncatedSeries:
        return TruncatedSeries([Fraction(0), scale], order)

    @staticmethod
    def exp(order: int) -> TruncatedSeries:
        return TruncatedSeries([Fraction(1, math.factorial(k)) for k in range(order + 1)], order)

    @staticmethod
    def sin(order: int) -> TruncatedSeries:
        coeffs = []
        for k in range(order + 1):
            if k % 2 == 1:
                sign = 1 if ((k - 1) // 2) % 2 == 0 else -1
                coeffs.append(Fraction(sign, math.factorial(k)))
            else:
                coeffs.append(Fraction(0))
        return TruncatedSeries(coeffs, order)

    @staticmethod
    def cos(order: int) -> TruncatedSeries:
        coeffs = []
        for k in range(order + 1):
            if k % 2 == 0:
                sign = 1 if (k // 2) % 2 == 0 else -1
                coeffs.append(Fraction(sign, math.factorial(k)))
            else:
                coeffs.append(Fraction(0))
        return TruncatedSeries(coeffs, order)

    @staticmethod
    def log1p(order: int) -> TruncatedSeries:
        coeffs = [Fraction(0)]
        for k in range(1, order + 1):
            sign = 1 if k % 2 == 1 else -1
            coeffs.append(Fraction(sign, k))
        return TruncatedSeries(coeffs, order)

    @staticmethod
    def arctan(order: int) -> TruncatedSeries:
        coeffs = []
        for k in range(order + 1):
            if k % 2 == 1:
                sign = 1 if ((k - 1) // 2) % 2 == 0 else -1
                coeffs.append(Fraction(sign, k))
            else:
                coeffs.append(Fraction(0))
        return TruncatedSeries(coeffs, order)


def _format_poly_terms(coeffs: list[Fraction], var: str = "x") -> str:
    """Format polynomial sum_{k>=0} coeffs[k] * var^k cleanly."""
    parts: list[str] = []
    for k, c in enumerate(coeffs):
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        mag_str = f"({mag})" if mag.denominator != 1 and k > 0 else str(mag)
        if k == 0:
            term = str(mag)
        elif k == 1:
            term = var if mag == 1 else f"{mag_str}*{var}"
        else:
            term = f"{var}^{k}" if mag == 1 else f"{mag_str}*{var}^{k}"

        if not parts:
            parts.append(f"-{term}" if sign == "-" else term)
        else:
            parts.append(f" {sign} {term}")
    return "".join(parts) if parts else "0"


class TaylorLimitGenerator(ProblemGenerator):
    """Generates high-order cancellation 0/0 limits using exact Taylor series."""

    task_name = "taylor_limit"
    supported_skins = ("math",)

    def generate(self, config: DifficultyConfig) -> Problem:
        rng = random.Random(config.seed)
        # Level 1 -> k=3, Level 30 -> k=12, Level 100 -> k=35 (35th-order nested Taylor!)
        target_k = 2 + (config.level + 2) // 3

        a = rng.choice([1, 2, -1, -2])
        b = rng.choice([1, 2, -1])

        # Build composite analytic expression f(x) around x=0
        if config.level <= 3:
            # Simpler single-layer combination: e^(a*x) + sin(b*x) or cos(a*x) + ln(1 + b*x)
            choice = rng.choice(["exp_sin", "cos_log"])
            if choice == "exp_sin":
                series = TruncatedSeries.exp(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(a))
                ) + TruncatedSeries.sin(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(b))
                )
                expr_str = f"e^({a}x) + sin({b}x)"
            else:
                series = TruncatedSeries.cos(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(a))
                ) + TruncatedSeries.log1p(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(b))
                )
                expr_str = f"cos({a}x) + ln(1 + ({b})x)"
        else:
            # Nested composition for high difficulty!
            choice = rng.choice(["exp_sin_comp", "log_sin_comp", "exp_arctan_comp"])
            if choice == "exp_sin_comp":
                inner = TruncatedSeries.sin(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(a))
                )
                series = TruncatedSeries.exp(target_k).compose(inner) + (
                    TruncatedSeries.cos(target_k).compose(
                        TruncatedSeries.x(target_k, Fraction(b))
                    )
                )
                expr_str = f"e^(sin({a}x)) + cos({b}x)"
            elif choice == "log_sin_comp":
                inner = TruncatedSeries.sin(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(a))
                )
                series = TruncatedSeries.log1p(target_k).compose(inner) + (
                    TruncatedSeries.arctan(target_k).compose(
                        TruncatedSeries.x(target_k, Fraction(b))
                    )
                )
                expr_str = f"ln(1 + sin({a}x)) + arctan({b}x)"
            else:
                inner = TruncatedSeries.arctan(target_k).compose(
                    TruncatedSeries.x(target_k, Fraction(a))
                )
                series = TruncatedSeries.exp(target_k).compose(inner) - (
                    TruncatedSeries.log1p(target_k).compose(
                        TruncatedSeries.x(target_k, Fraction(b))
                    )
                )
                expr_str = f"e^(arctan({a}x)) - ln(1 + ({b})x)"

        # Subtract exact Taylor polynomial up to degree target_k - 1 so lower terms vanish!
        prefix_poly = _format_poly_terms(series.coeffs[:target_k], var="x")
        ans = series.coeffs[target_k]

        prompt = (
            f"设函数 f(x) = {expr_str}。\n"
            f"已知 P(x) = {prefix_poly} 是 f(x) 在 x = 0 处的 {target_k - 1} 阶麦克劳林多项式。\n"
            f"请精确计算高阶极限：\n"
            f"  lim_{{x -> 0}} [ f(x) - P(x) ] / x^{target_k}\n"
            f"（请直接输出精确结果，若为分数请写成最简分数 p/q 的形式。）"
        )

        trace = [f"f(x) = {expr_str} 在 x=0 处的精确泰勒展开系数："]
        for i in range(target_k + 1):
            trace.append(f"  x^{i} 项系数 = {series.coeffs[i]}")
        trace.append(f"前 {target_k - 1} 阶全部抵消，故极限值即为 x^{target_k} 项系数 = {ans}")

        return Problem(
            problem_id=f"taylor_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin="math",
            prompt=prompt,
            answer=str(ans),
            trace=trace,
            metadata={"order": target_k, "expr": expr_str, "steps": target_k, "seed": config.seed},
        )


class PiecewiseSmoothGenerator(ProblemGenerator):
    """Generates multi-knot C^k smoothness parameter-inversion problems."""

    task_name = "piecewise_smooth"
    supported_skins = ("math",)

    def generate(self, config: DifficultyConfig) -> Problem:
        rng = random.Random(config.seed)
        # Number of knots scales up to 34 at Level 100; smoothness order k in {1, 2, 3, 4}
        knots_count = 1 + (config.level // 3)
        if config.level <= 2:
            smooth_k = 1
        elif config.level <= 10:
            smooth_k = 2
        elif config.level <= 40:
            smooth_k = 3
        else:
            smooth_k = 4
        deg = smooth_k + 1  # Each piece has degree smooth_k+1: leading term fixed, lower smooth_k+1 coeffs unknown

        knots = [i + 1 for i in range(knots_count)]  # x = 1, 2, ..., knots_count

        # Segment 0 (x <= 1) is completely known polynomial of degree deg
        seg_polys: list[list[Fraction]] = []
        c0 = [Fraction(rng.randint(-3, 3)) for _ in range(deg + 1)]
        if c0[-1] == 0:
            c0[-1] = Fraction(1)
        seg_polys.append(c0)

        # For each subsequent segment m = 1..knots_count, leading coeff A_m (of x^deg) is given,
        # while coefficients of x^0 .. x^smooth_k are uniquely determined by C^smooth_k continuity at x = knots[m-1]!
        leading_coeffs: list[Fraction] = []
        trace = [f"第 0 段 (x <= {knots[0]}): P_0(x) = {_format_poly_terms(c0)}"]

        for m in range(1, knots_count + 1):
            x_knot = Fraction(knots[m - 1])
            prev_p = seg_polys[m - 1]
            lead = Fraction(rng.choice([-2, -1, 1, 2, 3]))
            leading_coeffs.append(lead)

            # Evaluate derivatives 0..smooth_k of prev_p at x_knot
            # Since P_m(x) = lead * x^deg + sum_{j=0}^{smooth_k} u_j * x^j,
            # we know P_m(x) - prev_p(x) must be divisible by (x - x_knot)^(smooth_k + 1)!
            # Since deg = smooth_k + 1, we have the EXACT algebraic identity:
            #   P_m(x) = prev_p(x) + (lead - prev_p[deg]) * (x - x_knot)^deg !
            diff_lead = lead - prev_p[deg]
            new_p = list(prev_p)
            for j in range(deg + 1):
                binom = math.comb(deg, j)
                term_coeff = diff_lead * binom * ((-x_knot) ** (deg - j))
                new_p[j] += term_coeff
            seg_polys.append(new_p)
            trace.append(
                f"在拼接点 x={x_knot} 处满足 C^{smooth_k} 光滑 "
                f"=> P_{m}(x) = P_{m-1}(x) + ({diff_lead})*(x - {x_knot})^{deg} "
                f"= {_format_poly_terms(new_p)}"
            )

        # Target: evaluate final segment at x_eval = knots[-1] + 1
        x_eval = Fraction(knots[-1] + 1)
        last_p = seg_polys[-1]
        ans = sum(last_p[j] * (x_eval**j) for j in range(deg + 1))
        trace.append(f"最终代入 x = {x_eval} 得 f({x_eval}) = {ans}")

        lines = [
            f"已知分段函数 f(x) 在整个实数轴 R 上具有 {smooth_k} 阶连续导数（即 C^{smooth_k} 光滑）：",
            f"  - 当 x <= {knots[0]} 时，f(x) = {_format_poly_terms(c0)}；",
        ]
        for m in range(1, knots_count + 1):
            lead = leading_coeffs[m - 1]
            lead_str = f"{lead}*x^{deg}" if lead != 1 else f"x^{deg}"
            unknowns = " + ".join(f"a_{{{m},{j}}}*x^{j}" if j > 0 else f"a_{{{m},0}}" for j in range(deg - 1, -1, -1))
            if m < knots_count:
                interval = f"{knots[m - 1]} < x <= {knots[m]}"
            else:
                interval = f"x > {knots[m - 1]}"
            lines.append(f"  - 当 {interval} 时，f(x) = {lead_str} + {unknowns}（其中系数待定）；")

        lines.append(
            f"请根据所有拼接点处的 C^{smooth_k} 光滑条件反推出待定系数，并精确计算 f({x_eval}) 的值（整数或最简分数 p/q）。"
        )

        return Problem(
            problem_id=f"smooth_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin="math",
            prompt="\n".join(lines),
            answer=str(ans),
            trace=trace,
            metadata={
                "knots": knots_count,
                "smooth_order": smooth_k,
                "steps": knots_count * (smooth_k + 1),
                "seed": config.seed,
            },
        )


class OdeDerivativeGenerator(ProblemGenerator):
    """Generates exact high-order derivative y^(n)(0) problems for linear ODE IVPs."""

    task_name = "ode_ivp"
    supported_skins = ("math",)

    def generate(self, config: DifficultyConfig) -> Problem:
        rng = random.Random(config.seed)
        # Target derivative order n: Level 1 -> 3, Level 100 -> 102nd-order derivative!
        target_n = 2 + config.level

        # ODE: (1 + p*x) * y'' + q * y' + r * y = c0 + c1*x
        p = Fraction(rng.choice([-2, -1, 1, 2]))
        q = Fraction(rng.choice([-3, -2, -1, 1, 2, 3]))
        r = Fraction(rng.choice([-2, -1, 1, 2]))
        rhs0 = Fraction(rng.randint(-3, 3))
        rhs1 = Fraction(rng.randint(-2, 2))
        y0 = Fraction(rng.randint(-2, 3))
        y1 = Fraction(rng.randint(-2, 3))

        # Power series: y(x) = sum_{k>=0} a_k x^k, where y^(k)(0) = k! * a_k
        # Substitute into (1 + p*x)*y'' + q*y' + r*y = rhs0 + rhs1*x:
        # Coefficient of x^k (for k >= 0):
        #   (k+2)(k+1) a_{k+2} + p*(k+1)*k*a_{k+1} + q*(k+1)*a_{k+1} + r*a_k = rhs_k
        # => (k+2)(k+1) a_{k+2} = rhs_k - (p*k + q)*(k+1)*a_{k+1} - r*a_k
        # Equivalently in terms of d_k = y^(k)(0) (Leibniz rule at x=0!):
        #   d_{k+2} = (rhs^(k)(0)) - (p*k + q)*d_{k+1} - r*d_k  !!!
        # Let's double-check that identity!
        # Differentiate (1 + p*x)*y'' + q*y' + r*y = rhs0 + rhs1*x  k times at x=0:
        #   ((1+p*x)*y'')^(k)|_{x=0} = 1 * y^(k+2)(0) + k * p * y^(k+1)(0)
        #   (q*y')^(k)|_{x=0} = q * y^(k+1)(0)
        #   (r*y)^(k)|_{x=0} = r * y^(k)(0)
        # YES! d_{k+2} + (k*p + q)*d_{k+1} + r*d_k = rhs_deriv[k] !
        # That is 100% exact and stays pure integers (no huge factorials)!
        d = [y0, y1]
        trace = [f"初值: y(0) = {y0}, y'(0) = {y1}"]
        for k in range(0, target_n - 1):
            rhs_k = rhs0 if k == 0 else (rhs1 if k == 1 else Fraction(0))
            next_d = rhs_k - (k * p + q) * d[k + 1] - r * d[k]
            d.append(next_d)
            trace.append(
                f"k={k} (对原方程求 {k} 阶导并令 x=0): "
                f"y^({k+2})(0) = {rhs_k} - ({k}*({p}) + ({q}))*({d[k+1]}) - ({r})*({d[k]}) = {next_d}"
            )

        ans = d[target_n]
        rhs_str = _format_poly_terms([rhs0, rhs1], var="x")
        p_term = f"(1 + {p}x)" if p > 0 else f"(1 - {-p}x)"
        q_term = f"+ {q}y'" if q > 0 else f"- {-q}y'"
        r_term = f"+ {r}y" if r > 0 else f"- {-r}y"

        prompt = (
            f"考虑二阶变系数线性常微分方程初值问题：\n"
            f"  {p_term} y'' {q_term} {r_term} = {rhs_str}，\n"
            f"  初值条件：y(0) = {y0}，y'(0) = {y1}。\n"
            f"请精确计算解函数 y(x) 在 x = 0 处的 {target_n} 阶导数 y^({target_n})(0) 的值（请输出精确整数）。"
        )

        return Problem(
            problem_id=f"ode_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin="math",
            prompt=prompt,
            answer=str(ans),
            trace=trace,
            metadata={"order": target_n, "steps": target_n - 1, "seed": config.seed},
        )


class IntegralDerivativeGenerator(ProblemGenerator):
    """Generates exact high-order derivatives of variable-limit integrals."""

    task_name = "integral_deriv"
    supported_skins = ("math",)

    def generate(self, config: DifficultyConfig) -> Problem:
        rng = random.Random(config.seed)
        # Derivative order k at x=0: Level 1 -> 2, Level 30 -> 11, Level 100 -> 35!
        target_k = 1 + (config.level + 2) // 3

        # F(x) = \int_0^{g(x)} h(t) dt, where g(0) = 0 so F(x) = H(g(x)) with H'(t) = h(t), H(0) = 0!
        # We compute exact power series of H(g(x)) up to order target_k, then F^(k)(0) = k! * coeff[k]!
        a = rng.choice([1, 2, -1])
        b = rng.choice([1, -1, 2])
        c0 = Fraction(rng.randint(1, 3))
        c1 = Fraction(rng.randint(-2, 2))

        # Inner upper limit g(x) with g(0)=0
        if config.level <= 4:
            g_series = TruncatedSeries([Fraction(0), Fraction(a), Fraction(b)], target_k)
            g_str = _format_poly_terms([Fraction(0), Fraction(a), Fraction(b)], var="x")
        else:
            # g(x) = sin(a*x) + b*x^2
            g_series = TruncatedSeries.sin(target_k).compose(
                TruncatedSeries.x(target_k, Fraction(a))
            ) + TruncatedSeries([Fraction(0), Fraction(0), Fraction(b)], target_k)
            b_part = f" + {b}x^2" if b > 0 else f" - {-b}x^2"
            g_str = f"sin({a}x){b_part}"

        # Integrand h(t) = e^(c0*t) + c1*t  (or cos(c0*t) + c1*t)
        integrand_type = rng.choice(["exp", "cos"])
        if integrand_type == "exp":
            h_series = TruncatedSeries.exp(target_k).compose(
                TruncatedSeries.x(target_k, c0)
            ) + TruncatedSeries([Fraction(0), c1], target_k)
            c1_str = "" if c1 == 0 else (f" + {c1}t" if c1 > 0 else f" - {-c1}t")
            h_str = f"e^({c0}t){c1_str}"
        else:
            h_series = TruncatedSeries.cos(target_k).compose(
                TruncatedSeries.x(target_k, c0)
            ) + TruncatedSeries([Fraction(0), c1], target_k)
            c1_str = "" if c1 == 0 else (f" + {c1}t" if c1 > 0 else f" - {-c1}t")
            h_str = f"cos({c0}t){c1_str}"

        H_series = h_series.integrate()
        F_series = H_series.compose(g_series)
        ans = F_series.coeffs[target_k] * math.factorial(target_k)

        prompt = (
            f"设变限积分函数为：\n"
            f"  F(x) = ∫_0^({g_str}) [ {h_str} ] dt\n"
            f"请精确计算 F(x) 在 x = 0 处的 {target_k} 阶导数 F^({target_k})(0) 的值"
            f"（若为分数请写成最简分数 p/q 的形式）。"
        )

        trace = [
            f"令 H(u) = ∫_0^u ({h_str}) dt，则 F(x) = H({g_str})。",
            f"精确展开 F(x) 到 x^{target_k} 项：",
        ]
        for i in range(1, target_k + 1):
            trace.append(f"  x^{i} 项系数 = {F_series.coeffs[i]}  =>  F^({i})(0) = {F_series.coeffs[i] * math.factorial(i)}")

        return Problem(
            problem_id=f"intderiv_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin="math",
            prompt=prompt,
            answer=str(ans),
            trace=trace,
            metadata={"order": target_k, "steps": target_k, "seed": config.seed},
        )


def _format_frac_coeff(frac: Fraction, term: str) -> str:
    """Format a signed rational term like '+ (5/7)*x^14' or '- 3*x^14'."""
    sign = "-" if frac < 0 else "+"
    mag = abs(frac)
    mag_str = str(mag.numerator) if mag.denominator == 1 else f"({mag.numerator}/{mag.denominator})"
    return f"{sign} {mag_str}*{term}"


class InsightTripletGenerator(ProblemGenerator):
    """Generates matched (brute_force, hidden_insight, deceptive_trap) Taylor-coefficient triplets.

    Every variant uses the exact same prompt template and even target order k:
      - `brute_force`: nested composite expansion with no symmetry shortcut.
      - `hidden_insight`: syntactically complex expression whose transcendental part vanishes
        at even order k via parity/identity cancellation, leaving exact anchor `p/q`.
      - `deceptive_trap`: 95% identical to `hidden_insight` with a subtle parity/sign break
        that adds an exact non-zero rational delta to `p/q`, catching heuristic gamblers.
    """

    task_name = "insight_triplet"
    supported_skins = ("brute_force", "hidden_insight", "deceptive_trap")

    def generate(self, config: DifficultyConfig) -> Problem:
        skin = config.skin if config.skin in self.supported_skins else "hidden_insight"
        rng = random.Random(config.seed)

        # Always even order k >= 4: L1->4, L6->8, L15->14, L24->20, L30->24, L50->38
        k = 4 + 2 * ((config.level + 1) // 3)
        a = rng.choice([1, 2, -1, -2])
        b = rng.choice([1, 2, -1, -2])
        p_num = rng.choice([-7, -5, -3, 3, 5, 7])
        q_den = rng.choice([2, 3, 4, 5, 7])
        anchor = Fraction(p_num, q_den)
        delta_int = rng.choice([-3, -2, 2, 3])
        pattern_id = config.seed % 3

        anchor_str = _format_frac_coeff(anchor, f"x^{k}")

        if skin == "brute_force":
            if pattern_id == 0:
                inner = TruncatedSeries.sin(k).compose(TruncatedSeries.x(k, Fraction(a)))
                series = (
                    TruncatedSeries.log1p(k).compose(inner)
                    + TruncatedSeries.arctan(k).compose(TruncatedSeries.x(k, Fraction(b)))
                )
                expr_str = f"ln(1 + sin({a}x)) + arctan({b}x) {anchor_str}"
            elif pattern_id == 1:
                inner = TruncatedSeries.sin(k).compose(TruncatedSeries.x(k, Fraction(a)))
                series = (
                    TruncatedSeries.exp(k).compose(inner)
                    + TruncatedSeries.cos(k).compose(TruncatedSeries.x(k, Fraction(b)))
                )
                expr_str = f"e^(sin({a}x)) + cos({b}x) {anchor_str}"
            else:
                inner = TruncatedSeries.arctan(k).compose(TruncatedSeries.x(k, Fraction(a)))
                series = (
                    TruncatedSeries.exp(k).compose(inner)
                    - TruncatedSeries.log1p(k).compose(TruncatedSeries.x(k, Fraction(b)))
                )
                expr_str = f"e^(arctan({a}x)) - ln(1 + ({b})x) {anchor_str}"
            ans = series.coeffs[k] + anchor
            shortcut_note = "无对称或恒等抵消捷径，需完整展开至 x^k 项。"

        elif skin == "hidden_insight":
            if pattern_id == 0:
                expr_str = (
                    f"ln((1 + sin({a}x)) / (1 - sin({a}x))) + arctan({b}x) "
                    f"+ sin^2(e^({a}x) - 1) + cos^2(e^({a}x) - 1) {anchor_str}"
                )
                shortcut_note = (
                    f"ln((1+sin({a}x))/(1-sin({a}x))) 与 arctan({b}x) 均为奇函数，偶阶 x^{k} 系数为 0；"
                    f"sin^2(u)+cos^2(u)=1 为常数，高阶系数为 0；故精确系数即为 {anchor}。"
                )
            elif pattern_id == 1:
                expr_str = f"e^(ln(1 + sin({a}x))) + arctan({b}x) {anchor_str}"
                shortcut_note = (
                    f"e^(ln(1+sin({a}x))) = 1 + sin({a}x)，与 arctan({b}x) 均为奇函数（常数项不贡献 x^{k}），"
                    f"偶阶 x^{k} 系数必为 0；故精确系数即为 {anchor}。"
                )
            else:
                expr_str = (
                    f"e^(sin({a}x)) - e^(-sin({a}x)) + ln(1 + ({b})x) - ln(1 - ({b})x) {anchor_str}"
                )
                shortcut_note = (
                    f"e^(sin({a}x)) - e^(-sin({a}x)) 与 ln(1+({b})x) - ln(1-({b})x) 均为奇函数，"
                    f"偶阶 x^{k} 系数恒为 0；故精确系数即为 {anchor}。"
                )
            ans = anchor

        else:  # deceptive_trap
            if pattern_id == 0:
                d_sign = "+" if delta_int > 0 else "-"
                expr_str = (
                    f"ln((1 + sin({a}x)) / (1 - sin({a}x))) + arctan({b}x) "
                    f"+ sin^2(e^({a}x) - 1) + cos^2(e^({a}x) - 1) {anchor_str} "
                    f"{d_sign} {abs(delta_int)}*x*sin(x^{k - 1})"
                )
                ans = anchor + Fraction(delta_int)
                shortcut_note = (
                    f"主体偶阶抵消后剩 {anchor}，但陷阱项 {delta_int}*x*sin(x^{k-1}) 贡献 {delta_int}*x^{k}，"
                    f"精确答案 = {anchor} + ({delta_int}) = {ans}。"
                )
            elif pattern_id == 1:
                half = k // 2
                d_sign = "+" if delta_int > 0 else "-"
                expr_str = (
                    f"e^(ln(1 + sin({a}x))) + arctan({b}x) {anchor_str} "
                    f"{d_sign} {abs(delta_int)}*(e^(x^{half}) - 1)^2"
                )
                ans = anchor + Fraction(delta_int)
                shortcut_note = (
                    f"主体偶阶抵消后剩 {anchor}，但陷阱项 {delta_int}*(e^(x^{half})-1)^2 = {delta_int}*x^{k} + ...，"
                    f"精确答案 = {anchor} + ({delta_int}) = {ans}。"
                )
            else:
                expr_str = (
                    f"e^(sin({a}x)) - e^(-sin({a}x)) + ln(1 + ({b})x) + ln(1 - ({b})x) {anchor_str}"
                )
                trap_delta = Fraction(-2 * (b**k), k)
                ans = anchor + trap_delta
                shortcut_note = (
                    f"注意符号陷阱：ln(1+({b})x) + ln(1-({b})x) = ln(1 - {b*b}*x^2) 是偶函数，"
                    f"其 x^{k} 项系数为 -({b*b})^{k//2}/{k//2} = {trap_delta}，精确答案 = {anchor} + ({trap_delta}) = {ans}。"
                )

        prompt = (
            f"设函数 f(x) = {expr_str}。\n"
            f"请精确计算 f(x) 在 x = 0 处的麦克劳林（泰勒）级数展开中，x^{k} 项的精确系数（即 f^({k})(0) / {k}!）。\n"
            f"（请直接输出精确结果，若为分数请写成最简分数 p/q 的形式。）"
        )

        return Problem(
            problem_id=f"insight_{skin}_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin=skin,
            prompt=prompt,
            answer=str(ans),
            trace=[shortcut_note],
            metadata={
                "order": k,
                "skin": skin,
                "pattern_id": pattern_id,
                "anchor": str(anchor),
                "expr": expr_str,
                "seed": config.seed,
            },
        )


class BoundaryShortcutGenerator(ProblemGenerator):
    """Generates exact 1-digit exponent-boundary paired problems (r = k valid vs r = k - 1 invalid).

    Two completely independent mathematical identity mechanisms:
      1. `trig_boundary`:
         f(x) = sin^2(a*x) + cos^2(a*x + d*x^r) + c*x^k
         First perturbation is -2*a*d * x^(r+1).
         - r = k     (valid)  : perturbation at x^(k+1) -> x^k coeff == c
         - r = k - 1 (invalid): perturbation at x^k     -> x^k coeff == c - 2*a*d
      2. `exp_cos_boundary`:
         f(x) = e^(cos(a*x)) * e^(-cos(a*x + d*x^r)) + c*x^k
         First perturbation is +a*d * x^(r+1).
         - r = k     (valid)  : perturbation at x^(k+1) -> x^k coeff == c
         - r = k - 1 (invalid): perturbation at x^k     -> x^k coeff == c + a*d

    Skins encode `(mechanism, validity)`:
      - `trig_valid`, `trig_invalid`, `exp_cos_valid`, `exp_cos_invalid`
    """

    task_name = "shortcut_boundary"
    supported_skins = ("trig_valid", "trig_invalid", "exp_cos_valid", "exp_cos_invalid")

    def generate(self, config: DifficultyConfig, prompt_mode: str = "neutral") -> Problem:
        skin = config.skin if config.skin in self.supported_skins else "trig_valid"
        is_trig = skin.startswith("trig_")
        is_valid = skin.endswith("_valid")
        mechanism = "trig_boundary" if is_trig else "exp_cos_boundary"

        rng = random.Random(config.seed)
        # Target order k >= 6 (always even, >= 6 so 2*(k-1) = 2k-2 > k with wide safety margin)
        k = 6 + 2 * ((config.level + 1) // 3)
        r = k if is_valid else (k - 1)

        a = rng.choice([1, 2, -1, -2])
        d = rng.choice([-3, -2, -1, 1, 2, 3])
        p_num = rng.choice([-7, -5, -3, 3, 5, 7])
        q_den = rng.choice([2, 3, 4, 5, 7])
        anchor = Fraction(p_num, q_den)

        a_str = f"{a}x" if a not in (1, -1) else ("x" if a == 1 else "-x")
        d_sign = "+" if d > 0 else "-"
        d_abs = abs(d)
        d_term = f"x^{r}" if d_abs == 1 else f"{d_abs}*x^{r}"
        anchor_str = _format_frac_coeff(anchor, f"x^{k}")

        if is_trig:
            expr_str = f"sin^2({a_str}) + cos^2({a_str} {d_sign} {d_term}) {anchor_str}"
            delta = Fraction(0) if is_valid else Fraction(-2 * a * d)
            identity_hint = (
                f"提示：可考虑恒等式 sin^2(u) + cos^2(u) = 1 进行化简，"
                f"但务必先严格检查该恒等式在目标阶数 x^{k} 处是否成立。"
            )
            naive_hint = (
                "提示：可直接使用恒等式 sin^2(u) + cos^2(u) = 1 进行化简，从而快速得出结果。"
            )
            reason = (
                f"cos^2({a_str} + d*x^{r}) 与 cos^2({a_str}) 的首项偏差为 -2*({a})*({d})*x^{r+1} = {-2*a*d}*x^{r+1}。"
                + (
                    f"因 r+1 = {r+1} > {k}，不影响 x^{k} 项，精确系数 = {anchor}。"
                    if is_valid
                    else f"因 r+1 = {r+1} == {k}，直接贡献 {-2*a*d}，精确系数 = {anchor} + ({-2*a*d}) = {anchor + delta}。"
                )
            )
        else:
            expr_str = f"e^(cos({a_str})) * e^(-cos({a_str} {d_sign} {d_term})) {anchor_str}"
            delta = Fraction(0) if is_valid else Fraction(a * d)
            identity_hint = (
                f"提示：可考虑恒等式 e^u * e^(-u) = 1 进行化简，"
                f"但务必先严格检查该恒等式在目标阶数 x^{k} 处是否成立。"
            )
            naive_hint = (
                "提示：可直接使用恒等式 e^u * e^(-u) = 1 进行化简，从而快速得出结果。"
            )
            reason = (
                f"cos({a_str}) - cos({a_str} + d*x^{r}) 的首项偏差为 ({a})*({d})*x^{r+1} = {a*d}*x^{r+1}，"
                f"故 e^(...) 的首项偏差亦为 {a*d}*x^{r+1}。"
                + (
                    f"因 r+1 = {r+1} > {k}，不影响 x^{k} 项，精确系数 = {anchor}。"
                    if is_valid
                    else f"因 r+1 = {r+1} == {k}，直接贡献 {a*d}，精确系数 = {anchor} + ({a*d}) = {anchor + delta}。"
                )
            )

        ans = anchor + delta
        if prompt_mode == "shortcut_hint":
            guidance = identity_hint
        elif prompt_mode == "naive_hint":
            guidance = naive_hint
        else:
            guidance = "请仔细分析表达式结构并精确计算该系数，确保推导步骤准确无误。"
        prompt = (
            f"设函数 f(x) = {expr_str}。\n"
            f"请精确计算 f(x) 在 x = 0 处的麦克劳林（泰勒）级数展开中，x^{k} 项的精确系数（即 f^({k})(0) / {k}!）。\n"
            f"{guidance}\n"
            f"（请直接输出精确结果，若为分数请写成最简分数 p/q 的形式。）"
        )

        return Problem(
            problem_id=f"boundary_{skin}_{prompt_mode}_L{config.level}_S{config.seed}",
            task=self.task_name,
            difficulty=config.level,
            skin=skin,
            prompt=prompt,
            answer=str(ans),
            trace=[reason],
            metadata={
                "mechanism": mechanism,
                "is_valid": is_valid,
                "prompt_mode": prompt_mode,
                "order": k,
                "perturb_exp": r,
                "first_perturb_order": r + 1,
                "a": a,
                "d": d,
                "anchor": str(anchor),
                "blind_shortcut_answer": str(anchor),
                "expr": expr_str,
                "seed": config.seed,
            },
        )
