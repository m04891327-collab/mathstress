# MathStress

[![Tests](https://github.com/m04891327-collab/mathstress/actions/workflows/tests.yml/badge.svg)](https://github.com/m04891327-collab/mathstress/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**MathStress** is a zero-dependency, contamination-free procedural benchmark generator and adaptive phase-transition probing suite for stress-testing Large Language Model (LLM) mathematical reasoning—and for interactive human calculus practice.

Instead of relying on static, saturated datasets, MathStress procedurally synthesizes mathematically exact problems with **continuously scalable difficulty (`Level 1` – `Level 100`)** and **isomorphic surface representations** (`math`, `function`, `story`).

## Key Features
- **Zero External Dependencies**: Pure Python 3.10+ standard library (`fractions.Fraction` exact rational power series engine $\mathbb{Q}[x]/(x^{N+1})$, deterministic graph simulator, stdlib OpenAI-compatible HTTP client, and native SVG/HTML plotting).
- **6 Scalable Problem Generators** (3-Track Core Calculus + Isomorphic State-Tracking):
  - `taylor_limit`: High-order cancellation $0/0$ limits via exact nested Taylor expansions (up to 35th order at Level 100).
  - `piecewise_smooth`: Multi-knot $C^k$ smoothness parameter-inversion problems (up to 34 knots, $C^4$).
  - `ode_ivp`: High-order derivatives $y^{(n)}(0)$ of variable-coefficient linear ODE IVPs (up to 102nd order).
  - `integral_deriv`: High-order derivatives $F^{(k)}(0)$ of nested variable-limit integrals.
  - `sequence`: Exact piecewise-linear recurrence / iterated function evaluation (`math` / `function` / `story` skins).
  - `graph_walk`: Dynamic toggling-switch directed graph state tracking (`math` / `story` skins for isomorphic robustness studies).
- **Adaptive Coarse-to-Fine Phase-Transition Probing (`adaptive.py`)**:
  - 4-stage algorithm: **Fibonacci Coarse Sweep** (`1, 2, 3, 5, 8, 13, 21, 34, 55, 89`) → **Binary Narrowing** → **Dense Fine Sweep** until two consecutive `0%` levels → **Plateau Midpoint Verification (`max_plateau_gap`)** to detect hidden local dips between distant nodes, plus a 5×-faster **Speculative Wave Batching** mode (`--coarse-only`).
  - Multi-gateway support (**SiliconFlow**, **TokenPlus**, or any OpenAI-compatible endpoint) with `reasoning_effort` / `enable_thinking` control, HTTP 4xx/5xx outage protection, and fault-tolerant per-model JSONL caching.
- **Methodology & Failure-Mode Anatomy (`analysis.py`)**:
  - Empirical test-time token scaling law fitting ($T(L) = c \cdot L^\alpha$), zero-error probing cost-savings benchmarks, and mutually exclusive failure-mode dissection (`math_error`, `sign_flip_error`, `token_truncation`, `format_miss`, `timeout`) with pure-SVG publication charts.
- **Built-in Local Web Mini-App (`web.py`) & Interactive HTML Dashboard**: Human self-practice quiz, manual copy-to-LLM mode, live API stress testing, and log-scale collapse curves with ceiling bar charts.

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Launch the interactive local web mini-app (or double-click run_mathstress.bat on Windows)
python -m mathstress.cli web

# Generate reproducible problems from CLI
python -m mathstress.cli generate --task ode_ivp --difficulty 12 --count 2 --show-answer

# Run adaptive multi-model evaluation (supports siliconflow or tokenplus via .env)
python scripts/run_turbo_full_benchmark.py --provider tokenplus --group custom --models "model_id" --coarse-only

# Run isomorphic skinning robustness study (math vs story)
python scripts/run_isomorphic_skin_study.py --provider tokenplus --task graph_walk --models "model_id"
```

See [docs/usage.md](docs/usage.md) for full Python API, multi-gateway `.env` setup, and benchmarking workflows, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap
- [x] `v0.1.0`: Core framework, exact piecewise recurrence generator (with isomorphic skins), dynamic graph walk generator, CLI quiz & export.
- [x] `v0.2.0`: Exact rational Calculus suite (`taylor_limit`, `piecewise_smooth`, `ode_ivp`, `integral_deriv`), Level 1–100 scaling, local Web Mini-App UI.
- [x] `v0.3.0`: Concurrent OpenAI-compatible evaluation engine, Adaptive Fibonacci + Binary-Narrowing probing, SVG/HTML dashboard generator, GitHub Actions CI.
- [x] `v0.4.0`: 5×-faster speculative Fibonacci wave batching (`--coarse-only`), dynamic level-scaled timeouts, balance-exhaustion auto-stop, interactive log-scale HTML dashboard (`1,111` cached evaluations across 21 models).
- [x] `v0.5.0`: 3-track Calculus (`taylor_limit` 22 models, `piecewise_smooth` 21 models, `ode_ivp` 12 models — `2,705` deduplicated evaluations) + 7-model `graph_walk` isomorphic skinning study (`280` evaluations) + same-base 9B thinking ablation (`GLM-4-9B` vs `GLM-Z1-9B`) + Stage-4 Plateau Midpoint Verification + `mathstress.analysis` methodology & failure-mode anatomy + JOSS `paper/paper.md` draft.
- [x] `v0.6.0`: Real generation-budget (`thinking_budget`) × 3-way prompt (`neutral` / `naive_hint` / `shortcut_hint`) × 1-digit exponent-boundary paired study (`BoundaryShortcutGenerator`, `1,152` evaluations across 2 families & 2 independent identity mechanisms) + 4D `InsightTripletGenerator` + ODE output-format burden ablation (`expanded` vs `factored_expr` safe AST grader, `100` evaluations) + multi-turn context pollution study (`192` evaluations) + `reasoning_tokens`/`finish_reason` telemetry + publication-grade Chinese HTML dossiers (`4,519` total evaluations).

## Citation

If you use MathStress in your research, please cite the software repository (JOSS manuscript draft in [paper/paper.md](paper/paper.md)):

```bibtex
@software{mathstress2026,
  author = {guhumiaomiao},
  title  = {MathStress: Procedural Mathematical Reasoning Benchmark and Adaptive Phase-Transition Probing Suite},
  year   = {2026},
  url    = {https://github.com/m04891327-collab/mathstress}
}
```
