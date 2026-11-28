# MathStress

**MathStress** is a zero-dependency, contamination-free procedural benchmark generator and adaptive evaluation suite for stress-testing Large Language Model (LLM) mathematical reasoning—and for interactive human calculus practice.

Instead of relying on static, saturated datasets, MathStress procedurally synthesizes mathematically exact problems with **continuously scalable difficulty (`Level 1` – `Level 100`)** and **isomorphic surface representations** (`math`, `function`, `story`).

## Key Features
- **Zero External Dependencies**: Pure Python 3.10+ standard library (`fractions.Fraction` exact rational power series engine $\mathbb{Q}[x]/(x^{N+1})$, deterministic graph simulator, stdlib HTTP client, and native SVG/HTML plotting).
- **6 Scalable Problem Generators**:
  - `taylor_limit`: High-order cancellation $0/0$ limits via exact nested Taylor expansions (up to 35th order at Level 100).
  - `piecewise_smooth`: Multi-knot $C^k$ smoothness parameter-inversion problems.
  - `ode_ivp`: High-order derivatives $y^{(n)}(0)$ of variable-coefficient linear ODE IVPs (up to 102nd order).
  - `integral_deriv`: High-order derivatives $F^{(k)}(0)$ of nested variable-limit integrals.
  - `sequence`: Exact piecewise-linear recurrence / iterated function evaluation (`math` / `function` / `story` skins).
  - `graph_walk`: Dynamic toggling-switch directed graph state tracking (`math` / `story` skins).
- **Adaptive Coarse-to-Fine Phase-Transition Probing (`adaptive.py`)**:
  - 3-stage algorithm: **Fibonacci Coarse Sweep** (`1, 2, 3, 5, 8, 13, 21, 34, 55, 89`) → **Binary Narrowing** → **Dense Fine Sweep** until two consecutive `0%` levels.
  - Fault-tolerant per-model JSONL caching (automatically ignores transient SSL/timeout/429 errors) and multi-model concurrent execution.
- **Built-in Local Web Mini-App (`web.py`)**: Interactive human self-practice quiz, manual copy-to-LLM mode, and live OpenAI-compatible API stress testing with downloadable SVG charts.

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Launch the interactive local web mini-app (or double-click run_mathstress.bat on Windows)
python -m mathstress.cli web

# Generate reproducible problems from CLI
python -m mathstress.cli generate --task taylor_limit --difficulty 12 --count 3 --show-answer

# Run adaptive multi-model evaluation (requires .env with OpenAI-compatible API key)
python scripts/run_turbo_full_benchmark.py --group tier1_fast --model-concurrency 4 --per-model-workers 5
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap
- [x] `v0.1.0`: Core framework, exact piecewise recurrence generator (with isomorphic skins), dynamic graph walk generator, CLI quiz & export.
- [x] `v0.2.0`: Exact rational Calculus suite (`taylor_limit`, `piecewise_smooth`, `ode_ivp`, `integral_deriv`), Level 1–100 scaling, local Web Mini-App UI.
- [x] `v0.3.0`: Concurrent OpenAI-compatible evaluation engine, Adaptive Fibonacci + Binary-Narrowing probing, SVG/HTML dashboard generator, GitHub Actions CI.
- [x] `v0.4.0`: 5x-faster speculative Fibonacci wave batching (`--coarse-only`), dynamic level-scaled timeouts, balance-exhaustion auto-stop, interactive log-scale HTML dashboard with ceiling bar charts and timeout-endpoint markers (`1,111` cached evaluations across 21 models).
- [ ] `v0.5.0`: Frontier 2026 lineup (Qwen4, Kimi K3.1, Gemini 4 / 3.8, GPT via TokenPlus/OpenRouter), 3rd benchmark track (`ode_ivp` / `graph_walk` isomorphic skinning), and JOSS `paper.md` manuscript.
