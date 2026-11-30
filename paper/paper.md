---
title: 'MathStress: A Zero-Dependency Procedural Benchmark Generator and Adaptive Phase-Transition Probing Suite for LLM Mathematical Reasoning'
tags:
  - Python
  - mathematics
  - large language models
  - procedural benchmarking
  - calculus
  - reasoning evaluation
authors:
  - name: guhumiaomiao
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: Undergraduate Researcher (Affiliation Placeholder)
    index: 1
date: 28 November 2026
bibliography: paper.bib
---

# Summary

**MathStress** is an open-source, zero-dependency Python package and interactive evaluation suite designed to synthesize contamination-free, exact-ground-truth mathematical reasoning benchmarks with continuously scalable difficulty (`Level 1` through `Level 100`). Rather than relying on static human-curated problem sets that rapidly saturate on frontier Large Language Models (LLMs), MathStress implements a pure-Python exact rational truncated power series engine ($\mathbb{Q}[x]/(x^{N+1})$) and deterministic discrete-state simulators to generate reproducible undergraduate-to-frontier calculus and algorithmic state-tracking tasks. In addition to procedural generation and isomorphic surface re-skinning (`math`, `function`, `story`), MathStress introduces an **Adaptive Coarse-to-Fine Phase-Transition Probing** algorithm (Fibonacci coarse sweep, optional speculative wave batching, binary bracket narrowing, and dense critical-band sweeping) that pinpoints each model's accuracy collapse threshold while substantially reducing API token consumption.

# Statement of Need

Static mathematical benchmarks—such as GSM8K [@cobbe2021gsm8k] and standard competition collections—have become heavily saturated and vulnerable to pre-training data contamination. Recent work demonstrates that superficial perturbations can dramatically alter LLM reasoning accuracy [@mirzadeh2024gsmsymbolic], while high-difficulty static benchmarks require costly manual curation [@glazer2024frontiermath]. Existing open-source benchmark generators published in JOSS, such as *HierarchyCraft* [@federico2026hierarchycraft] for hierarchical planning and *AMaze* [@godindubois2025amaze] for spatial maze navigation, highlight the value of procedural toolkits, yet researchers and educators lack a lightweight, zero-dependency Python toolkit focused specifically on **exact symbolic undergraduate calculus** (high-order Taylor cancellation limits, multi-knot $C^k$ smoothness parameter inversion, high-order variable-coefficient ODE derivatives, and nested variable-limit integrals) paired with **adaptive collapse-boundary discovery**.

MathStress addresses this gap for two primary audiences:

1. **AI Evaluation Researchers**: Provides reproducible, seed-controlled benchmarks with unambiguous exact rational answers (`p/q` or integers), isomorphic skinning controls (`math` vs. `story`), concurrent multi-provider OpenAI-compatible evaluation, fault-tolerant per-model caching, and publication-ready log-scale SVG/HTML visualizations.
2. **Mathematics Students and Educators**: Ships with an interactive CLI quiz (`mathstress play`) and a zero-dependency local web mini-app (`mathstress web`) providing unlimited self-practice problems with exact step-by-step derivation traces.

# Software Architecture

MathStress is implemented strictly in Python 3.10+ using only the standard library (`fractions`, `concurrent.futures`, `urllib.request`, `http.server`), eliminating dependency friction and floating-point precision drift. Its architecture comprises four decoupled layers:

- **Core Abstractions (`mathstress.core`)**: Defines `DifficultyConfig`, `Problem` (carrying exact answers, full step-by-step traces, and normalized checking), and the `ProblemGenerator` interface.
- **Procedural Generators (`mathstress.generators`)**:
  - *Exact Calculus Suite (`calculus.py`)*: Backed by `TruncatedSeries` over $\mathbb{Q}[x]/(x^{N+1})$, providing `TaylorLimitGenerator` (up to 35th-order nested expansions), `PiecewiseSmoothGenerator` (up to 34-knot $C^4$ smoothness inversion), `OdeDerivativeGenerator` (up to 102nd-order derivatives $y^{(n)}(0)$ via Leibniz recurrence), and `IntegralDerivativeGenerator`.
  - *Isomorphic State-Tracking Suite (`sequence.py`, `graph_walk.py`)*: Provides exact piecewise-linear recurrences (`math`/`function`/`story` skins) and dynamic toggling-switch directed graphs (`math`/`story` skins).
- **Adaptive Probing & Concurrent Evaluation (`evaluator.py`, `adaptive.py`)**: Implements an OpenAI-compatible HTTP runner with exponential `HTTP 429` backoff, HTTP `4xx`/`5xx` outage protection, per-model error-isolated JSONL caching (separating genuine latency-wall timeouts from transient network/billing errors), and a 4-stage adaptive probing algorithm (Fibonacci coarse sweep $\rightarrow$ binary bracket narrowing $\rightarrow$ dense critical-band sweep $\rightarrow$ plateau midpoint verification to catch hidden local dips, plus a `--coarse-only` speculative wave mode).
- **Methodology Analysis & Interactive Interfaces (`analysis.py`, `cli.py`, `web.py`, `scripts/`)**: Provides empirical token scaling-law regression, probing cost-savings simulation, mutually exclusive failure-mode anatomy, CLI generation, an interactive web practice/evaluation app, and self-contained offline HTML/SVG dashboards.

# Illustrative Benchmark Results & Methodology Analysis

To demonstrate MathStress in practice, we conducted a controlled pure-text (tool-disabled) sweep across 22 open-weight and frontier models spanning seven model families and four parameter tiers (`<=10B`, `27B–36B`, `100B–1T`, and `1T+`) across three Calculus tracks—`taylor_limit` (22 models), `piecewise_smooth` (21 models), and `ode_ivp` (12 models)—totaling **2,705 deduplicated records** (1,930 error-free completions plus latency-wall timeout endpoints under strict $N=5$ budget-bounded accuracy), complemented by a 7-model **280-record** isomorphic skinning study on `graph_walk` (`math` vs. `story`). Four quantitative findings emerge directly from `mathstress.analysis`:

1. **Empirical Linear Token Scaling & Probing Efficiency**: On `DeepSeek-V4.1-Flash` across 38 evaluated `taylor_limit` levels, mean completion tokens follow an empirical near-linear power law $T(L) \approx 234.7 \cdot L^{0.997}$ ($R^2 = 0.934$). Under this empirical cost model, MathStress adaptive probing achieves **0.0-level threshold localization error** while reducing weighted token cost by **68.9% overall** (**71.3%** in the frontier regime $L^* \in [36, 85]$) relative to linear grid scanning, and by **66.4%** in the small-model regime ($L^* \in [2, 12]$) relative to naive binary search.
2. **Parameter Wall vs. Test-Time Reasoning & Same-Base Ablation**: Across all three Calculus tracks, non-thinking models from 4B up to 671B (`DeepSeek-V3`) hit a rigid competence ceiling (`Max >=40%` at `L3–L9` on `taylor_limit`, `L2–L6` on `piecewise_smooth`, and `L1–L6` on `ode_ivp`). In a controlled 9B same-family ablation, enabling test-time reasoning (`GLM-Z1-9B` vs. `GLM-4-9B`) jumped `piecewise_smooth` competence from `Last 100% = L1 / Max >=40% = L4` to **`L8 / L10`**, surpassing 671B non-thinking `DeepSeek-V3` (`L3 / L6`) with $75\times$ fewer parameters, and improved `ode_ivp` by $4\times$ (`L4` vs. `L1`). Among frontier thinking models, `DeepSeek-V4.1-Flash` became the first model to conquer **`Level 100` (`100%`) on `piecewise_smooth`**, while still collapsing at **`L72–L74` on `taylor_limit`** and **`L27–L30` on `ode_ivp`**, confirming zero benchmark saturation.
3. **Dominant Failure-Mode Shift**: Dissecting all 1,279 empirical failures into mutually exclusive root causes reveals a sharp qualitative transition: small (`<=10B`) and large (`100B+`) non-thinking models fail predominantly due to **genuine mathematical errors (29.9%–38.0%) and token-cap truncation (59.2%–82.0%)**; by contrast, across 780 thinking-model failures, **genuine mathematical errors drop to just 1.8%** while **95.5% shift to the latency/compute timeout wall**.
4. **Isomorphic Skinning Convergence (`graph_walk`)**: On identical underlying graph-walk seeds (`Levels 2, 5, 10, 15`), smaller models exhibit large, family-dependent swings between `math` and `story` skins (`Qwen3.5-4B`: `30.0%` vs. `60.0%`, `-30.0%`; `GLM-Z1-9B`: `0.0%` vs. `25.0%`, `-25.0%`; `GLM-4-9B`: `25.0%` vs. `15.0%`, `+10.0%`), whereas frontier reasoning models converge toward structural invariance (`GLM-5.3-Flash`: `95.0%` vs. `90.0%`; `DeepSeek-V4.1-Flash`: **`100.0%` vs. `100.0%`**, `0.0%` drop).

> *Limitations & Future Extensions*: Our open-weight benchmark sweep spans seven model families under strict pure-text, tool-disabled API protocols; closed-weight Western frontier models (e.g., GPT, Gemini, Claude) and additional calculus tracks (`integral_deriv`) remain natural community extensions supported out of the box via MathStress's multi-provider CLI.

# Acknowledgements

We thank the open-source Python and AI evaluation communities for inspiration and tooling standards.

# References
