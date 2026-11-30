# MathStress Usage Guide

## 1. Python Library API

```python
from mathstress import (
    DifficultyConfig,
    TaylorLimitGenerator,
    PiecewiseSmoothGenerator,
    OdeDerivativeGenerator,
    DynamicGraphGenerator,
)

# Generate a reproducible Level-12 Taylor limit problem
gen = TaylorLimitGenerator()
prob = gen.generate(DifficultyConfig(level=12, seed=42))
print(prob.prompt)
print("Exact Ground Truth:", prob.answer)
assert prob.check_answer(prob.answer)

# Isomorphic skinning: identical underlying math, different surface forms
g = DynamicGraphGenerator()
p_math = g.generate(DifficultyConfig(level=5, seed=7, skin="math"))
p_story = g.generate(DifficultyConfig(level=5, seed=7, skin="story"))
assert p_math.answer == p_story.answer
```

## 2. Local Interactive Web Mini-App

```bash
python -m mathstress.cli web
# Or on Windows: double-click run_mathstress.bat
```

The browser UI provides three tabs:
1. **Human Self-Practice**: Interactive quiz with instant checking, streak counter, and exact step-by-step derivation traces.
2. **Manual LLM Copy Mode**: One-click copy for arbitrary difficulty (`Level 1`–`100`) and toggleable ground truth.
3. **Live API Stress-Testing**: Concurrent OpenAI-compatible evaluation with instant dual-axis SVG charts.

## 3. Multi-Gateway Configuration (`.env`)

Create a local `.env` file in the repository root (automatically ignored by `.gitignore`):

```dotenv
# SiliconFlow (domestic direct)
SILICONFLOW_API_KEY=sk-...
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1

# TokenPlus (multi-provider aggregator, e.g., Qwen4 / Kimi K3.1 / Gemini / GPT)
TOKENPLUS_API_KEY=sk-...
TOKENPLUS_BASE_URL=https://api.tokenplus.cn/v1
```

## 4. Adaptive Phase-Transition Probing

```bash
# Pre-check available models on SiliconFlow or TokenPlus
python scripts/probe_models.py --provider tokenplus --list-matching qwen kimi gemini gpt

# Run full 3-track Calculus benchmark (taylor_limit, piecewise_smooth, ode_ivp)
python scripts/run_turbo_full_benchmark.py --provider tokenplus --models "model_a" "model_b" --coarse-only

# Run Isomorphic Skinning study (math vs story on graph_walk / sequence)
python scripts/run_isomorphic_skin_study.py --provider tokenplus --models "model_a" "model_b"

# Regenerate Markdown report, SVGs, and interactive double-clickable HTML dashboard
python scripts/run_turbo_full_benchmark.py --group summarize
```
