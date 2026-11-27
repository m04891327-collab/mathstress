# MathStress

**MathStress** is an open-source, contamination-free procedural benchmark generator for stress-testing Large Language Model (LLM) reasoning—and for interactive human math practice.

Instead of relying on static, saturated datasets, MathStress procedurally synthesizes mathematically exact problems with **continuously scalable difficulty** (depth, branching, state size) and **isomorphic representations** (same underlying math rendered as a recurrence, iterated function, or word problem).

## Key Features
- **Zero-Contamination Procedural Generation**: Seed-controlled reproducible instances.
- **Exact Ground-Truth Solver**: Uses exact rational arithmetic (`fractions.Fraction`) and deterministic graph algorithms—no floating-point drift.
- **Isomorphic Skinning**: Render the exact same mathematical instance across multiple surface forms (`math`, `function`, `story`) to test structural understanding vs. pattern matching.
- **Dual Mode**:
  - `generate`: Export JSONL benchmark suites for LLM evaluation.
  - `play`: Interactive CLI quiz mode for human self-practice with step-by-step traces.

## Quickstart

```bash
# Install in editable mode
pip install -e .

# Generate a batch of problems for LLM evaluation
python -m mathstress.cli generate --task sequence --difficulty 3 --count 5 --skin math

# Play an interactive self-quiz (human mode!)
python -m mathstress.cli play --task sequence --difficulty 2
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap
- [x] `v0.1.0`: Core framework, exact piecewise recurrence generator (with isomorphic skins), dynamic graph walk generator, CLI quiz & export.
- [ ] `v0.2.0`: Symbolic calculus generator (SymPy-backed derivative/integral/limit perturbations) & LLM evaluation harness with accuracy-collapse plotting.
- [ ] `v0.3.0`: Linear algebra / matrix transformation chain module.
