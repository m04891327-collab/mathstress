# Contributing to MathStress

Thank you for your interest in contributing to **MathStress**! Contributions of new procedural math/logic generators, evaluation adapters, bug fixes, and documentation improvements are warmly welcome.

## Development Setup

MathStress has **zero required runtime dependencies** (Python 3.10+ standard library only).

```bash
git clone https://github.com/m04891327-collab/mathstress.git
cd mathstress
pip install -e .
```

## Running the Test Suite

Before opening a pull request, ensure all unit tests pass:

```bash
# Linux / macOS
PYTHONPATH=src python -m unittest discover -s tests -v

# Windows PowerShell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v
```

## Adding a New Problem Generator

1. Subclass `ProblemGenerator` from `mathstress.core`.
2. Guarantee **100% exact ground truth** (prefer `fractions.Fraction`, arbitrary-precision integers, or deterministic discrete simulation—avoid floating-point rounding drift).
3. Ensure strict reproducibility via `DifficultyConfig.seed` and smooth difficulty scaling across `level = 1..100`.
4. Register the new generator in `src/mathstress/generators/__init__.py`, `src/mathstress/__init__.py`, `src/mathstress/cli.py`, `src/mathstress/evaluator.py`, and `src/mathstress/web.py`.
5. Add mathematical identity and high-level (`level=100`) unit tests in `tests/test_generators.py`.

## Reporting Issues & Feature Requests

Please open a GitHub Issue describing:
- Your Python version and OS;
- Minimal reproducible command or `(task, level, seed)` tuple;
- Expected vs. actual behavior.

## Code Style & Licensing

By contributing, you agree that your contributions will be licensed under the project's [MIT License](LICENSE). Never commit API keys (`.env`) or raw personal evaluation logs (`eval_results/`).
