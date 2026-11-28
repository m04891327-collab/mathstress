"""Prefill tier1_small caches with provider-friendly settings.

The provider key cannot sustain `3 x 5` concurrency for Qwen3-family reasoning
models: default thinking emits 3k-4k reasoning tokens per call and every request
exceeds the benchmark's 160 s timeout (and has triggered HTTP 429).  This script
fills the same per-model caches used by `run_turbo_full_benchmark.py` with lower
concurrency and longer timeouts, so the official command can then reuse the
caches and finish deterministically.

Qwen3 / Qwen3.5 have an official non-thinking mode (`enable_thinking=false`)
which is used here to keep runtime/cost bounded; R1-0528 and GLM keep their
default behaviour.  Every record is produced by the same generators, seeds and
answer checker as the benchmark itself.

Usage:
  python scripts/run_tier1_prefill.py
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import run_adaptive_probe
from mathstress.evaluator import (
    EVAL_GENERATORS,
    call_openai_compatible,
    extract_final_answer,
    load_dotenv,
)

TASKS = ["taylor_limit", "piecewise_smooth"]

# (model, max_tokens, workers, timeout, extra_body)
MODEL_SPECS: list[tuple[str, int, int, int, dict | None]] = [
    ("THUDM/GLM-4-9B-0414", 2048, 3, 160, None),
    ("Qwen/Qwen3-8B", 2048, 2, 240, {"enable_thinking": False}),
    ("Qwen/Qwen3.5-9B", 2048, 2, 240, {"enable_thinking": False}),
    ("Qwen/Qwen3.5-4B", 2048, 2, 300, {"enable_thinking": False}),
    ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", 3072, 1, 420, None),
]


def make_eval_fn(
    base_url: str,
    api_key: str,
    model: str,
    task: str,
    max_tokens: int,
    timeout: int,
    extra_body: dict | None,
):
    def _eval(lvl: int, seed: int, prob) -> dict:
        resp = call_openai_compatible(
            base_url=base_url,
            api_key=api_key,
            model=model,
            user_prompt=prob.prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            max_retries=2,
            extra_body=extra_body,
        )
        pred = extract_final_answer(resp["content"]) if resp["error"] is None else ""
        ok = (resp["error"] is None) and prob.check_answer(pred)
        return {
            "model": model,
            "task": task,
            "problem_id": prob.problem_id,
            "level": lvl,
            "seed": seed,
            "ground_truth": prob.answer,
            "predicted": pred,
            "correct": ok,
            "elapsed_sec": resp["elapsed_sec"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "error": resp["error"],
        }

    return _eval


def main() -> None:
    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")

    save_dir = "eval_results"
    os.makedirs(save_dir, exist_ok=True)
    t_start = time.perf_counter()

    for model, max_tok, workers, timeout, extra_body in MODEL_SPECS:
        for task in TASKS:
            print(f"\n{'='*70}", flush=True)
            print(
                f"  PREFILL {model} | {task} | workers={workers} timeout={timeout}s "
                f"extra={extra_body} | {datetime.now().strftime('%H:%M:%S')}",
                flush=True,
            )
            print(f"{'='*70}", flush=True)
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in model)
            cache_file = os.path.join(save_dir, f"cache_{task}_{safe}.jsonl")
            legacy = os.path.join(save_dir, f"adaptive_cache_{task}.jsonl")
            t0 = time.perf_counter()
            res = run_adaptive_probe(
                model=model,
                task=task,
                base_url=base_url,
                api_key=api_key,
                samples_per_level=5,
                base_seed=2000,
                max_tokens=max_tok,
                timeout=timeout,
                max_workers=workers,
                max_fine_span=8,
                cache_path=cache_file,
                extra_cache_paths=[legacy],
                eval_fn=make_eval_fn(base_url, api_key, model, task, max_tok, timeout, extra_body),
                verbose=True,
            )
            print(
                f"  DONE {model} | {task} | levels={len(res['levels'])} "
                f"last100=L{res['last_100_level']} collapse=L{res['collapse_level']} "
                f"elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    print(f"\nALL PREFILL DONE in {time.perf_counter()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
