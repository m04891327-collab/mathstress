"""Run a fast, live-logging concurrent 2026 Chinese LLM tier sweep on MathStress."""

from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.core import DifficultyConfig
from mathstress.evaluator import (
    EVAL_GENERATORS,
    call_openai_compatible,
    extract_final_answer,
    load_dotenv,
    render_multi_model_svg,
)


def run_model_fast(
    base_url: str,
    api_key: str,
    model: str,
    task: str,
    levels: list[int],
    samples_per_level: int,
    max_tokens: int,
    timeout: int,
    max_workers: int,
) -> dict:
    gen = EVAL_GENERATORS[task]
    skin = gen.supported_skins[0]
    jobs = []
    for lvl in levels:
        for idx in range(samples_per_level):
            seed = 1000 + lvl * 100 + idx
            jobs.append((lvl, seed, gen.generate(DifficultyConfig(level=lvl, seed=seed, skin=skin))))

    def _one(job):
        lvl, seed, prob = job
        resp = call_openai_compatible(
            base_url=base_url,
            api_key=api_key,
            model=model,
            user_prompt=prob.prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            max_retries=0,
        )
        pred = extract_final_answer(resp["content"]) if resp["error"] is None else ""
        ok = (resp["error"] is None) and prob.check_answer(pred)
        return {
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

    records = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_one, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done += 1
            tag = "OK" if rec["correct"] else ("ERR" if rec["error"] else "WRONG")
            print(
                f"  [{done:2d}/{len(jobs)}] L{rec['level']:2d} {tag:5s} "
                f"{rec['elapsed_sec']:5.1f}s tok={rec['completion_tokens']:4d} "
                f"pred={rec['predicted'][:18]} gt={rec['ground_truth'][:18]}",
                flush=True,
            )

    records.sort(key=lambda r: (r["level"], r["seed"]))
    os.makedirs("eval_results", exist_ok=True)
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.abspath(os.path.join("eval_results", f"{ts}_{safe}_{task}.jsonl"))
    with open(log_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    level_summaries = []
    for lvl in levels:
        recs = [r for r in records if r["level"] == lvl]
        n = max(1, len(recs))
        correct = sum(1 for r in recs if r["correct"])
        errors = sum(1 for r in recs if r["error"] is not None)
        level_summaries.append(
            {
                "level": lvl,
                "samples": len(recs),
                "correct": correct,
                "accuracy": round(correct / n * 100.0, 1),
                "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in recs) / n, 2),
                "avg_completion_tokens": round(sum(r["completion_tokens"] for r in recs) / n, 1),
                "errors": errors,
            }
        )
    return {"model": model, "task": task, "levels": level_summaries, "log_path": log_path}


def main() -> None:
    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")

    task = "taylor_limit"
    # Fast 2026 models first + dense small models
    plan = [
        ("deepseek-ai/DeepSeek-V4.1-Flash", [1, 5, 10, 15, 25, 40], 2048, 60, 6),
        ("zai-org/GLM-5.3-Flash", [1, 5, 10, 15, 25, 40], 2048, 60, 6),
        ("Qwen/Qwen3.8-27B", [1, 5, 10, 15, 25, 40], 2048, 60, 6),
        ("Qwen/Qwen3.5-9B", [1, 2, 3, 4, 5, 8], 1536, 65, 4),
        ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", [1, 2, 3, 4, 5, 8], 1536, 65, 4),
    ]

    all_results = []
    for model, levels, max_tok, timeout, workers in plan:
        print(f"\n>>> Running {model} | levels={levels} | max_tokens={max_tok}", flush=True)
        res = run_model_fast(
            base_url=base_url,
            api_key=api_key,
            model=model,
            task=task,
            levels=levels,
            samples_per_level=2,
            max_tokens=max_tok,
            timeout=timeout,
            max_workers=workers,
        )
        all_results.append(res)
        summary_str = " | ".join(
            f"L{d['level']}:{d['accuracy']:.0f}%({d['avg_elapsed_sec']}s,err={d['errors']})"
            for d in res["levels"]
        )
        print(f"=== Summary {model}: {summary_str}", flush=True)

    svg = render_multi_model_svg(all_results, task=task)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    svg_path = os.path.abspath(os.path.join("eval_results", f"{ts}_2026_cn_sweep_{task}.svg"))
    json_path = os.path.abspath(os.path.join("eval_results", f"{ts}_2026_cn_sweep_{task}_summary.json"))
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n=== SWEEP COMPLETE ===", flush=True)
    print(f"SVG_PATH: {svg_path}", flush=True)
    print(f"JSON_PATH: {json_path}", flush=True)


if __name__ == "__main__":
    main()
