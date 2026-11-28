"""Plan A: 4-Tier Vanguard Adaptive Fibonacci Probing across 2 Calculus tasks."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import run_adaptive_probe
from mathstress.evaluator import load_dotenv, render_multi_model_svg


def main() -> None:
    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")

    # 1 representative per parameter tier:
    #   <=10B     : THUDM/GLM-4-9B-0414
    #   10B-100B  : MiniMaxAI/MiniMax-H3
    #   100B-1T   : deepseek-ai/DeepSeek-V4.1-Flash
    #   1T+       : meituan-longcat/LongCat-2.0
    vanguard_models = [
        ("THUDM/GLM-4-9B-0414", 2048),
        ("MiniMaxAI/MiniMax-H3", 3072),
        ("deepseek-ai/DeepSeek-V4.1-Flash", 4096),
        ("meituan-longcat/LongCat-2.0", 4096),
    ]

    tasks = ["taylor_limit", "piecewise_smooth"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("eval_results", exist_ok=True)

    full_report = {}
    for task in tasks:
        print(f"\n====================================================", flush=True)
        print(f"  TASK: {task} (Adaptive Fibonacci, 5 samples/level)", flush=True)
        print(f"====================================================", flush=True)
        cache_path = os.path.join("eval_results", f"adaptive_cache_{task}.jsonl")
        task_results = []
        for model, max_tok in vanguard_models:
            res = run_adaptive_probe(
                model=model,
                task=task,
                base_url=base_url,
                api_key=api_key,
                samples_per_level=5,
                base_seed=2000,
                max_tokens=max_tok,
                timeout=150,
                max_workers=3,
                cache_path=cache_path,
                verbose=True,
            )
            task_results.append(res)

        svg = render_multi_model_svg(task_results, task=task)
        svg_path = os.path.abspath(os.path.join("eval_results", f"{ts}_vanguard_{task}.svg"))
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg)
        full_report[task] = {"svg_path": svg_path, "results": task_results}
        print(f"\nSaved SVG for {task}: {svg_path}", flush=True)

    report_path = os.path.abspath(os.path.join("eval_results", f"{ts}_vanguard_summary.json"))
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)
    print(f"\n=== PLAN A VANGUARD COMPLETE ===", flush=True)
    print(f"REPORT_JSON: {report_path}", flush=True)


if __name__ == "__main__":
    main()
