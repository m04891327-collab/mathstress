"""Plan C Bonus Experiment: Isomorphic Skinning Robustness Study (math vs story/function).

Evaluates identical underlying problem instances (same seed, same ground truth) across
different surface representations to measure structural generalization vs. template overfitting.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _is_fatal_error
from mathstress.core import DifficultyConfig
from mathstress.evaluator import (
    EVAL_GENERATORS,
    call_openai_compatible,
    extract_final_answer,
    load_dotenv,
)

# Non-thinking Qwen3/3.5/3.6/3.8 models should disable default thinking to avoid token burn
NO_THINK_MODELS = {
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.8-27B",
}


def resolve_provider(provider: str) -> tuple[str, str]:
    load_dotenv(".env")
    if provider == "tokenplus":
        base = os.environ.get("TOKENPLUS_BASE_URL", "https://api.tokenplus.cn/v1").strip()
        key = os.environ.get("TOKENPLUS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing TOKENPLUS_API_KEY in .env")
        return base, key
    base = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")
    return base, key


def run_skin_study(
    models: list[str],
    task: str,
    levels: list[int],
    samples_per_level: int,
    base_url: str,
    api_key: str,
    max_tokens: int = 2048,
    timeout: int = 90,
    max_workers: int = 5,
    save_dir: str = "eval_results",
) -> dict:
    gen = EVAL_GENERATORS[task]
    skins = list(gen.supported_skins)
    if len(skins) < 2:
        raise ValueError(f"Task '{task}' only has 1 skin ({skins}); pick 'graph_walk' or 'sequence'.")

    os.makedirs(save_dir, exist_ok=True)
    report: dict = {"task": task, "skins": skins, "levels": levels, "models": []}

    for model in models:
        print(f"\n>>> [Isomorphic Skin Study] {model} on {task} ({skins})", flush=True)
        extra_body = {"enable_thinking": False} if model in NO_THINK_MODELS else None
        skin_scores: dict[str, dict[str, float]] = {}
        all_recs = []
        aborted = False

        for skin in skins:
            jobs = [
                (lvl, 5000 + lvl * 100 + i, gen.generate(DifficultyConfig(level=lvl, seed=5000 + lvl * 100 + i, skin=skin)))
                for lvl in levels
                for i in range(samples_per_level)
            ]

            def _one(job):
                lvl, seed, prob = job
                r = call_openai_compatible(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    user_prompt=prob.prompt,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    timeout=timeout,
                    max_retries=1,
                    extra_body=extra_body,
                )
                pred = extract_final_answer(r["content"]) if r["error"] is None else ""
                ok = (r["error"] is None) and prob.check_answer(pred)
                return {
                    "model": model,
                    "task": task,
                    "skin": skin,
                    "level": lvl,
                    "seed": seed,
                    "ground_truth": prob.answer,
                    "predicted": pred,
                    "correct": ok,
                    "elapsed_sec": r["elapsed_sec"],
                    "completion_tokens": r["completion_tokens"],
                    "error": r["error"],
                }

            recs = []
            with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
                for fut in as_completed([pool.submit(_one, j) for j in jobs]):
                    recs.append(fut.result())

            fatal_cnt = sum(1 for r in recs if _is_fatal_error(r.get("error")))
            if fatal_cnt == len(recs) and recs:
                print(f"  [ABORT] {model} hit fatal error ({recs[0].get('error')}); skipping.", flush=True)
                aborted = True
                break

            all_recs.extend(recs)
            acc = round(sum(1 for r in recs if r["correct"]) / max(1, len(recs)) * 100.0, 1)
            avg_lat = round(sum(r["elapsed_sec"] for r in recs) / max(1, len(recs)), 2)
            err_cnt = sum(1 for r in recs if r.get("error") is not None)
            skin_scores[skin] = {"accuracy": acc, "avg_elapsed_sec": avg_lat, "total": len(recs), "errors": err_cnt}
            print(f"  skin={skin:10s} -> acc={acc:5.1f}% | avg_lat={avg_lat:5.1f}s | err={err_cnt}", flush=True)

        if aborted or len(skin_scores) < len(skins):
            continue

        base_acc = skin_scores[skins[0]]["accuracy"]
        story_acc = skin_scores.get("story", skin_scores[skins[-1]])["accuracy"]
        drop = round(base_acc - story_acc, 1)
        print(f"  ==> Isomorphic Drop ({skins[0]} - story): {drop:+.1f}%", flush=True)

        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        out_jsonl = os.path.join(save_dir, f"skin_study_{task}_{safe}.jsonl")
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in all_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        report["models"].append({"model": model, "skins": skin_scores, "isomorphic_drop_pct": drop})

    # Rebuild consolidated markdown report across ALL saved skin_study_{task}_*.jsonl files
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = os.path.abspath(os.path.join(save_dir, f"skin_study_{task}_report.md"))
    merged_models: list[dict] = []
    for jp in sorted(glob.glob(os.path.join(save_dir, f"skin_study_{task}_*.jsonl"))):
        by_skin: dict[str, list[dict]] = defaultdict(list)
        m_name = ""
        with open(jp, "r", encoding="utf-8") as jf:
            for line in jf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                m_name = rec.get("model", m_name)
                by_skin[rec["skin"]].append(rec)
        if not m_name or not all(s in by_skin for s in skins):
            continue
        m_scores = {}
        for s in skins:
            rs = by_skin[s]
            acc = round(sum(1 for r in rs if r.get("correct")) / max(1, len(rs)) * 100.0, 1)
            m_scores[s] = {"accuracy": acc, "total": len(rs)}
        drop_val = round(m_scores[skins[0]]["accuracy"] - m_scores.get("story", m_scores[skins[-1]])["accuracy"], 1)
        merged_models.append({"model": m_name, "skins": m_scores, "isomorphic_drop_pct": drop_val})

    md_lines = [
        f"# MathStress Isomorphic Skinning Study (`{task}`)",
        "",
        f"Generated: {ts} | Levels: {levels} | Samples/level: {samples_per_level} | Total models: {len(merged_models)}",
        "",
        "| Model | " + " | ".join(f"`{s}` Acc" for s in skins) + " | Drop (`math - story`) |",
        "| :--- | " + " | ".join([":---:"] * len(skins)) + " | :---: |",
    ]
    for m in merged_models:
        vals = " | ".join(f"{m['skins'][s]['accuracy']}%" for s in skins)
        md_lines.append(f"| `{m['model']}` | {vals} | **{m['isomorphic_drop_pct']:+.1f}%** |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\nIsomorphic study report saved to: {md_path} ({len(merged_models)} models)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress Isomorphic Skinning Robustness Study")
    parser.add_argument("--provider", choices=["siliconflow", "tokenplus"], default="siliconflow")
    parser.add_argument("--task", choices=["graph_walk", "sequence"], default="graph_walk")
    parser.add_argument("--models", nargs="+", required=True, help="List of model IDs to test")
    parser.add_argument("--levels", nargs="+", type=int, default=[2, 5, 10, 15])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    base_url, api_key = resolve_provider(args.provider)
    run_skin_study(
        models=args.models,
        task=args.task,
        levels=args.levels,
        samples_per_level=args.samples,
        base_url=base_url,
        api_key=api_key,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
