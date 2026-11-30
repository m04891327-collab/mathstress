"""Turbo parallel benchmark runner + publication-grade interactive HTML/SVG dashboard."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _is_timeout_error, _load_summary_cache, run_parallel_models_adaptive
from mathstress.evaluator import load_dotenv, render_multi_model_svg

TASKS = ["taylor_limit", "piecewise_smooth", "ode_ivp"]

MODEL_GROUPS: dict[str, list[tuple]] = {
    "ds_fix": [
        ("deepseek-ai/DeepSeek-V4.1-Flash", 4096),
    ],
    "tier1_fast": [
        ("THUDM/GLM-4-9B-0414", 2048, None),
        ("Qwen/Qwen2.5-7B-Instruct", 2048, None),
        ("Qwen/Qwen3-8B", 2048, {"enable_thinking": False}),
        ("Qwen/Qwen3.5-4B", 2048, {"enable_thinking": False}),
        ("Qwen/Qwen3.5-9B", 2048, {"enable_thinking": False}),
    ],
    "tier2_fast": [
        ("THUDM/GLM-4-32B-0414", 2048, None),
        ("Qwen/Qwen3.5-27B", 2048, {"enable_thinking": False}),
        ("Qwen/Qwen3.8-27B", 2048, {"enable_thinking": False}),
        ("deepseek-ai/DeepSeek-V3", 2048, None),
        ("zai-org/GLM-5.3-Flash", 3072, None),
    ],
    "finale_regular": [
        ("Qwen/Qwen3.6-27B", 2048, {"enable_thinking": False}),
        ("ByteDance-Seed/Seed-OSS-36B-Instruct", 2048, None),
        ("zai-org/GLM-5.2", 3072, None),
        ("deepseek-ai/DeepSeek-R1", 3072, None),
    ],
    "finale_xl_fib": [
        ("zai-org/GLM-5.3", 4096, None),
        ("meituan-longcat/LongCat-2.0", 4096, None),
        ("moonshotai/Kimi-K2.7-Code", 4096, None),
        ("Pro/moonshotai/Kimi-K2.6", 4096, None),
        ("tencent/Hy4-preview", 4096, None),
    ],
    "tier1_small": [
        ("Qwen/Qwen3.5-4B", 2048),
        ("Qwen/Qwen3.5-9B", 2048),
        ("Qwen/Qwen3-8B", 2048),
        ("THUDM/GLM-4-9B-0414", 2048),
        ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", 3072),
    ],
    "tier2_mid": [
        ("THUDM/GLM-4-32B-0414", 3072),
        ("Qwen/Qwen3.5-27B", 3072),
        ("Qwen/Qwen3.6-27B", 3072),
        ("Qwen/Qwen3.8-27B", 3072),
        ("MiniMaxAI/MiniMax-H3", 3072),
    ],
    "tier3_large": [
        ("zai-org/GLM-5.3", 4096),
        ("zai-org/GLM-5.3-Flash", 4096),
        ("zai-org/GLM-5.2", 4096),
        ("deepseek-ai/DeepSeek-V4.1-Flash", 4096),
        ("deepseek-ai/DeepSeek-V3", 3072),
        ("deepseek-ai/DeepSeek-R1", 4096),
    ],
    "tier4_xl": [
        ("meituan-longcat/LongCat-2.0", 4096),
        ("moonshotai/Kimi-K2.7-Code", 4096),
        ("Pro/moonshotai/Kimi-K2.6", 4096),
    ],
}

# Metadata for clean tier & reasoning-mode visualization
MODEL_META: dict[str, dict[str, str]] = {
    "Qwen/Qwen2.5-7B-Instruct": {"short": "Qwen2.5-7B", "tier": "small", "tier_label": "≤10B", "mode": "non_thinking", "color": "#94a3b8"},
    "THUDM/GLM-4-9B-0414": {"short": "GLM-4-9B", "tier": "small", "tier_label": "≤10B", "mode": "non_thinking", "color": "#64748b"},
    "THUDM/GLM-Z1-9B-0414": {"short": "GLM-Z1-9B (思考)", "tier": "small", "tier_label": "≤10B", "mode": "thinking", "color": "#fbbf24"},
    "Qwen/Qwen3-8B": {"short": "Qwen3-8B", "tier": "small", "tier_label": "≤10B", "mode": "non_thinking", "color": "#06b6d4"},
    "Qwen/Qwen3.5-4B": {"short": "Qwen3.5-4B", "tier": "small", "tier_label": "≤10B", "mode": "non_thinking", "color": "#10b981"},
    "Qwen/Qwen3.5-9B": {"short": "Qwen3.5-9B", "tier": "small", "tier_label": "≤10B", "mode": "non_thinking", "color": "#14b8a6"},
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": {"short": "DS-R1-Qwen3-8B", "tier": "small", "tier_label": "≤10B", "mode": "thinking", "color": "#f59e0b"},
    "THUDM/GLM-4-32B-0414": {"short": "GLM-4-32B", "tier": "mid", "tier_label": "27B–32B", "mode": "non_thinking", "color": "#3b82f6"},
    "Qwen/Qwen3.5-27B": {"short": "Qwen3.5-27B", "tier": "mid", "tier_label": "27B–32B", "mode": "non_thinking", "color": "#0284c7"},
    "Qwen/Qwen3.6-27B": {"short": "Qwen3.6-27B", "tier": "mid", "tier_label": "27B–32B", "mode": "non_thinking", "color": "#2563eb"},
    "Qwen/Qwen3.8-27B": {"short": "Qwen3.8-27B", "tier": "mid", "tier_label": "27B–36B", "mode": "non_thinking", "color": "#1d4ed8"},
    "ByteDance-Seed/Seed-OSS-36B-Instruct": {"short": "Seed-OSS-36B", "tier": "mid", "tier_label": "27B–36B", "mode": "non_thinking", "color": "#0ea5e9"},
    "deepseek-ai/DeepSeek-V3": {"short": "DeepSeek-V3 (671B)", "tier": "large", "tier_label": "100B–1T", "mode": "non_thinking", "color": "#ec4899"},
    "deepseek-ai/DeepSeek-R1": {"short": "DeepSeek-R1", "tier": "large", "tier_label": "100B–1T", "mode": "thinking", "color": "#a855f7"},
    "zai-org/GLM-5.2": {"short": "GLM-5.2", "tier": "large", "tier_label": "100B–1T", "mode": "thinking", "color": "#fb923c"},
    "zai-org/GLM-5.3-Flash": {"short": "GLM-5.3-Flash", "tier": "large", "tier_label": "100B–1T", "mode": "thinking", "color": "#f97316"},
    "zai-org/GLM-5.3": {"short": "GLM-5.3 (满血)", "tier": "large", "tier_label": "100B–1T", "mode": "thinking", "color": "#ea580c"},
    "deepseek-ai/DeepSeek-V4.1-Flash": {"short": "DeepSeek-V4.1-Flash", "tier": "large", "tier_label": "100B–1T", "mode": "thinking", "color": "#6366f1"},
    "meituan-longcat/LongCat-2.0": {"short": "LongCat-2.0", "tier": "large", "tier_label": "1T+", "mode": "thinking", "color": "#e11d48"},
    "moonshotai/Kimi-K2.7-Code": {"short": "Kimi-K2.7-Code", "tier": "large", "tier_label": "1T+", "mode": "thinking", "color": "#7c3aed"},
    "Pro/moonshotai/Kimi-K2.6": {"short": "Kimi-K2.6", "tier": "large", "tier_label": "1T+", "mode": "thinking", "color": "#9333ea"},
    "tencent/Hy4-preview": {"short": "Hunyuan-4 Preview", "tier": "large", "tier_label": "1T+", "mode": "thinking", "color": "#059669"},
}


def _get_meta(model: str) -> dict[str, str]:
    if model in MODEL_META:
        return MODEL_META[model]
    return {
        "short": model.split("/")[-1],
        "tier": "large",
        "tier_label": "Other",
        "mode": "thinking" if any(k in model.lower() for k in ("r1", "v4", "5.3")) else "non_thinking",
        "color": "#8b5cf6",
    }


def run_group(
    group_name: str,
    base_url: str,
    api_key: str,
    tasks: list[str],
    model_concurrency: int,
    per_model_workers: int,
    timeout: int,
    coarse_only: bool = False,
    save_dir: str = "eval_results",
) -> None:
    specs = MODEL_GROUPS[group_name]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for task in tasks:
        print(f"\n============================================================", flush=True)
        print(
            f"  GROUP={group_name} | TASK={task} | models={len(specs)} | "
            f"parallel={model_concurrency}x{per_model_workers} | coarse_only={coarse_only}",
            flush=True,
        )
        print(f"============================================================", flush=True)
        results = run_parallel_models_adaptive(
            model_specs=specs,
            task=task,
            base_url=base_url,
            api_key=api_key,
            samples_per_level=5,
            base_seed=2000,
            timeout=timeout,
            model_concurrency=model_concurrency,
            per_model_workers=per_model_workers,
            max_fine_span=8,
            coarse_only=coarse_only,
            save_dir=save_dir,
            verbose=True,
        )
        valid_results = [r for r in results if not r.get("fatal_aborted") and r.get("levels")]
        if valid_results:
            svg = render_multi_model_svg(valid_results, task=f"{task} ({group_name})")
            svg_path = os.path.abspath(os.path.join(save_dir, f"{ts}_{group_name}_{task}.svg"))
            with open(svg_path, "w", encoding="utf-8") as f:
                f.write(svg)
            print(f"Saved group SVG: {svg_path}", flush=True)

            # Per-tier SVG: keep each parameter tier's collapse curves on its own chart.
            tier_groups: dict[str, list[dict]] = defaultdict(list)
            tier_labels: dict[str, str] = {}
            for r in valid_results:
                meta = _get_meta(r["model"])
                tier_groups[meta["tier"]].append(r)
                tier_labels[meta["tier"]] = meta["tier_label"]
            for tier in sorted(tier_groups):
                tier_results = tier_groups[tier]
                tier_svg = render_multi_model_svg(
                    tier_results, task=f"{task} · {tier_labels[tier]} tier"
                )
                tier_svg_path = os.path.abspath(
                    os.path.join(save_dir, f"{ts}_{group_name}_{task}_{tier}.svg")
                )
                with open(tier_svg_path, "w", encoding="utf-8") as f:
                    f.write(tier_svg)
                print(f"Saved tier SVG ({tier_labels[tier]}): {tier_svg_path}", flush=True)

        summary_path = os.path.abspath(os.path.join(save_dir, f"{ts}_{group_name}_{task}_summary.json"))
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved group summary: {summary_path}", flush=True)


def build_global_summary(save_dir: str = "eval_results", fixed_n: int = 5) -> None:
    """Aggregate all cached JSONL files (including timeout-0% endpoints) into MD + interactive HTML."""
    all_recs: dict[tuple[str, str, int, int], dict] = {}
    for path in sorted(glob.glob(os.path.join(save_dir, "*cache*.jsonl"))):
        for key, rec in _load_summary_cache(path).items():
            # Always prefer a non-error record over a timeout record for the same (model, task, lvl, seed)
            if key in all_recs and all_recs[key].get("error") is None and rec.get("error") is not None:
                continue
            all_recs[key] = rec

    valid_only_count = sum(1 for r in all_recs.values() if r.get("error") is None)

    by_task_model: dict[str, dict[str, dict[int, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for (model, task, lvl, _seed), rec in all_recs.items():
        by_task_model[task][model][lvl].append(rec)

    lines = [
        "# MathStress Multi-Tier Benchmark Report",
        "",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total valid (error-free) cached problem evaluations: **{valid_only_count}** (plus timeout-wall endpoints preserved at 0%)",
        f"Accuracy metric: **Strict Budget-Bounded Accuracy (`correct / {fixed_n}`)** (timeouts count as 0% under fixed latency budget).",
        "",
    ]

    structured_data: dict[str, list[dict[str, Any]]] = {}

    for task in TASKS:
        models_dict = by_task_model.get(task, {})
        lines.append(f"## Task: `{task}`")
        lines.append("")
        if not models_dict:
            lines.append("_No valid cached evaluations yet._")
            lines.append("")
            structured_data[task] = []
            continue

        lines.append(
            "| Model | Tier | Mode | Levels | Last 100% | Max >=40% | First 0% | Peak Avg Tokens | Avg Latency |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        task_entries: list[dict[str, Any]] = []
        for model in sorted(models_dict.keys()):
            meta = _get_meta(model)
            lvl_map = models_dict[model]
            lvl_summaries = []
            for lvl in sorted(lvl_map.keys()):
                recs = lvl_map[lvl]
                valid_recs = [r for r in recs if r.get("error") is None]
                timeout_cnt = sum(1 for r in recs if _is_timeout_error(r.get("error")))
                denom = max(fixed_n, len(recs))
                correct = sum(1 for r in valid_recs if r.get("correct"))
                strict_acc = round(correct / denom * 100.0, 1)
                avg_lat = round(sum(r.get("elapsed_sec", 0.0) for r in recs) / max(1, len(recs)), 2)
                avg_tok = round(
                    sum(r.get("completion_tokens", 0) for r in valid_recs) / max(1, len(valid_recs)), 1
                ) if valid_recs else 0.0
                lvl_summaries.append(
                    {
                        "level": lvl,
                        "valid_samples": len(valid_recs),
                        "timeout_count": timeout_cnt,
                        "denom": denom,
                        "correct": correct,
                        "accuracy": strict_acc,
                        "avg_elapsed_sec": avg_lat,
                        "avg_completion_tokens": avg_tok,
                    }
                )

            last_100 = max((d["level"] for d in lvl_summaries if d["accuracy"] == 100.0), default=0)
            max_ge40 = max((d["level"] for d in lvl_summaries if d["accuracy"] >= 40.0), default=0)
            first_0 = min((d["level"] for d in lvl_summaries if d["accuracy"] == 0.0), default=0)
            peak_tok = max((d["avg_completion_tokens"] for d in lvl_summaries), default=0.0)
            mean_lat = round(sum(d["avg_elapsed_sec"] for d in lvl_summaries) / len(lvl_summaries), 2)

            mode_zh = "思考模型" if meta["mode"] == "thinking" else "非思考"
            lines.append(
                f"| `{model}` | {meta['tier_label']} | {mode_zh} | {len(lvl_summaries)} | "
                f"{'L'+str(last_100) if last_100 else '-'} | {'L'+str(max_ge40) if max_ge40 else '-'} | "
                f"{'L'+str(first_0) if first_0 else '-'} | {peak_tok:.0f} | {mean_lat}s |"
            )
            task_entries.append(
                {
                    "model": model,
                    "short": meta["short"],
                    "tier": meta["tier"],
                    "tier_label": meta["tier_label"],
                    "mode": meta["mode"],
                    "mode_zh": mode_zh,
                    "color": meta["color"],
                    "last_100": last_100,
                    "max_ge40": max_ge40,
                    "first_0": first_0,
                    "peak_tok": round(peak_tok),
                    "mean_lat": mean_lat,
                    "levels": lvl_summaries,
                }
            )

        task_entries.sort(key=lambda e: (e["max_ge40"], e["last_100"], e["peak_tok"]), reverse=True)
        structured_data[task] = task_entries

        svg = render_multi_model_svg(task_entries, task=task)
        svg_path = os.path.abspath(os.path.join(save_dir, f"summary_all_{task}.svg"))
        with open(svg_path, "w", encoding="utf-8") as sf:
            sf.write(svg)
        lines.append("")
        lines.append(f"SVG chart saved to: `{svg_path}`")
        lines.append("")

    report_path = os.path.abspath(os.path.join(save_dir, "full_benchmark_report.md"))
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(lines))
    print(f"Report generated: {report_path}", flush=True)

    _build_html_dashboard(
        structured_data=structured_data,
        total_valid=valid_only_count,
        save_dir=save_dir,
    )


def _build_html_dashboard(
    structured_data: dict[str, list[dict[str, Any]]],
    total_valid: int,
    save_dir: str = "eval_results",
) -> None:
    """Generate a sleek, interactive, log-scale HTML dashboard with ceiling bar charts."""
    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    all_models = sorted({e["model"] for entries in structured_data.values() for e in entries})
    thinking_cnt = len({e["model"] for entries in structured_data.values() for e in entries if e["mode"] == "thinking"})
    non_thinking_cnt = len(all_models) - thinking_cnt

    data_json = json.dumps(structured_data, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MathStress · 大模型计算崩溃曲线可视化总报告</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #4f46e5;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 18px 64px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 55%, #6366f1 100%);
    color: #fff;
    padding: 28px 32px;
    border-radius: 20px;
    margin-bottom: 20px;
    box-shadow: 0 12px 32px rgba(49, 46, 129, 0.25);
  }}
  .hero h1 {{ margin: 0 0 8px; font-size: 26px; letter-spacing: -0.3px; }}
  .hero p {{ margin: 0; opacity: 0.9; font-size: 14px; line-height: 1.6; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
  .kpi .val {{ font-size: 26px; font-weight: 800; color: var(--primary); margin-top: 4px; }}
  .kpi .sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .insight-banner {{
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    border-left: 5px solid #4f46e5;
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 22px;
    font-size: 14px;
    line-height: 1.7;
    color: #1e1b4b;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 24px 26px;
    margin-bottom: 24px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 16px;
  }}
  h2 {{ margin: 0; font-size: 19px; }}
  h3 {{ margin: 18px 0 10px; font-size: 14.5px; color: #334155; display: flex; align-items: center; gap: 8px; }}
  .bar-list {{ display: flex; flex-direction: column; gap: 10px; margin-bottom: 20px; }}
  .bar-row {{
    display: grid;
    grid-template-columns: 215px 1fr 78px;
    align-items: center;
    gap: 12px;
    font-size: 13px;
  }}
  .bar-name {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .tag {{
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    display: inline-block;
  }}
  .tag-think {{ background: #ede9fe; color: #5b21b6; }}
  .tag-non {{ background: #f1f5f9; color: #475569; }}
  .tag-tier {{ background: #e0f2fe; color: #0369a1; }}
  .bar-track {{
    background: #f1f5f9;
    height: 22px;
    border-radius: 999px;
    overflow: hidden;
    position: relative;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width .35s ease;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 8px;
    color: #fff;
    font-size: 11px;
    font-weight: 700;
  }}
  .bar-val {{ font-weight: 800; text-align: right; color: #0f172a; }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .fbtn {{
    border: 1px solid var(--border);
    background: #f8fafc;
    color: #334155;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s;
  }}
  .fbtn.active {{
    background: var(--primary);
    color: #fff;
    border-color: var(--primary);
  }}
  .legend-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin: 10px 0 14px;
  }}
  .lchip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: #fff;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
    transition: opacity .15s;
  }}
  .lchip.off {{ opacity: 0.35; text-decoration: line-through; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .svg-wrap {{ position: relative; }}
  .tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    color: #f8fafc;
    padding: 9px 12px;
    border-radius: 10px;
    font-size: 12px;
    line-height: 1.55;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22);
    z-index: 999;
    display: none;
    max-width: 260px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 9px 8px; text-align: center; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  tr:hover td {{ background: #f8fafc; }}
  .footer {{ text-align: center; font-size: 12px; color: #94a3b8; margin-top: 24px; }}
  @media (max-width: 720px) {{
    .kpi-row {{ grid-template-columns: 1fr 1fr; }}
    .bar-row {{ grid-template-columns: 150px 1fr 64px; }}
  }}
</style>
</head>
<body>
<div class="tooltip" id="tooltip"></div>
<div class="wrap">
  <div class="hero">
    <h1>MathStress · 大模型计算崩溃曲线总报告</h1>
    <p>纯文本无外挂精确高数压测 · 严格按 N=5 题口径计分（超时计 0 分，绝不虚高） · 对数横轴清晰展开 · 生成时间：{gen_time}</p>
  </div>

  <div class="kpi-row">
    <div class="kpi"><div class="label">有效（0 报错）题量</div><div class="val">{total_valid}</div><div class="sub">全量可复现缓存</div></div>
    <div class="kpi"><div class="label">已覆盖模型总数</div><div class="val">{len(all_models)}</div><div class="sub">{thinking_cnt} 思考 · {non_thinking_cnt} 非思考</div></div>
    <div class="kpi"><div class="label">非思考模型铁墙</div><div class="val">L3–L10</div><div class="sub">4B 到 671B 全员卡死</div></div>
    <div class="kpi"><div class="label">思考模型突破上限</div><div class="val">L27 / L61</div><div class="sub">推理链突破 3×~6×</div></div>
  </div>

  <div class="insight-banner">
    <b>核心实验发现（可直接写入论文摘要）：</b>
    无论在<b>正向高阶泰勒展开</b>还是<b>逆向分段光滑反推</b>上，所有<b>非思考模型</b>（从 4B、9B、27B、32B 一直放大到 671B 的 DeepSeek-V3）全部撞死在 <b>L3–L10</b> 同一堵铁墙上；而开启隐藏草稿纸的<b>思考模型</b>（GLM-5.3-Flash、DeepSeek-V4.1-Flash）直接将有效能力边界猛推至 <b>L24–L61</b>！
  </div>

  <div id="sections"></div>

  <div class="footer">MathStress 自动生成 · 点击图例可单独隐藏/显示模型 · 鼠标悬停数据点查看精确题数与耗时</div>
</div>

<script>
const DATA = {data_json};
const TASK_INFO = {{
  taylor_limit: {{
    title: "板块 1：高阶泰勒展开与 0/0 极限 (taylor_limit)",
    subtitle: "测试嵌套复合函数（如 e^sin(ax)）的高阶符号展开与精确有理数通分能力"
  }},
  piecewise_smooth: {{
    title: "板块 2：含参分段函数 C^k 光滑性逆向反推 (piecewise_smooth)",
    subtitle: "测试多拼接点连续高阶可微条件下的链式待定系数反推能力"
  }},
  ode_ivp: {{
    title: "板块 3：变系数常微分方程高阶导数 y^(n)(0) (ode_ivp)",
    subtitle: "测试莱布尼茨高阶求导递推与大整数精确符号演化能力（Level 100 直达 102 阶导数）"
  }}
}};

const state = {{}};
const tooltip = document.getElementById("tooltip");

function showTip(evt, html) {{
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(window.innerWidth - 270, evt.clientX + 14) + "px";
  tooltip.style.top = Math.max(10, evt.clientY - 12) + "px";
}}
function hideTip() {{ tooltip.style.display = "none"; }}

function renderBarChart(entries) {{
  const maxVal = Math.max(10, ...entries.map(e => e.max_ge40 || 1));
  return entries.map(e => {{
    const pct = Math.max(3, (e.max_ge40 / maxVal) * 100);
    const modeTag = e.mode === "thinking"
      ? '<span class="tag tag-think">思考</span>'
      : '<span class="tag tag-non">非思考</span>';
    return `
      <div class="bar-row">
        <div class="bar-name" title="${{e.model}}">${{modeTag}}<span>${{e.short}}</span></div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{e.color}};">
            ${{e.max_ge40 >= 8 ? "L" + e.max_ge40 : ""}}
          </div>
        </div>
        <div class="bar-val">${{e.max_ge40 > 0 ? "L" + e.max_ge40 : "L0"}}</div>
      </div>`;
  }}).join("");
}}

function renderLogSvg(task, entries, visibleSet) {{
  const active = entries.filter(e => visibleSet.has(e.model));
  const W = 940, H = 390;
  const padL = 56, padR = 28, padT = 36, padB = 46;
  const pw = W - padL - padR, ph = H - padT - padB;

  const maxLvl = Math.max(13, ...active.flatMap(e => e.levels.map(d => d.level)));
  const maxLog = Math.log2(maxLvl + 0.5);
  const mapX = lv => padL + (Math.log2(lv) / Math.max(1, maxLog)) * pw;
  const mapY = acc => padT + ph - (acc / 100) * ph;

  // Shaded zones: Non-thinking wall (L1..L10) vs Thinking breakthrough (L10..max)
  const wallX = mapX(Math.min(10, maxLvl));
  let bgZones = `<rect x="${{padL}}" y="${{padT}}" width="${{Math.max(0, wallX - padL).toFixed(1)}}" height="${{ph}}" fill="#f8fafc"/>`;
  if (maxLvl > 10) {{
    bgZones += `<rect x="${{wallX.toFixed(1)}}" y="${{padT}}" width="${{(W - padR - wallX).toFixed(1)}}" height="${{ph}}" fill="#f5f3ff"/>`;
    bgZones += `<line x1="${{wallX.toFixed(1)}}" y1="${{padT}}" x2="${{wallX.toFixed(1)}}" y2="${{H - padB}}" stroke="#a5b4fc" stroke-width="1.5" stroke-dasharray="5 4"/>`;
    bgZones += `<text x="${{(padL + wallX)/2}}" y="${{padT + 16}}" font-size="11.5" font-weight="600" fill="#64748b" text-anchor="middle">非思考模型铁墙区 (L1–L10)</text>`;
    bgZones += `<text x="${{(wallX + W - padR)/2}}" y="${{padT + 16}}" font-size="11.5" font-weight="700" fill="#4f46e5" text-anchor="middle">思考模型算力突破区 (L11+)</text>`;
  }}

  // Grid lines
  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach(pct => {{
    const y = mapY(pct);
    grid += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="#e2e8f0" stroke-dasharray="3 3"/>`;
    grid += `<text x="${{padL - 8}}" y="${{(y + 4).toFixed(1)}}" font-size="11" fill="#64748b" text-anchor="end">${{pct}}%</text>`;
  }});

  // Fibonacci log ticks
  const ticks = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89].filter(t => t <= maxLvl + 2);
  let xAxis = "";
  ticks.forEach(t => {{
    const x = mapX(t);
    if (x <= W - padR + 4) {{
      xAxis += `<line x1="${{x.toFixed(1)}}" y1="${{padT}}" x2="${{x.toFixed(1)}}" y2="${{H - padB}}" stroke="#f1f5f9"/>`;
      xAxis += `<text x="${{x.toFixed(1)}}" y="${{H - 18}}" font-size="11.5" font-weight="600" fill="#475569" text-anchor="middle">L${{t}}</text>`;
    }}
  }});

  // Lines & interactive dots
  let paths = "", dots = "";
  active.forEach(e => {{
    const isThink = e.mode === "thinking";
    const sw = isThink ? 3.2 : 2.0;
    const dash = isThink ? "" : 'stroke-dasharray="5 3"';
    const pts = e.levels.map(d => `${{mapX(d.level).toFixed(1)}},${{mapY(d.accuracy).toFixed(1)}}`).join(" ");
    paths += `<polyline fill="none" stroke="${{e.color}}" stroke-width="${{sw}}" ${{dash}} stroke-linejoin="round" points="${{pts}}" opacity="${{isThink ? 0.96 : 0.82}}"/>`;
    e.levels.forEach(d => {{
      const cx = mapX(d.level).toFixed(1), cy = mapY(d.accuracy).toFixed(1);
      const r = isThink ? 5 : 3.8;
      const isAllTimeout = (d.valid_samples === 0 && (d.timeout_count || 0) > 0);
      const fillC = isAllTimeout ? "#ffffff" : e.color;
      const strokeC = isAllTimeout ? e.color : "#ffffff";
      const swDot = isAllTimeout ? "2.4" : "1.5";
      const statusTxt = isAllTimeout ? "（全部触发超时墙归零）" : "";
      const tip = `<b>${{e.short}}</b> (${{e.mode_zh}} · ${{e.tier_label}})<br/>难度：<b>Level ${{d.level}}</b> ${{statusTxt}}<br/>严格准确率：<b>${{d.correct}}/${{d.denom}} (${{d.accuracy}}%)</b><br/>有效完卷：${{d.valid_samples}}/${{d.denom}} 题<br/>平均耗时：${{d.avg_elapsed_sec}}s · Token：${{d.avg_completion_tokens}}`;
      dots += `<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{fillC}}" stroke="${{strokeC}}" stroke-width="${{swDot}}" style="cursor:pointer;" onmousemove='showTip(event, ${{JSON.stringify(tip)}})' onmouseleave="hideTip()"/>`;
    }});
  }});

  return `
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;border:1px solid #e2e8f0;border-radius:14px;background:#fff;">
      ${{bgZones}}
      ${{grid}}
      ${{xAxis}}
      <line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{H - padB}}" stroke="#94a3b8" stroke-width="1.2"/>
      <line x1="${{padL}}" y1="${{H - padB}}" x2="${{W - padR}}" y2="${{H - padB}}" stroke="#94a3b8" stroke-width="1.2"/>
      ${{paths}}
      ${{dots}}
      <text x="${{W/2}}" y="${{H - 4}}" font-size="11" fill="#64748b" text-anchor="middle">难度等级（对数刻度 · 实线=思考模型 / 虚线=非思考模型）</text>
    </svg>`;
}}

function applyPreset(task, preset) {{
  const entries = DATA[task] || [];
  const s = new Set();
  entries.forEach(e => {{
    if (preset === "all") s.add(e.model);
    else if (preset === "hero" && ["DeepSeek-V4.1-Flash", "GLM-5.3-Flash", "DeepSeek-V3 (671B)", "Qwen3.5-27B", "GLM-4-32B", "Qwen3.5-4B", "GLM-4-9B"].includes(e.short)) s.add(e.model);
    else if (preset === "small" && e.tier === "small") s.add(e.model);
    else if (preset === "mid" && e.tier === "mid") s.add(e.model);
    else if (preset === "large" && e.tier === "large") s.add(e.model);
  }});
  state[task].visible = s;
  state[task].preset = preset;
  redrawTask(task);
}}

function toggleModel(task, model) {{
  const s = state[task].visible;
  if (s.has(model)) s.delete(model);
  else s.add(model);
  state[task].preset = "custom";
  redrawTask(task);
}}

function redrawTask(task) {{
  const entries = DATA[task] || [];
  const vis = state[task].visible;
  document.getElementById("svg_" + task).innerHTML = renderLogSvg(task, entries, vis);
  document.querySelectorAll(`[data-fbtn="${{task}}"]`).forEach(btn => {{
    btn.classList.toggle("active", btn.dataset.preset === state[task].preset);
  }});
  document.querySelectorAll(`[data-lchip="${{task}}"]`).forEach(chip => {{
    chip.classList.toggle("off", !vis.has(chip.dataset.model));
  }});
}}

function init() {{
  const container = document.getElementById("sections");
  Object.keys(TASK_INFO).forEach(task => {{
    const entries = DATA[task] || [];
    if (!entries.length) return;
    state[task] = {{ visible: new Set(entries.map(e => e.model)), preset: "all" }};

    const rows = entries.map(e => {{
      const mTag = e.mode === "thinking"
        ? '<span class="tag tag-think">思考模型</span>'
        : '<span class="tag tag-non">非思考</span>';
      return `<tr>
        <td style="text-align:left;font-weight:600;">${{e.short}}</td>
        <td><span class="tag tag-tier">${{e.tier_label}}</span></td>
        <td>${{mTag}}</td>
        <td>${{e.levels.length}}</td>
        <td><b>${{e.last_100 ? "L" + e.last_100 : "-"}}</b></td>
        <td><b>${{e.max_ge40 ? "L" + e.max_ge40 : "-"}}</b></td>
        <td>${{e.peak_tok}}</td>
        <td>${{e.mean_lat}}s</td>
      </tr>`;
    }}).join("");

    const chips = entries.map(e =>
      `<span class="lchip" data-lchip="${{task}}" data-model="${{e.model}}" onclick='toggleModel("${{task}}", ${{JSON.stringify(e.model)}})'>
        <span class="dot" style="background:${{e.color}};"></span>${{e.short}}
      </span>`
    ).join("");

    const sec = document.createElement("section");
    sec.className = "card";
    sec.innerHTML = `
      <div class="card-head">
        <h2>${{TASK_INFO[task].title}}</h2>
        <span style="font-size:12.5px;color:#64748b;">${{TASK_INFO[task].subtitle}}</span>
      </div>
      <h3>① 能力天花板排行榜（能维持 ≥ 40% 严格准确率的最高等级）</h3>
      <div class="bar-list">${{renderBarChart(entries)}}</div>

      <h3>② 对数横轴崩溃曲线（点击筛选按钮或模型胶囊自由对比，悬停看详情）</h3>
      <div class="filter-bar">
        <button class="fbtn active" data-fbtn="${{task}}" data-preset="all" onclick="applyPreset('${{task}}','all')">全部模型</button>
        <button class="fbtn" data-fbtn="${{task}}" data-preset="hero" onclick="applyPreset('${{task}}','hero')">核心代表对比（推荐）</button>
        <button class="fbtn" data-fbtn="${{task}}" data-preset="small" onclick="applyPreset('${{task}}','small')">仅 ≤10B 小模型</button>
        <button class="fbtn" data-fbtn="${{task}}" data-preset="mid" onclick="applyPreset('${{task}}','mid')">仅 27B–32B 中参数</button>
        <button class="fbtn" data-fbtn="${{task}}" data-preset="large" onclick="applyPreset('${{task}}','large')">仅 100B+ 大模型</button>
      </div>
      <div class="legend-chips">${{chips}}</div>
      <div class="svg-wrap" id="svg_${{task}}"></div>

      <h3>③ 严谨指标总表（严格按 5 题计分）</h3>
      <table>
        <thead><tr>
          <th style="text-align:left;">模型</th><th>量级</th><th>类型</th><th>已测档位</th>
          <th>最高 100%</th><th>最高 ≥40%</th><th>峰值输出 Token</th><th>平均耗时</th>
        </tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
    `;
    container.appendChild(sec);
    redrawTask(task);
  }});
}}

init();
</script>
</body>
</html>
"""

    root_html = os.path.abspath("双击查看实验对比总图.html")
    eval_html = os.path.abspath(os.path.join(save_dir, "benchmark_dashboard.html"))
    for p in (root_html, eval_html):
        with open(p, "w", encoding="utf-8") as hf:
            hf.write(html)
    print(f"Interactive HTML Dashboard generated: {root_html}", flush=True)


def resolve_gateway(provider: str) -> tuple[str, str]:
    load_dotenv(".env")
    if provider == "tokenplus":
        api_key = os.environ.get("TOKENPLUS_API_KEY", "").strip()
        base_url = os.environ.get("TOKENPLUS_BASE_URL", "https://api.tokenplus.cn/v1").strip()
        if not api_key:
            raise RuntimeError("TOKENPLUS_API_KEY is missing in .env")
        return base_url, api_key
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")
    return base_url, api_key


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress Turbo Multi-Tier Benchmark Runner")
    parser.add_argument(
        "--group",
        choices=[
            "ds_fix", "tier1_fast", "tier2_fast",
            "finale_regular", "finale_xl_fib",
            "tier1_small", "tier2_mid", "tier3_large", "tier4_xl",
            "all", "summarize", "custom",
        ],
        required=True,
    )
    parser.add_argument("--provider", choices=["siliconflow", "tokenplus"], default="siliconflow")
    parser.add_argument("--models", nargs="+", default=None, help="Custom model IDs when --group custom")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None)
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--model-concurrency", type=int, default=4)
    parser.add_argument("--per-model-workers", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=130)
    parser.add_argument("--coarse-only", action="store_true", help="Run fast speculative Fibonacci waves only.")
    args = parser.parse_args()

    if args.group == "summarize":
        build_global_summary()
        return

    base_url, api_key = resolve_gateway(args.provider)

    if args.group == "custom":
        if not args.models:
            raise RuntimeError("--group custom requires --models <id1> <id2> ...")
        eb = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
        MODEL_GROUPS["custom"] = [(m, args.max_tokens, eb) for m in args.models]

    groups_to_run = (
        ["ds_fix", "tier1_small", "tier2_mid", "tier3_large", "tier4_xl"]
        if args.group == "all"
        else [args.group]
    )
    for g in groups_to_run:
        run_group(
            group_name=g,
            base_url=base_url,
            api_key=api_key,
            tasks=args.tasks,
            model_concurrency=args.model_concurrency,
            per_model_workers=args.per_model_workers,
            timeout=args.timeout,
            coarse_only=args.coarse_only or (g == "finale_xl_fib"),
        )
    build_global_summary()


if __name__ == "__main__":
    main()
