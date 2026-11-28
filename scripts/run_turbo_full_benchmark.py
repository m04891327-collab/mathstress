"""Turbo parallel benchmark runner for MathStress (4 parameter tiers + DS binary-narrowing fix).

Usage:
  python scripts/run_turbo_full_benchmark.py --group ds_fix
  python scripts/run_turbo_full_benchmark.py --group tier1_small
  python scripts/run_turbo_full_benchmark.py --group tier2_mid
  python scripts/run_turbo_full_benchmark.py --group tier3_large
  python scripts/run_turbo_full_benchmark.py --group tier4_xl
  python scripts/run_turbo_full_benchmark.py --group all
  python scripts/run_turbo_full_benchmark.py --group summarize
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _load_valid_cache, run_parallel_models_adaptive
from mathstress.evaluator import load_dotenv, render_multi_model_svg

TASKS = ["taylor_limit", "piecewise_smooth"]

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


def run_group(
    group_name: str,
    base_url: str,
    api_key: str,
    tasks: list[str],
    model_concurrency: int,
    per_model_workers: int,
    timeout: int,
    save_dir: str = "eval_results",
) -> None:
    specs = MODEL_GROUPS[group_name]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for task in tasks:
        print(f"\n============================================================", flush=True)
        print(
            f"  GROUP={group_name} | TASK={task} | models={len(specs)} | "
            f"parallel={model_concurrency}x{per_model_workers}",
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

        summary_path = os.path.abspath(os.path.join(save_dir, f"{ts}_{group_name}_{task}_summary.json"))
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved group summary: {summary_path}", flush=True)


def build_global_summary(save_dir: str = "eval_results") -> None:
    """Aggregate all valid cached JSONL files into a clean Markdown report + per-task SVGs."""
    all_valid: dict[tuple[str, str, int, int], dict] = {}
    for path in sorted(glob.glob(os.path.join(save_dir, "*cache*.jsonl"))):
        all_valid.update(_load_valid_cache(path))

    by_task_model: dict[str, dict[str, dict[int, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for (model, task, lvl, _seed), rec in all_valid.items():
        by_task_model[task][model][lvl].append(rec)

    lines = [
        "# MathStress Multi-Tier Benchmark Report",
        "",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total valid (error-free) cached problem evaluations: **{len(all_valid)}**",
        "",
    ]

    for task in TASKS:
        models_dict = by_task_model.get(task, {})
        lines.append(f"## Task: `{task}`")
        lines.append("")
        if not models_dict:
            lines.append("_No valid cached evaluations yet._")
            lines.append("")
            continue

        lines.append("| Model | Levels Tested | Last 100% Level | First 0% Level | Peak Avg Tokens | Avg Latency (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

        task_results_for_svg = []
        for model in sorted(models_dict.keys()):
            lvl_map = models_dict[model]
            lvl_summaries = []
            for lvl in sorted(lvl_map.keys()):
                recs = lvl_map[lvl]
                n = len(recs)
                correct = sum(1 for r in recs if r.get("correct"))
                acc = round(correct / n * 100.0, 1)
                avg_lat = round(sum(r.get("elapsed_sec", 0.0) for r in recs) / n, 2)
                avg_tok = round(sum(r.get("completion_tokens", 0) for r in recs) / n, 1)
                lvl_summaries.append(
                    {
                        "level": lvl,
                        "samples": n,
                        "correct": correct,
                        "accuracy": acc,
                        "avg_elapsed_sec": avg_lat,
                        "avg_completion_tokens": avg_tok,
                    }
                )
            last_100 = max((d["level"] for d in lvl_summaries if d["accuracy"] == 100.0), default="-")
            first_0 = min((d["level"] for d in lvl_summaries if d["accuracy"] == 0.0), default="-")
            peak_tok = max((d["avg_completion_tokens"] for d in lvl_summaries), default=0.0)
            mean_lat = round(sum(d["avg_elapsed_sec"] for d in lvl_summaries) / len(lvl_summaries), 2)
            lines.append(
                f"| `{model}` | {len(lvl_summaries)} | L{last_100} | L{first_0} | {peak_tok:.0f} | {mean_lat}s |"
            )
            task_results_for_svg.append({"model": model, "task": task, "levels": lvl_summaries})

        svg = render_multi_model_svg(task_results_for_svg, task=task)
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

    # Also build a single self-contained double-clickable HTML dashboard with inlined SVGs
    _build_html_dashboard(
        by_task_model=by_task_model,
        total_valid=len(all_valid),
        save_dir=save_dir,
    )


def _build_html_dashboard(
    by_task_model: dict[str, dict[str, dict[int, list[dict]]]],
    total_valid: int,
    save_dir: str = "eval_results",
) -> None:
    """Generate a single self-contained HTML dashboard users can double-click directly."""
    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    all_models = sorted({m for t in by_task_model.values() for m in t.keys()})

    sections_html: list[str] = []
    task_titles = {
        "taylor_limit": "板块 1：高阶泰勒展开与 0/0 极限 (taylor_limit)",
        "piecewise_smooth": "板块 2：含参分段函数 C^k 光滑性逆向反推 (piecewise_smooth)",
    }

    for task in TASKS:
        models_dict = by_task_model.get(task, {})
        if not models_dict:
            continue

        all_res = []
        small_res = []
        table_rows = []
        for model in sorted(models_dict.keys()):
            lvl_map = models_dict[model]
            lvl_summaries = []
            for lvl in sorted(lvl_map.keys()):
                recs = lvl_map[lvl]
                n = len(recs)
                correct = sum(1 for r in recs if r.get("correct"))
                acc = round(correct / n * 100.0, 1)
                avg_lat = round(sum(r.get("elapsed_sec", 0.0) for r in recs) / n, 2)
                avg_tok = round(sum(r.get("completion_tokens", 0) for r in recs) / n, 1)
                lvl_summaries.append(
                    {
                        "level": lvl,
                        "samples": n,
                        "correct": correct,
                        "accuracy": acc,
                        "avg_elapsed_sec": avg_lat,
                        "avg_completion_tokens": avg_tok,
                    }
                )
            entry = {"model": model, "task": task, "levels": lvl_summaries}
            all_res.append(entry)
            max_lvl = max(d["level"] for d in lvl_summaries)
            if max_lvl <= 15:
                small_res.append(entry)

            last_100 = max((d["level"] for d in lvl_summaries if d["accuracy"] == 100.0), default="-")
            first_0 = min((d["level"] for d in lvl_summaries if d["accuracy"] == 0.0), default="-")
            peak_tok = max((d["avg_completion_tokens"] for d in lvl_summaries), default=0.0)
            mean_lat = round(sum(d["avg_elapsed_sec"] for d in lvl_summaries) / len(lvl_summaries), 2)
            table_rows.append(
                f"<tr><td style='text-align:left;font-family:Consolas,monospace;'>{model}</td>"
                f"<td>{len(lvl_summaries)}</td>"
                f"<td><b>L{last_100}</b></td>"
                f"<td><b>L{first_0}</b></td>"
                f"<td>{peak_tok:.0f}</td>"
                f"<td>{mean_lat}s</td></tr>"
            )

        svg_all = render_multi_model_svg(all_res, task=f"{task} · 全模型总对比")
        zoom_block = ""
        if small_res and len(small_res) < len(all_res):
            svg_small = render_multi_model_svg(small_res, task=f"{task} · <=10B 小模型局部放大 (L1~L13)")
            zoom_block = (
                "<div class='chart-block'>"
                "<h3>小模型局部放大图（避免被旗舰 L89 拉扁横轴）</h3>"
                f"{svg_small}"
                "</div>"
            )

        sections_html.append(
            f"<section class='card'>"
            f"<h2>{task_titles.get(task, task)}</h2>"
            f"{zoom_block}"
            f"<div class='chart-block'><h3>全模型跨量级总对比图</h3>{svg_all}</div>"
            f"<table><thead><tr><th style='text-align:left;'>模型名称</th><th>已测等级数</th>"
            f"<th>最高 100% 等级</th><th>首次 0% 等级</th><th>峰值平均输出 Token</th><th>平均耗时</th></tr></thead>"
            f"<tbody>{''.join(table_rows)}</tbody></table>"
            f"</section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MathStress 大模型计算崩溃曲线 · 实验对比总图</title>
<style>
  body {{
    margin: 0;
    padding: 28px 18px 56px;
    background: #f4f6fb;
    color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #4f46e5, #6366f1);
    color: #fff;
    padding: 24px 28px;
    border-radius: 18px;
    margin-bottom: 20px;
    box-shadow: 0 10px 26px rgba(79, 70, 229, 0.22);
  }}
  .hero h1 {{ margin: 0 0 8px; font-size: 24px; }}
  .hero p {{ margin: 0; opacity: 0.92; font-size: 14px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: #fff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
  }}
  .kpi .label {{ font-size: 12px; color: #64748b; font-weight: 600; }}
  .kpi .val {{ font-size: 26px; font-weight: 800; color: #4f46e5; margin-top: 4px; }}
  .card {{
    background: #fff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
  }}
  h2 {{ margin: 0 0 16px; font-size: 18px; color: #0f172a; }}
  h3 {{ margin: 0 0 10px; font-size: 14px; color: #475569; }}
  .chart-block {{ margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 10px 8px; text-align: center; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  tr:hover td {{ background: #f8fafc; }}
  .footer {{ text-align: center; font-size: 12px; color: #94a3b8; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>MathStress · 大模型计算崩溃曲线对比总图</h1>
    <p>纯文本无工具精确高数压测 · 自适应斐波那契 + 二分相变探测 · 生成时间：{gen_time}</p>
  </div>
  <div class="kpi-row">
    <div class="kpi"><div class="label">有效（0 报错）入库题量</div><div class="val">{total_valid} 题</div></div>
    <div class="kpi"><div class="label">已覆盖模型数量</div><div class="val">{len(all_models)} 个</div></div>
    <div class="kpi"><div class="label">已评测高数板块</div><div class="val">{len([t for t in TASKS if by_task_model.get(t)])} 个</div></div>
  </div>
  {''.join(sections_html)}
  <div class="footer">MathStress 自动生成 · 单文件离线可双击打开 · 每次运行 --group summarize 自动刷新</div>
</div>
</body>
</html>
"""

    root_html = os.path.abspath("双击查看实验对比总图.html")
    eval_html = os.path.abspath(os.path.join(save_dir, "benchmark_dashboard.html"))
    for p in (root_html, eval_html):
        with open(p, "w", encoding="utf-8") as hf:
            hf.write(html)
    print(f"HTML Dashboard generated: {root_html}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress Turbo Multi-Tier Benchmark Runner")
    parser.add_argument(
        "--group",
        choices=["ds_fix", "tier1_fast", "tier1_small", "tier2_mid", "tier3_large", "tier4_xl", "all", "summarize"],
        required=True,
    )
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--model-concurrency", type=int, default=4)
    parser.add_argument("--per-model-workers", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=160)
    args = parser.parse_args()

    if args.group == "summarize":
        build_global_summary()
        return

    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing in .env")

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
        )
    build_global_summary()


if __name__ == "__main__":
    main()
