"""Zero-dependency concurrent OpenAI-compatible LLM evaluator & SVG curve plotter."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from mathstress.core import DifficultyConfig
from mathstress.generators import (
    BoundaryShortcutGenerator,
    DynamicGraphGenerator,
    InsightTripletGenerator,
    IntegralDerivativeGenerator,
    OdeDerivativeGenerator,
    PiecewiseSequenceGenerator,
    PiecewiseSmoothGenerator,
    TaylorLimitGenerator,
)

EVAL_GENERATORS = {
    "taylor_limit": TaylorLimitGenerator(),
    "piecewise_smooth": PiecewiseSmoothGenerator(),
    "ode_ivp": OdeDerivativeGenerator(),
    "integral_deriv": IntegralDerivativeGenerator(),
    "insight_triplet": InsightTripletGenerator(),
    "shortcut_boundary": BoundaryShortcutGenerator(),
    "sequence": PiecewiseSequenceGenerator(),
    "graph_walk": DynamicGraphGenerator(),
}

SYSTEM_PROMPT = (
    "你正在参加一项严格的纯文本数学推理评测。请独立推导计算，不要调用任何外部工具。"
    "在回答的最后一行，必须严格按照以下格式给出最终精确答案（整数或最简分数 p/q，不要带单位或多余文字）：\n"
    "FINAL_ANSWER: <你的精确答案>"
)

PALETTE = ["#4f46e5", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4"]


@dataclass
class EvalConfig:
    base_url: str
    api_key: str
    model: str
    task: str = "taylor_limit"
    levels: list[int] = field(default_factory=lambda: [1, 4, 8, 12, 16])
    samples_per_level: int = 2
    skin: str = "math"
    base_seed: int = 1000
    max_tokens: int = 2048
    temperature: float = 0.0
    timeout: int = 90
    max_workers: int = 5


def load_dotenv(path: str = ".env") -> dict[str, str]:
    """Minimal zero-dependency .env parser (does not overwrite existing env vars)."""
    loaded: dict[str, str] = {}
    if not os.path.exists(path):
        return loaded
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                loaded[k] = v
                if k not in os.environ and v:
                    os.environ[k] = v
    return loaded


def list_models(base_url: str, api_key: str, timeout: int = 30) -> list[str]:
    """Query /models from an OpenAI-compatible API endpoint."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return [m["id"] for m in body.get("data", []) if "id" in m]


def normalize_latex_fraction(expr: str) -> str:
    """Convert simple LaTeX \\frac{a}{b} or -\\frac{a}{b} into a/b or -a/b."""
    s = expr.strip().replace("$", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\d?frac\{\s*([+-]?\d+)\s*\}\{\s*([+-]?\d+)\s*\}", r"\1/\2", s)
    s = re.sub(r"\s+", "", s)
    return s


def extract_final_answer(text: str) -> str:
    """Extract normalized final integer/fraction answer from model response."""
    if not text:
        return ""

    m = re.findall(r"FINAL_ANSWER\s*[:：]\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    if m:
        candidate = normalize_latex_fraction(m[-1])
        m_num = re.search(r"[+-]?\d+(?:/\d+)?", candidate)
        if m_num:
            return m_num.group(0)
        return candidate

    boxed = re.findall(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        candidate = normalize_latex_fraction(boxed[-1])
        m_num = re.search(r"[+-]?\d+(?:/\d+)?", candidate)
        if m_num:
            return m_num.group(0)
        return candidate

    norm = normalize_latex_fraction(text)
    nums = re.findall(r"[+-]?\d+(?:/\d+)?", norm)
    return nums[-1] if nums else ""


def call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout: int = 90,
    max_retries: int = 2,
    extra_body: dict[str, Any] | None = None,
    system_prompt: str | None = None,
    prefix_messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible /chat/completions endpoint with retry on 429/5xx."""
    url = base_url.rstrip("/") + "/chat/completions"
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt if system_prompt is not None else SYSTEM_PROMPT},
    ]
    if prefix_messages:
        messages.extend(prefix_messages)
    messages.append({"role": "user", "content": user_prompt})
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra_body:
        # Provider-specific switches (e.g. Qwen's enable_thinking) without changing the core payload.
        payload.update(extra_body)
    data = json.dumps(payload).encode("utf-8")

    last_err: str | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            elapsed = time.perf_counter() - t0
            body = json.loads(raw)
            choice = body["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning_content = msg.get("reasoning_content") or ""
            usage = body.get("usage") or {}
            comp_details = usage.get("completion_tokens_details") or {}
            return {
                "content": content,
                "elapsed_sec": round(elapsed, 3),
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(comp_details.get("reasoning_tokens", 0) or 0),
                "reasoning_chars": len(reasoning_content),
                "finish_reason": str(choice.get("finish_reason") or ""),
                "error": None,
            }
        except urllib.error.HTTPError as e:
            elapsed = time.perf_counter() - t0
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = (3.0 if e.code == 429 else 1.5) * (2**attempt)
                time.sleep(min(backoff, 20.0))
                continue
            return {
                "content": "",
                "elapsed_sec": round(elapsed, 3),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "reasoning_chars": 0,
                "finish_reason": "",
                "error": last_err,
            }
        except Exception as e:
            elapsed = time.perf_counter() - t0
            last_err = str(e)
            # Do not retry long read timeouts; retry transient SSL/connection resets once
            is_timeout = "timed out" in last_err.lower() or isinstance(e, TimeoutError)
            if (not is_timeout) and attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {
                "content": "",
                "elapsed_sec": round(elapsed, 3),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "reasoning_chars": 0,
                "finish_reason": "",
                "error": last_err,
            }

    return {
        "content": "",
        "elapsed_sec": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "reasoning_chars": 0,
        "finish_reason": "",
        "error": last_err or "Unknown error",
    }


def run_evaluation(config: EvalConfig, save_dir: str = "eval_results") -> dict[str, Any]:
    """Run a concurrent multi-level benchmark sweep and save reproducible JSONL records."""
    if config.task not in EVAL_GENERATORS:
        raise ValueError(f"Unknown task: {config.task}")
    gen = EVAL_GENERATORS[config.task]
    skin = config.skin if config.skin in gen.supported_skins else gen.supported_skins[0]

    os.makedirs(save_dir, exist_ok=True)
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", config.model)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(save_dir, f"{ts}_{safe_model}_{config.task}.jsonl")

    jobs: list[tuple[int, int, Any]] = []
    for lvl in config.levels:
        for idx in range(config.samples_per_level):
            seed = config.base_seed + lvl * 100 + idx
            problem = gen.generate(DifficultyConfig(level=lvl, seed=seed, skin=skin))
            jobs.append((lvl, seed, problem))

    def _run_one(job: tuple[int, int, Any]) -> dict[str, Any]:
        lvl, seed, problem = job
        resp = call_openai_compatible(
            base_url=config.base_url,
            api_key=config.api_key,
            model=config.model,
            user_prompt=problem.prompt,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            timeout=config.timeout,
        )
        pred = extract_final_answer(resp["content"]) if resp["error"] is None else ""
        is_ok = (resp["error"] is None) and problem.check_answer(pred)
        return {
            "problem_id": problem.problem_id,
            "level": lvl,
            "seed": seed,
            "ground_truth": problem.answer,
            "predicted": pred,
            "correct": is_ok,
            "elapsed_sec": resp["elapsed_sec"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "error": resp["error"],
        }

    all_records: list[dict[str, Any]] = []
    workers = max(1, min(config.max_workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futures):
            all_records.append(fut.result())

    all_records.sort(key=lambda r: (r["level"], r["seed"]))
    with open(log_path, "w", encoding="utf-8") as log_f:
        for rec in all_records:
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    level_summaries: list[dict[str, Any]] = []
    for lvl in config.levels:
        recs = [r for r in all_records if r["level"] == lvl]
        n = max(1, len(recs))
        correct = sum(1 for r in recs if r["correct"])
        errors = sum(1 for r in recs if r["error"] is not None)
        avg_lat = sum(r["elapsed_sec"] for r in recs) / n
        avg_tok = sum(r["completion_tokens"] for r in recs) / n
        level_summaries.append(
            {
                "level": lvl,
                "samples": len(recs),
                "correct": correct,
                "accuracy": round(correct / n * 100.0, 1),
                "avg_elapsed_sec": round(avg_lat, 2),
                "avg_completion_tokens": round(avg_tok, 1),
                "errors": errors,
            }
        )

    summary = {
        "model": config.model,
        "task": config.task,
        "skin": skin,
        "levels": level_summaries,
        "records": all_records,
        "log_path": os.path.abspath(log_path),
    }
    summary["svg"] = render_svg_chart(summary)
    return summary


def run_multi_model_evaluation(
    models: list[str],
    base_url: str,
    api_key: str,
    task: str = "taylor_limit",
    levels: list[int] | None = None,
    samples_per_level: int = 3,
    max_tokens: int = 2048,
    max_workers: int = 5,
    save_dir: str = "eval_results",
) -> dict[str, Any]:
    """Run paired evaluations across multiple models and build a combined SVG chart."""
    lvls = levels or [1, 4, 8, 12, 16]
    results: list[dict[str, Any]] = []
    for m in models:
        cfg = EvalConfig(
            base_url=base_url,
            api_key=api_key,
            model=m,
            task=task,
            levels=lvls,
            samples_per_level=samples_per_level,
            max_tokens=max_tokens,
            max_workers=max_workers,
        )
        results.append(run_evaluation(cfg, save_dir=save_dir))

    svg = render_multi_model_svg(results, task=task)
    os.makedirs(save_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    svg_path = os.path.abspath(os.path.join(save_dir, f"{ts}_comparison_{task}.svg"))
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    return {
        "task": task,
        "models": results,
        "svg": svg,
        "svg_path": svg_path,
    }


def render_svg_chart(summary: dict[str, Any]) -> str:
    """Render a clean dual-axis SVG chart (Accuracy & Latency) for one model."""
    levels = summary.get("levels", [])
    if not levels:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='600' height='120'></svg>"

    width, height = 640, 320
    pad_l, pad_r, pad_t, pad_b = 54, 56, 46, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs_val = [d["level"] for d in levels]
    min_x, max_x = min(xs_val), max(xs_val)
    span_x = max(1, max_x - min_x)
    max_lat = max([d["avg_elapsed_sec"] for d in levels] + [1.0])

    def map_x(lv: int) -> float:
        if len(levels) == 1:
            return pad_l + plot_w / 2
        return pad_l + (lv - min_x) / span_x * plot_w

    def map_y_acc(acc: float) -> float:
        return pad_t + plot_h - (acc / 100.0) * plot_h

    def map_y_lat(sec: float) -> float:
        return pad_t + plot_h - (sec / (max_lat * 1.15)) * plot_h

    acc_pts = " ".join(f"{map_x(d['level']):.1f},{map_y_acc(d['accuracy']):.1f}" for d in levels)
    lat_pts = " ".join(f"{map_x(d['level']):.1f},{map_y_lat(d['avg_elapsed_sec']):.1f}" for d in levels)

    grid_lines = []
    for pct in (0, 25, 50, 75, 100):
        y = map_y_acc(pct)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="4 3"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#4f46e5" text-anchor="end">{pct}%</text>'
        )

    x_ticks, dots = [], []
    for d in levels:
        x = map_x(d["level"])
        ya, yl = map_y_acc(d["accuracy"]), map_y_lat(d["avg_elapsed_sec"])
        x_ticks.append(f'<text x="{x:.1f}" y="{height - 18}" font-size="11" fill="#475569" text-anchor="middle">L{d["level"]}</text>')
        dots.append(
            f'<circle cx="{x:.1f}" cy="{ya:.1f}" r="4.5" fill="#4f46e5" stroke="#fff" stroke-width="1.5"/>'
            f'<circle cx="{x:.1f}" cy="{yl:.1f}" r="4" fill="#f97316" stroke="#fff" stroke-width="1.5"/>'
        )

    title = f"{summary['model']} on {summary['task']} (Accuracy vs Latency)"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;height:auto;background:#ffffff;border-radius:12px;border:1px solid #e2e8f0;">'
        f'<text x="{width/2:.1f}" y="24" font-size="13.5" font-weight="700" fill="#0f172a" text-anchor="middle">{title}</text>'
        + "".join(grid_lines)
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        + f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        + f'<polyline fill="none" stroke="#4f46e5" stroke-width="2.5" points="{acc_pts}"/>'
        + f'<polyline fill="none" stroke="#f97316" stroke-width="2" stroke-dasharray="6 4" points="{lat_pts}"/>'
        + "".join(dots)
        + "".join(x_ticks)
        + f'<text x="{width - pad_r + 6}" y="{pad_t + 6}" font-size="10.5" fill="#f97316">{max_lat*1.15:.1f}s</text>'
        + f'<text x="{width - pad_r + 6}" y="{height - pad_b}" font-size="10.5" fill="#f97316">0s</text>'
        + f'<rect x="{pad_l + 8}" y="{pad_t - 6}" width="10" height="10" rx="2" fill="#4f46e5"/>'
        + f'<text x="{pad_l + 22}" y="{pad_t + 3}" font-size="11" fill="#334155">准确率 (%)</text>'
        + f'<rect x="{pad_l + 96}" y="{pad_t - 6}" width="10" height="10" rx="2" fill="#f97316"/>'
        + f'<text x="{pad_l + 110}" y="{pad_t + 3}" font-size="11" fill="#334155">平均耗时 (s)</text>'
        + "</svg>"
    )


def render_multi_model_svg(results: list[dict[str, Any]], task: str = "benchmark") -> str:
    """Render an overlaid publication-style SVG comparing multiple models' accuracy collapse."""
    if not results or not results[0].get("levels"):
        return "<svg xmlns='http://www.w3.org/2000/svg' width='640' height='120'></svg>"

    width, height = 680, 360
    pad_l, pad_r, pad_t, pad_b = 56, 30, 52, 64
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_lvls = sorted({d["level"] for r in results for d in r.get("levels", [])})
    min_x, max_x = min(all_lvls), max(all_lvls)
    span_x = max(1, max_x - min_x)

    def map_x(lv: int) -> float:
        if len(all_lvls) == 1:
            return pad_l + plot_w / 2
        return pad_l + (lv - min_x) / span_x * plot_w

    def map_y(acc: float) -> float:
        return pad_t + plot_h - (acc / 100.0) * plot_h

    grid = []
    for pct in (0, 25, 50, 75, 100):
        y = map_y(pct)
        grid.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="4 3"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#475569" text-anchor="end">{pct}%</text>'
        )

    x_ticks = [
        f'<text x="{map_x(lv):.1f}" y="{height - pad_b + 18}" font-size="11" fill="#475569" text-anchor="middle">L{lv}</text>'
        for lv in all_lvls
    ]

    lines_svg, legend_svg = [], []
    for idx, res in enumerate(results):
        color = PALETTE[idx % len(PALETTE)]
        lvls = res.get("levels", [])
        pts = " ".join(f"{map_x(d['level']):.1f},{map_y(d['accuracy']):.1f}" for d in lvls)
        lines_svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{pts}"/>')
        for d in lvls:
            lines_svg.append(
                f'<circle cx="{map_x(d["level"]):.1f}" cy="{map_y(d["accuracy"]):.1f}" r="4.5" fill="{color}" stroke="#fff" stroke-width="1.5"/>'
            )
        short_name = res["model"].split("/")[-1][:26]
        lx = pad_l + (idx % 3) * 205
        ly = height - 22 + (idx // 3) * 16
        legend_svg.append(
            f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="{ly}" font-size="11" fill="#1e293b">{short_name}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;height:auto;background:#ffffff;border-radius:12px;border:1px solid #e2e8f0;">'
        f'<text x="{width/2:.1f}" y="26" font-size="14" font-weight="700" fill="#0f172a" text-anchor="middle">'
        f'MathStress Multi-Model Accuracy Collapse ({task})</text>'
        + "".join(grid)
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        + f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        + "".join(lines_svg)
        + "".join(x_ticks)
        + "".join(legend_svg)
        + "</svg>"
    )
