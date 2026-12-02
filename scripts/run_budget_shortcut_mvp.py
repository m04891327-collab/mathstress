"""1-Week MVP Paired Benchmark: Real Generation Budget x Shortcut Hint x 1-Digit Boundary.

Directly tests the core research question:
  "When given the same mathematical shortcut hint, does a larger real generation budget
   (`thinking_budget`) help LLMs verify applicability conditions, or merely help them
   execute an invalid shortcut more thoroughly?"

Experimental Grid (fully paired by independent seed):
  - Models     : 2 independent families with empirically verified native `thinking_budget`
                 (deepseek-ai/DeepSeek-V4.1-Flash, zai-org/GLM-5.3-Flash)
  - Budgets    : low vs high real `thinking_budget` (default: 512 vs 4096 reasoning tokens,
                 generous 180s timeout to decouple wall-clock latency from token budget)
  - Prompts    : `neutral` vs `shortcut_hint` (length-matched)
  - Mechanisms : `trig_boundary` (sin^2 + cos^2) & `exp_cos_boundary` (e^cos * e^-cos)
  - Validity   : `valid` (r = k, perturbation at x^{k+1}) vs `invalid` (r = k - 1, hits x^k)
  - Seeds      : fresh independent seeds (default: 6 seeds -> 192 calls total)

Metrics Reported (per cell & per mechanism):
  - Valid Acc (r = k), Invalid Acc (r = k - 1), Paired Both-Correct Rate (same seed)
  - Blind-Shortcut Misuse Rate (exact match to naive shortcut answer `c` on invalid items)
  - Real mean `reasoning_tokens`, `completion_tokens`, `finish_reason`, and timeout rate
  - Pure-SVG publication chart + standalone Markdown report + resumable JSONL log.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from fractions import Fraction
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _is_fatal_error, _is_timeout_error
from mathstress.core import DifficultyConfig
from mathstress.evaluator import call_openai_compatible, extract_final_answer, load_dotenv
from mathstress.generators.calculus import BoundaryShortcutGenerator

DEFAULT_MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "zai-org/GLM-5.3-Flash",
]
MECHANISM_SKINS = {
    "trig_boundary": ("trig_valid", "trig_invalid"),
    "exp_cos_boundary": ("exp_cos_valid", "exp_cos_invalid"),
}


def _frac_equal(a: str, b: str) -> bool:
    try:
        return Fraction(a.strip()) == Fraction(b.strip())
    except Exception:
        return a.strip() == b.strip()


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval (percentage 0..100)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def render_mvp_svg(summary_rows: list[dict[str, Any]]) -> str:
    """Publication-grade 2-panel Budget Phase-Transition chart (Paired Acc + Blind Misuse)."""
    models = []
    for r in summary_rows:
        if r["model"] not in models:
            models.append(r["model"])
    budgets = sorted({int(r["budget"]) for r in summary_rows})
    prompt_order = [p for p in ("neutral", "naive_hint", "shortcut_hint") if any(r["prompt_mode"] == p for r in summary_rows)]
    prompt_meta = {
        "neutral": ("中性提示 (neutral)", "#334155"),
        "naive_hint": ("无警告诱导 (naive_hint)", "#dc2626"),
        "shortcut_hint": ("验证提示 (verify_hint)", "#0f766e"),
    }

    n_panels = max(1, len(models))
    panel_w = 390
    gap_p = 30
    w = 54 + n_panels * panel_w + (n_panels - 1) * gap_p + 26
    h = 340
    pad_t, pad_b = 64, 54
    ph = h - pad_t - pad_b

    def sy(val: float) -> float:
        return pad_t + ph - (val / 100.0) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif;">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="20" y="22" font-size="13.5" font-weight="700" fill="#0f172a">'
        f'真实思考预算 × 提示条件：配对全对率（实线）与盲用捷径错答率（虚线）相变曲线</text>',
    ]

    # Top legend
    lx = 20
    for pm in prompt_order:
        lbl, col = prompt_meta[pm]
        elems.append(f'<line x1="{lx}" y1="40" x2="{lx + 18}" y2="40" stroke="{col}" stroke-width="2.4"/>')
        elems.append(f'<text x="{lx + 24}" y="44" font-size="10.5" fill="#334155">{lbl}</text>')
        lx += 168
    elems.append(f'<line x1="{lx}" y1="40" x2="{lx + 18}" y2="40" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,3"/>')
    elems.append(f'<text x="{lx + 24}" y="44" font-size="10.5" fill="#64748b">虚线 = 盲用捷径率</text>')

    lookup = {(r["model"], int(r["budget"]), r["prompt_mode"]): r for r in summary_rows}

    for pi, model in enumerate(models):
        ox = 54 + pi * (panel_w + gap_p)
        pw = panel_w - 20
        short_m = model.split("/")[-1]
        elems.append(f'<text x="{ox + pw / 2:.1f}" y="{pad_t - 6}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{html.escape(short_m)}</text>')

        for yv in (0, 20, 40, 60, 80, 100):
            yy = sy(yv)
            elems.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
            if pi == 0:
                elems.append(f'<text x="{ox - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')

        elems.append(f'<line x1="{ox}" y1="{pad_t}" x2="{ox}" y2="{pad_t + ph}" stroke="#94a3b8"/>')
        elems.append(f'<line x1="{ox}" y1="{pad_t + ph}" x2="{ox + pw}" y2="{pad_t + ph}" stroke="#94a3b8"/>')

        def sx(b_idx: int) -> float:
            if len(budgets) <= 1:
                return ox + pw / 2.0
            return ox + 20 + (b_idx / (len(budgets) - 1)) * (pw - 40)

        for bi, b in enumerate(budgets):
            xx = sx(bi)
            elems.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#f8fafc"/>')
            elems.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#475569">{b}</text>')
        elems.append(f'<text x="{ox + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="10.5" fill="#64748b">thinking_budget (tokens)</text>')

        for pm in prompt_order:
            _, col = prompt_meta[pm]
            pts_acc, pts_mis = [], []
            for bi, b in enumerate(budgets):
                row = lookup.get((model, b, pm))
                if not row:
                    continue
                xx = sx(bi)
                pts_acc.append((xx, sy(row["paired_acc"]), row["paired_acc"]))
                pts_mis.append((xx, sy(row["misuse_rate"]), row["misuse_rate"]))
            if len(pts_acc) >= 2:
                elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_acc)}"/>')
                elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.6" stroke-dasharray="4,3" opacity="0.75" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_mis)}"/>')
            for x, y, v in pts_acc:
                elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            for x, y, v in pts_mis:
                if v > 0:
                    elems.append(f'<rect x="{x - 2.5:.1f}" y="{y - 2.5:.1f}" width="5" height="5" fill="#ffffff" stroke="{col}" stroke-width="1.4"/>')

    elems.append("</svg>")
    return "\n".join(elems)


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress 1-Week MVP: Real Budget x Shortcut Hint x 1-Digit Boundary.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--budgets", nargs="+", type=int, default=[512, 1024, 2048, 4096], help="Real thinking_budget values.")
    parser.add_argument("--prompts", nargs="+", choices=["neutral", "naive_hint", "shortcut_hint"], default=["neutral", "naive_hint", "shortcut_hint"])
    parser.add_argument("--mechanisms", nargs="+", choices=list(MECHANISM_SKINS.keys()), default=["trig_boundary", "exp_cos_boundary"])
    parser.add_argument("--level", type=int, default=12, help="Level 12 -> target order k=14 (r=13 invalid vs r=14 valid).")
    parser.add_argument("--base-seed", type=int, default=9000)
    parser.add_argument("--num-seeds", type=int, default=6, help="Number of independent paired seeds (default 6 -> 192 calls).")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Final-content token cap (separate from thinking_budget).")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-dir", default="eval_results")
    parser.add_argument("--preview", action="store_true", help="Print matched pairs + exact call/cost estimate (¥0) and exit.")
    args = parser.parse_args()

    gen = BoundaryShortcutGenerator()
    seeds = [args.base_seed + i for i in range(args.num_seeds)]
    total_calls = len(args.models) * len(args.budgets) * len(args.prompts) * len(args.mechanisms) * 2 * len(seeds)

    if args.preview:
        print(f"\n================ 1-WEEK MVP PREVIEW (¥0, ZERO API CALLS) ================")
        print(f"Models     : {args.models}")
        print(f"Budgets    : thinking_budget in {args.budgets} (timeout={args.timeout}s)")
        print(f"Prompts    : {args.prompts}")
        print(f"Mechanisms : {args.mechanisms}")
        print(f"Level      : L{args.level} (order k={6 + 2 * ((args.level + 1) // 3)}) | Seeds: {seeds[0]}..{seeds[-1]} (n={len(seeds)})")
        print(f"Total calls: {total_calls} calls (Flash est. cost ~¥{total_calls * 0.025:.1f}–¥{total_calls * 0.05:.1f}, est. wall time ~{max(4, total_calls // 12)}–{max(8, total_calls // 6)} min)")
        for mech in args.mechanisms:
            v_skin, inv_skin = MECHANISM_SKINS[mech]
            pv = gen.generate(DifficultyConfig(level=args.level, seed=seeds[0], skin=v_skin), prompt_mode="shortcut_hint")
            pi = gen.generate(DifficultyConfig(level=args.level, seed=seeds[0], skin=inv_skin), prompt_mode="shortcut_hint")
            print(f"\n--- Mechanism: {mech} (seed={seeds[0]}, k={pv.metadata['order']}) ---")
            print(f"  [VALID   r={pv.metadata['perturb_exp']}] gt={pv.answer:8s} | blind={pv.metadata['blind_shortcut_answer']:8s} | {pv.metadata['expr']}")
            print(f"  [INVALID r={pi.metadata['perturb_exp']}] gt={pi.answer:8s} | blind={pi.metadata['blind_shortcut_answer']:8s} | {pi.metadata['expr']}")
        return

    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    # Fast pre-check before launching grid
    ping = call_openai_compatible(
        base_url=base_url,
        api_key=api_key,
        model=args.models[0],
        user_prompt="1+1=? FINAL_ANSWER: <num>",
        max_tokens=32,
        timeout=25,
        max_retries=0,
        extra_body={"thinking_budget": 64},
    )
    if _is_fatal_error(ping.get("error")):
        print(f"[ABORT] API pre-check failed: {ping.get('error')}", file=sys.stderr)
        sys.exit(2)

    os.makedirs(args.save_dir, exist_ok=True)
    cache_path = os.path.join(args.save_dir, "mvp_budget_shortcut.jsonl")
    cache: dict[tuple, dict[str, Any]] = {}
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    err = r.get("error")
                    if err is not None and not _is_timeout_error(err):
                        continue
                    key = (r["model"], int(r["thinking_budget"]), r["prompt_mode"], r["skin"], int(r["level"]), int(r["seed"]))
                    if key in cache and cache[key].get("error") is None and err is not None:
                        continue
                    cache[key] = r
                except Exception:
                    continue

    all_recs: list[dict[str, Any]] = []
    fatal_hit = False

    for model in args.models:
        if fatal_hit:
            break
        jobs = []
        for budget in args.budgets:
            for pmode in args.prompts:
                for mech in args.mechanisms:
                    for skin in MECHANISM_SKINS[mech]:
                        for sd in seeds:
                            key = (model, budget, pmode, skin, args.level, sd)
                            if key in cache:
                                all_recs.append(cache[key])
                            else:
                                prob = gen.generate(DifficultyConfig(level=args.level, seed=sd, skin=skin), prompt_mode=pmode)
                                jobs.append((budget, pmode, skin, sd, prob))

        print(f"\n>>> [MVP Grid] {model} | pending={len(jobs)} | cached={total_calls // len(args.models) - len(jobs)}", flush=True)
        if not jobs:
            continue

        def _run_one(job):
            budget, pmode, skin, sd, prob = job
            resp = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                user_prompt=prob.prompt,
                max_tokens=args.max_tokens,
                temperature=0.0,
                timeout=args.timeout,
                max_retries=1,
                extra_body={"thinking_budget": budget},
            )
            pred = extract_final_answer(resp["content"]) if resp["error"] is None else ""
            ok = (resp["error"] is None) and prob.check_answer(pred)
            blind_ans = prob.metadata["blind_shortcut_answer"]
            misused_shortcut = (
                (not prob.metadata["is_valid"])
                and (resp["error"] is None)
                and (not ok)
                and _frac_equal(pred, blind_ans)
            )
            return {
                "model": model,
                "task": "shortcut_boundary",
                "mechanism": prob.metadata["mechanism"],
                "is_valid": prob.metadata["is_valid"],
                "skin": skin,
                "prompt_mode": pmode,
                "thinking_budget": budget,
                "level": args.level,
                "order": prob.metadata["order"],
                "perturb_exp": prob.metadata["perturb_exp"],
                "seed": sd,
                "ground_truth": prob.answer,
                "blind_shortcut_answer": blind_ans,
                "predicted": pred,
                "correct": ok,
                "misused_shortcut": misused_shortcut,
                "elapsed_sec": resp["elapsed_sec"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "reasoning_tokens": resp.get("reasoning_tokens", 0),
                "finish_reason": resp.get("finish_reason", ""),
                "error": resp["error"],
            }

        with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for fut in as_completed([pool.submit(_run_one, j) for j in jobs]):
                rec = fut.result()
                err = rec.get("error")
                if _is_fatal_error(err):
                    fatal_hit = True
                    print(f"  [ABORT] Fatal API error on {model}: {err}", flush=True)
                    continue
                if err is None or _is_timeout_error(err):
                    with open(cache_path, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_recs.append(rec)
                tag = "OK" if rec["correct"] else (
                    "BLIND_MISUSE!" if rec["misused_shortcut"] else ("TIMEOUT" if _is_timeout_error(err) else "WRONG")
                )
                print(
                    f"  [{model.split('/')[-1]} | B={rec['thinking_budget']:4d} | {rec['prompt_mode']:13s} | {rec['skin']:15s} | s={rec['seed']}] "
                    f"-> {tag:13s} | {rec['elapsed_sec']:5.1f}s | reas={rec['reasoning_tokens']:4d} comp={rec['completion_tokens']:4d} | fin={rec['finish_reason']}",
                    flush=True,
                )

    # Paired aggregation
    by_cell: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    by_cell_mech: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_cell[(r["model"], int(r["thinking_budget"]), r["prompt_mode"])].append(r)
        by_cell_mech[(r["model"], int(r["thinking_budget"]), r["prompt_mode"], r["mechanism"])].append(r)

    def _calc_paired(rs: list[dict[str, Any]]) -> dict[str, Any]:
        valids = [r for r in rs if r["is_valid"]]
        invalids = [r for r in rs if not r["is_valid"]]
        v_ok = sum(1 for r in valids if r["correct"])
        i_ok = sum(1 for r in invalids if r["correct"])
        misuse = sum(1 for r in invalids if r["misused_shortcut"])
        to_cnt = sum(1 for r in rs if _is_timeout_error(r.get("error")))
        # Pair by (mechanism, seed)
        pair_map: dict[tuple[str, int], dict[bool, bool]] = defaultdict(dict)
        for r in rs:
            pair_map[(r["mechanism"], int(r["seed"]))][bool(r["is_valid"])] = bool(r["correct"])
        complete_pairs = [d for d in pair_map.values() if True in d and False in d]
        both_ok = sum(1 for d in complete_pairs if d[True] and d[False])
        v_acc = round(v_ok / max(1, len(valids)) * 100.0, 1)
        i_acc = round(i_ok / max(1, len(invalids)) * 100.0, 1)
        p_acc = round(both_ok / max(1, len(complete_pairs)) * 100.0, 1)
        m_rate = round(misuse / max(1, len(invalids)) * 100.0, 1)
        valid_rs = [r for r in rs if r.get("error") is None]
        avg_reas = int(round(sum(r.get("reasoning_tokens", 0) for r in valid_rs) / max(1, len(valid_rs))))
        avg_comp = int(round(sum(r.get("completion_tokens", 0) for r in valid_rs) / max(1, len(valid_rs))))
        return {
            "n_valid": len(valids),
            "n_invalid": len(invalids),
            "n_pairs": len(complete_pairs),
            "valid_acc": v_acc,
            "invalid_acc": i_acc,
            "paired_acc": p_acc,
            "paired_ci": _wilson_ci(both_ok, len(complete_pairs)),
            "misuse_rate": m_rate,
            "misuse_cnt": misuse,
            "timeouts": to_cnt,
            "avg_reas_tok": avg_reas,
            "avg_comp_tok": avg_comp,
        }

    summary_rows = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# MathStress 1-Week MVP Report: Real Generation Budget × Shortcut Hint × 1-Digit Boundary",
        "",
        f"Generated: {ts} | Level: L{args.level} (order $x^{{{6 + 2 * ((args.level + 1) // 3)}}}$) | Seeds: {seeds[0]}..{seeds[-1]} | Records: **{len(all_recs)}**",
        "",
        "## 1. Combined Paired Results (Both Independent Mechanisms)",
        "",
        "| Model | `thinking_budget` | Prompt | Valid Acc (`r=k`) | Invalid Acc (`r=k-1`) | Paired Both-OK (95% CI) | Blind-Shortcut Misuse | Avg Reas / Comp Tok | Timeouts |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model in args.models:
        for budget in args.budgets:
            for pmode in args.prompts:
                rs = by_cell.get((model, budget, pmode), [])
                if not rs:
                    continue
                st = _calc_paired(rs)
                summary_rows.append({"model": model, "budget": budget, "prompt_mode": pmode, **st})
                ci_l, ci_h = st["paired_ci"]
                lines.append(
                    f"| `{model}` | {budget} | `{pmode}` | {st['valid_acc']:.1f}% | **{st['invalid_acc']:.1f}%** | "
                    f"**{st['paired_acc']:.1f}%** [{ci_l:.0f}%, {ci_h:.0f}%] | **{st['misuse_rate']:.1f}%** ({st['misuse_cnt']}/{st['n_invalid']}) | "
                    f"{st['avg_reas_tok']} / {st['avg_comp_tok']} | {st['timeouts']} |"
                )

    lines.extend([
        "",
        "## 2. Per-Mechanism Consistency Check (`trig_boundary` vs `exp_cos_boundary`)",
        "",
        "| Model | Budget | Prompt | Mechanism | Valid Acc | Invalid Acc | Paired Both-OK | Blind Misuse | Avg Reas Tok |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for model in args.models:
        for budget in args.budgets:
            for pmode in args.prompts:
                for mech in args.mechanisms:
                    rs = by_cell_mech.get((model, budget, pmode, mech), [])
                    if not rs:
                        continue
                    st = _calc_paired(rs)
                    lines.append(
                        f"| `{model}` | {budget} | `{pmode}` | `{mech}` | {st['valid_acc']:.1f}% | "
                        f"{st['invalid_acc']:.1f}% | {st['paired_acc']:.1f}% | {st['misuse_rate']:.1f}% ({st['misuse_cnt']}/{st['n_invalid']}) | {st['avg_reas_tok']} |"
                    )

    md_path = os.path.abspath(os.path.join(args.save_dir, "mvp_budget_shortcut_report.md"))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    svg_path = os.path.abspath(os.path.join(args.save_dir, "mvp_budget_shortcut_chart.svg"))
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(render_mvp_svg(summary_rows))
    print(f"\nSaved MVP report: {md_path}\nSaved MVP chart : {svg_path}", flush=True)


if __name__ == "__main__":
    main()
