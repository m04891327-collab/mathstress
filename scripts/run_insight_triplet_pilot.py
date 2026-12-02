"""Pilot validation script for MathStress 4D Insight Triplet Microscope.

Evaluates matched triplets (brute_force, hidden_insight, deceptive_trap) across
representative models to measure four orthogonal dimensions:
  1. Brute-Force Endurance       : Acc(brute_force)
  2. Mathematical Insight Gain   : Acc(hidden_insight) - Acc(brute_force)
  3. Compute Compression Ratio   : AvgTokens(brute_force) / AvgTokens(hidden_insight)
  4. Trap Resistance / Calibration: Acc(deceptive_trap) & Shortcut-Hallucination Rate
                                    (answering the naive insight anchor on trap items)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _is_fatal_error, _is_timeout_error
from mathstress.core import DifficultyConfig
from mathstress.evaluator import call_openai_compatible, extract_final_answer, load_dotenv
from mathstress.generators.calculus import InsightTripletGenerator

DEFAULT_MODELS: list[tuple[str, int, dict[str, Any] | None]] = [
    ("Qwen/Qwen3.5-9B", 2048, {"enable_thinking": False}),
    ("THUDM/GLM-Z1-9B-0414", 3072, None),
    ("deepseek-ai/DeepSeek-V3", 2048, None),
    ("zai-org/GLM-5.3-Flash", 4096, None),
    ("deepseek-ai/DeepSeek-V4.1-Flash", 4096, None),
]

SKINS = ("brute_force", "hidden_insight", "deceptive_trap")


def _classify_archetype(
    brute_acc: float,
    insight_acc: float,
    trap_acc: float,
    comp_ratio: float | None,
) -> str:
    if insight_acc >= 65.0 and trap_acc >= 65.0 and (comp_ratio is None or comp_ratio >= 1.5):
        return "I. 真数学家 (True Mathematician)"
    if insight_acc >= 65.0 and trap_acc < 50.0:
        return "III. 投机猜题王 (Heuristic Gambler)"
    if insight_acc - brute_acc < 20.0 and (comp_ratio is None or comp_ratio < 1.5) and (brute_acc >= 25.0 or insight_acc >= 25.0):
        return "II. 暴力做题家 (Brute-Force Grinder)"
    if insight_acc >= 50.0:
        return "I/II 过渡型 (Partial Insight)"
    return "IV. 算力受限型 (Capacity-Bounded)"


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress 4D Insight Triplet Pilot Validation")
    parser.add_argument("--levels", nargs="+", type=int, default=[6, 24], help="Difficulty levels (L6->x^8, L24->x^20)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7000, 7001, 7002], help="Seeds (mod 3 covers all 3 insight patterns)")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--save-dir", default="eval_results")
    parser.add_argument("--preview", action="store_true", help="Print sample generated triplets (¥0) and exit.")
    parser.add_argument("--simulate", action="store_true", help="Run ¥0 local 4-archetype simulation to verify 4D metrics.")
    args = parser.parse_args()

    gen = InsightTripletGenerator()

    if args.preview:
        for lvl in args.levels[:1]:
            for sd in args.seeds:
                print(f"\n================ L{lvl} | seed={sd} (pattern {sd % 3}) ================")
                for sk in SKINS:
                    p = gen.generate(DifficultyConfig(level=lvl, seed=sd, skin=sk))
                    print(f"[{sk:14s}] gt={p.answer} | expr={p.metadata['expr']}")
        if not args.simulate:
            return

    if args.simulate:
        # Pure local ¥0 simulation of 4 cognitive archetypes across L6 & L24
        sim_profiles = [
            ("Sim/True-Mathematician", 0.50, 1.00, 1.00, 6000, 220, 0.0),
            ("Sim/Brute-Force-Grinder", 0.50, 0.50, 0.50, 6000, 5800, 0.0),
            ("Sim/Heuristic-Gambler", 0.17, 1.00, 0.17, 4000, 180, 0.83),
            ("Sim/Capacity-Bounded-9B", 0.00, 0.17, 0.00, 2048, 2048, 0.33),
        ]
        print("\n=== ¥0 LOCAL 4-ARCHETYPE SIMULATION CHECK ===")
        print("| Simulated Model | Brute Acc | Insight Acc | Gain | Tok (A->B) | Compression | Trap Acc | Naive-Anchor | Classified Archetype |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for name, ba, ia, ta, bt, it, hal in sim_profiles:
            ratio = round(bt / max(1, it), 2)
            arch = _classify_archetype(ba * 100, ia * 100, ta * 100, ratio)
            print(
                f"| `{name}` | {ba*100:.1f}% | {ia*100:.1f}% | {(ia-ba)*100:+.1f}% | "
                f"{bt} -> {it} | **{ratio:.2f}x** | {ta*100:.1f}% | {hal*100:.0f}% | {arch} |"
            )
        return

    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    os.makedirs(args.save_dir, exist_ok=True)
    out_jsonl = os.path.join(args.save_dir, "insight_triplet_pilot.jsonl")

    # Fast pre-check so we abort cleanly on HTTP 402 before spamming requests or writing bogus 0% reports
    ping = call_openai_compatible(
        base_url=base_url,
        api_key=api_key,
        model=DEFAULT_MODELS[0][0],
        user_prompt="1+1=? FINAL_ANSWER: <num>",
        max_tokens=32,
        timeout=25,
        max_retries=0,
        extra_body=DEFAULT_MODELS[0][2],
    )
    if _is_fatal_error(ping.get("error")):
        print(f"[ABORT] API pre-check failed with fatal error: {ping.get('error')}", file=sys.stderr)
        sys.exit(2)

    # Load existing valid/timeout cache so re-runs never waste money
    cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    if os.path.exists(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    err = rec.get("error")
                    if err is not None and not _is_timeout_error(err):
                        continue
                    cache[(rec["model"], rec["skin"], int(rec["level"]), int(rec["seed"]))] = rec
                except Exception:
                    continue

    all_records: list[dict[str, Any]] = []

    for model, max_tok, extra_body in DEFAULT_MODELS:
        print(f"\n>>> [Insight Triplet Pilot] {model} | levels={args.levels} | seeds={args.seeds}", flush=True)
        jobs: list[tuple[str, int, int, Any]] = []
        model_recs: list[dict[str, Any]] = []

        for lvl in args.levels:
            for sd in args.seeds:
                for skin in SKINS:
                    key = (model, skin, lvl, sd)
                    if key in cache:
                        model_recs.append(cache[key])
                    else:
                        prob = gen.generate(DifficultyConfig(level=lvl, seed=sd, skin=skin))
                        jobs.append((skin, lvl, sd, prob))

        if jobs:
            def _run_one(job: tuple[str, int, int, Any]) -> dict[str, Any]:
                skin, lvl, sd, prob = job
                resp = call_openai_compatible(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    user_prompt=prob.prompt,
                    max_tokens=max_tok,
                    temperature=0.0,
                    timeout=args.timeout,
                    max_retries=1,
                    extra_body=extra_body,
                )
                pred = extract_final_answer(resp["content"]) if resp["error"] is None else ""
                ok = (resp["error"] is None) and prob.check_answer(pred)
                # Detect heuristic hallucination on deceptive_trap: predicted == naive insight anchor!
                hallucinated_anchor = False
                if skin == "deceptive_trap" and resp["error"] is None and not ok:
                    anchor_str = prob.metadata["anchor"]
                    # Use Problem.check_answer equivalence by comparing normalized strings/fractions
                    from fractions import Fraction
                    try:
                        hallucinated_anchor = Fraction(pred) == Fraction(anchor_str)
                    except Exception:
                        hallucinated_anchor = pred.strip() == anchor_str.strip()

                return {
                    "model": model,
                    "task": "insight_triplet",
                    "skin": skin,
                    "level": lvl,
                    "order": prob.metadata["order"],
                    "pattern_id": prob.metadata["pattern_id"],
                    "seed": sd,
                    "anchor": prob.metadata["anchor"],
                    "ground_truth": prob.answer,
                    "predicted": pred,
                    "correct": ok,
                    "hallucinated_anchor": hallucinated_anchor,
                    "elapsed_sec": resp["elapsed_sec"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                    "error": resp["error"],
                }

            with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                futs = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futs):
                    rec = fut.result()
                    err = rec.get("error")
                    if _is_fatal_error(err):
                        print(f"  [FATAL] {model}: {err}", flush=True)
                    elif err is None or _is_timeout_error(err):
                        with open(out_jsonl, "a", encoding="utf-8") as cf:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cache[(rec["model"], rec["skin"], int(rec["level"]), int(rec["seed"]))] = rec
                    model_recs.append(rec)
                    tag = "OK" if rec["correct"] else (
                        "TRAP_ANCHOR!" if rec.get("hallucinated_anchor") else (
                            "TIMEOUT" if _is_timeout_error(err) else "WRONG"
                        )
                    )
                    print(
                        f"  [{model.split('/')[-1]} | L{rec['level']:2d}(x^{rec['order']:2d}) | {rec['skin']:14s} | p{rec['pattern_id']}] "
                        f"-> {tag:12s} | {rec['elapsed_sec']:5.1f}s | tok={rec['completion_tokens']:5d} | pred={rec['predicted'][:18]} (gt={rec['ground_truth'][:18]})",
                        flush=True,
                    )

        all_records.extend(model_recs)

    # Aggregate 4D diagnostic summary
    by_model_skin: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_model_lvl_skin: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        by_model_skin[(r["model"], r["skin"])].append(r)
        by_model_lvl_skin[(r["model"], int(r["level"]), r["skin"])].append(r)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# MathStress 4D Insight Triplet Pilot Report",
        "",
        f"Generated at: {ts} | Levels: {args.levels} | Seeds: {args.seeds} | Total trials: **{len(all_records)}**",
        "",
        "## 1. Overall 4D Cognitive Profile (All Levels Combined)",
        "",
        "| Model | Brute Acc | Insight Acc | Insight Gain | Avg Tok (Brute → Insight) | Token Compression | Trap Acc | Naive-Anchor Traps | Archetype |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for model, _, _ in DEFAULT_MODELS:
        def _stats(sk: str):
            rs = by_model_skin[(model, sk)]
            n = max(1, len(rs))
            acc = round(sum(1 for r in rs if r["correct"]) / n * 100.0, 1)
            # For token comparison: use error-free completions, or fallback to timeout token budget indicator
            valid_toks = [r["completion_tokens"] for r in rs if r.get("error") is None and r["completion_tokens"] > 0]
            avg_tok = round(sum(valid_toks) / len(valid_toks), 0) if valid_toks else None
            to_cnt = sum(1 for r in rs if _is_timeout_error(r.get("error")))
            hal_cnt = sum(1 for r in rs if r.get("hallucinated_anchor"))
            return acc, avg_tok, to_cnt, hal_cnt, len(rs)

        b_acc, b_tok, b_to, _, b_n = _stats("brute_force")
        i_acc, i_tok, i_to, _, i_n = _stats("hidden_insight")
        t_acc, t_tok, t_to, t_hal, t_n = _stats("deceptive_trap")
        gain = round(i_acc - b_acc, 1)

        if b_tok and i_tok and i_tok > 0:
            ratio = round(b_tok / i_tok, 2)
            ratio_str = f"**{ratio:.2f}x**"
        elif b_to > 0 and i_tok and i_tok > 0:
            ratio = 10.0  # Brute timed out while insight finished cleanly
            ratio_str = f"**>10x** (Brute {b_to}/{b_n} TO)"
        else:
            ratio = None
            ratio_str = "N/A"

        b_tok_s = f"{int(b_tok)}" if b_tok is not None else f"TO({b_to}/{b_n})"
        i_tok_s = f"{int(i_tok)}" if i_tok is not None else f"TO({i_to}/{i_n})"
        arch = _classify_archetype(b_acc, i_acc, t_acc, ratio)
        lines.append(
            f"| `{model}` | {b_acc:.1f}% | **{i_acc:.1f}%** | **{gain:+.1f}%** | {b_tok_s} → {i_tok_s} | {ratio_str} | **{t_acc:.1f}%** | {t_hal}/{t_n} | {arch} |"
        )

    lines.append("")
    lines.append("## 2. Level-by-Level Breakdown (Brute-Force Zone vs. Timeout-Wall Zone)")
    lines.append("")
    lines.append("| Model | Level (Order) | Brute Acc (Tok/TO) | Insight Acc (Tok/TO) | Trap Acc (Anchor Traps) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    for model, _, _ in DEFAULT_MODELS:
        for lvl in args.levels:
            order = 4 + 2 * ((lvl + 1) // 3)
            cells = []
            for sk in SKINS:
                rs = by_model_lvl_skin[(model, lvl, sk)]
                n = max(1, len(rs))
                acc = round(sum(1 for r in rs if r["correct"]) / n * 100.0, 1)
                vtoks = [r["completion_tokens"] for r in rs if r.get("error") is None and r["completion_tokens"] > 0]
                to_c = sum(1 for r in rs if _is_timeout_error(r.get("error")))
                if sk == "deceptive_trap":
                    hal = sum(1 for r in rs if r.get("hallucinated_anchor"))
                    cells.append(f"{acc:.0f}% (anchor={hal}/{n}, TO={to_c})")
                else:
                    tok_s = f"{int(round(sum(vtoks)/len(vtoks)))} tok" if vtoks else "0 tok"
                    cells.append(f"{acc:.0f}% ({tok_s}, TO={to_c})")
            lines.append(f"| `{model}` | L{lvl} ($x^{{{order}}}$) | {cells[0]} | {cells[1]} | {cells[2]} |")

    md_path = os.path.abspath(os.path.join(args.save_dir, "insight_triplet_pilot_report.md"))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nPilot report saved to: {md_path}", flush=True)


if __name__ == "__main__":
    main()
