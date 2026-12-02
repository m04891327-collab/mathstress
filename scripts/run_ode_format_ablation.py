"""ODE Output-Format Burden Ablation: Fully Expanded Integer vs. Factored Exact Expression.

Tests how much of the `ode_ivp` collapse curve stems from multi-digit multiplication & long
decimal output burden vs. genuine high-order Leibniz recurrence reasoning.
Both formats run on identical seeds, identical models, and identical real `thinking_budget`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import _is_fatal_error, _is_timeout_error
from mathstress.core import DifficultyConfig
from mathstress.evaluator import call_openai_compatible, load_dotenv, normalize_latex_fraction
from mathstress.generators.calculus import OdeDerivativeGenerator

DEFAULT_MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "zai-org/GLM-5.3-Flash",
]


def safe_eval_exact_int_expr(raw: str) -> int | None:
    """Safely evaluate an exact integer/factorial arithmetic expression (no arbitrary code!).

    Supports: integers, +, -, *, ^ / **, parentheses, factorial(n), and postfix n! notation
    (e.g. `-3 * 2^12 * 18!`, `(-1)^5 * 14! * 25`). Rejects large unsafe exponents (> 500)
    or factorials (> 200) to guarantee constant-time safety.
    """
    if not raw or not raw.strip():
        return None
    s = raw.strip()
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("·", "*")
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    s = re.sub(r"\s+", "", s)
    # Strip trailing punctuation
    s = s.rstrip(".,;。，；")
    if not s:
        return None

    # Replace postfix factorial: (expr)! or digits! -> factorial(...)
    for _ in range(12):
        # First handle simple integer factorials like 18!
        s_new = re.sub(r"(\d+)!", r"factorial(\1)", s)
        # Then handle parenthesized factorials like (18)!
        s_new = re.sub(r"(\([^()]+\))!", r"factorial\1", s_new)
        if s_new == s:
            break
        s = s_new

    # Insert implicit multiplication: 2factorial( -> 2*factorial(, )( -> )*(, 2( -> 2*(
    s = re.sub(r"(\d)(factorial\()", r"\1*\2", s)
    s = re.sub(r"(\))(\()", r"\1*\2", s)
    s = re.sub(r"(\d)(\()", r"\1*\2", s)
    s = re.sub(r"(\))(\d)", r"\1*\2", s)
    s = re.sub(r"(\))(factorial\()", r"\1*\2", s)

    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError("Unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Pow):
                if right < 0 or right > 500:
                    raise ValueError("Exponent out of safe integer range")
                return left**right
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if right == 0 or left % right != 0:
                    raise ValueError("Non-exact division")
                return left // right
            raise ValueError("Unsupported binop")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "factorial":
            if len(node.args) != 1 or node.keywords:
                raise ValueError("factorial expects 1 arg")
            n = _eval(node.args[0])
            if n < 0 or n > 200:
                raise ValueError("factorial arg out of safe range")
            return math.factorial(n)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        return _eval(tree)
    except Exception:
        return None


def extract_answer_expr(text: str) -> str:
    """Extract raw expression after FINAL_ANSWER: or \\boxed{...}."""
    if not text:
        return ""
    m = re.findall(r"FINAL_ANSWER\s*[:：]\s*([^\n\r]+)", text, flags=re.IGNORECASE)
    if m:
        cand = normalize_latex_fraction(m[-1]).strip()
        cand = cand.strip("$` ")
        return cand
    boxed = re.findall(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        return normalize_latex_fraction(boxed[-1]).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress ODE Output-Format Burden Ablation.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--levels", nargs="+", type=int, default=[10, 15, 20, 25, 30])
    parser.add_argument("--base-seed", type=int, default=8000)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--thinking-budget", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=160)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--save-dir", default="eval_results")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    gen = OdeDerivativeGenerator()
    seeds = [args.base_seed + i for i in range(args.num_seeds)]
    formats = ("expanded", "factored_expr")
    total_calls = len(args.models) * len(formats) * len(args.levels) * len(seeds)

    if args.preview:
        print(f"=== ODE FORMAT ABLATION PREVIEW (¥0) ===")
        print(f"Models={args.models} | Levels={args.levels} | Seeds={seeds[0]}..{seeds[-1]} | Budget={args.thinking_budget} | Total calls={total_calls}")
        for lv in args.levels:
            p = gen.generate(DifficultyConfig(level=lv, seed=seeds[0]))
            print(f"  L{lv:2d} (order={p.metadata['order']:2d}): ans_digits={len(p.answer):3d} | preview={p.answer[:40]}")
        return

    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    os.makedirs(args.save_dir, exist_ok=True)
    cache_path = os.path.join(args.save_dir, "ode_format_ablation.jsonl")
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
                    cache[(r["model"], r["format_mode"], int(r["level"]), int(r["seed"]), int(r["thinking_budget"]))] = r
                except Exception:
                    continue

    all_recs: list[dict[str, Any]] = []
    fatal_hit = False

    for model in args.models:
        if fatal_hit:
            break
        jobs = []
        for fmt in formats:
            for lv in args.levels:
                for sd in seeds:
                    key = (model, fmt, lv, sd, args.thinking_budget)
                    if key in cache:
                        all_recs.append(cache[key])
                    else:
                        prob = gen.generate(DifficultyConfig(level=lv, seed=sd))
                        if fmt == "expanded":
                            prompt = prob.prompt + "\n注意：必须输出完全展开后的精确十进制整数（禁止保留阶乘或乘方未展开形式）。"
                        else:
                            prompt = (
                                prob.prompt
                                + "\n注意：允许直接用精确的阶乘与算术表达式形式输出答案（如 `-3 * 2^5 * 14!` 或 `12! * 7 + 5`），"
                                "后台将按数学精确等价性自动判分，无需强行展开成超长十进制数。"
                            )
                        jobs.append((fmt, lv, sd, prob, prompt))

        print(f"\n>>> [ODE Format Ablation] {model} | pending={len(jobs)}", flush=True)
        if not jobs:
            continue

        def _one(job):
            fmt, lv, sd, prob, prompt = job
            resp = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                user_prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=0.0,
                timeout=args.timeout,
                max_retries=1,
                extra_body={"thinking_budget": args.thinking_budget},
            )
            raw_pred = extract_answer_expr(resp["content"]) if resp["error"] is None else ""
            gt_int = int(prob.answer)
            if resp["error"] is None:
                if fmt == "expanded":
                    ok = prob.check_answer(raw_pred)
                else:
                    val = safe_eval_exact_int_expr(raw_pred)
                    ok = (val is not None) and (val == gt_int)
            else:
                ok = False
            return {
                "model": model,
                "task": "ode_ivp",
                "format_mode": fmt,
                "level": lv,
                "order": prob.metadata["order"],
                "seed": sd,
                "thinking_budget": args.thinking_budget,
                "ans_digits": len(prob.answer),
                "ground_truth": prob.answer,
                "predicted": raw_pred[:120],
                "correct": ok,
                "elapsed_sec": resp["elapsed_sec"],
                "completion_tokens": resp["completion_tokens"],
                "reasoning_tokens": resp.get("reasoning_tokens", 0),
                "finish_reason": resp.get("finish_reason", ""),
                "error": resp["error"],
            }

        with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for fut in as_completed([pool.submit(_one, j) for j in jobs]):
                rec = fut.result()
                err = rec.get("error")
                if _is_fatal_error(err):
                    fatal_hit = True
                    print(f"  [ABORT] {model}: {err}", flush=True)
                    continue
                if err is None or _is_timeout_error(err):
                    with open(cache_path, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_recs.append(rec)
                tag = "OK" if rec["correct"] else ("TIMEOUT" if _is_timeout_error(err) else "WRONG")
                print(
                    f"  [{model.split('/')[-1]} | {rec['format_mode']:13s} | L{rec['level']:2d}(d={rec['ans_digits']:2d}) | s={rec['seed']}] "
                    f"-> {tag:7s} | {rec['elapsed_sec']:5.1f}s | reas={rec['reasoning_tokens']:4d} comp={rec['completion_tokens']:4d}",
                    flush=True,
                )

    # Summarize
    by_mf: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_mfl: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_mf[(r["model"], r["format_mode"])].append(r)
        by_mfl[(r["model"], r["format_mode"], int(r["level"]))].append(r)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# MathStress ODE Output-Format Burden Ablation Report",
        "",
        f"Generated: {ts} | Levels: {args.levels} | Seeds: {seeds[0]}..{seeds[-1]} | `thinking_budget`: {args.thinking_budget} | Records: **{len(all_recs)}**",
        "",
        "## 1. Overall Accuracy & Token Burden (`expanded` vs `factored_expr`)",
        "",
        "| Model | `expanded` Acc | `factored_expr` Acc | Format Gain | Avg Reas Tok (`exp` → `fac`) | Avg Comp Tok (`exp` → `fac`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in args.models:
        e_rs = by_mf[(m, "expanded")]
        f_rs = by_mf[(m, "factored_expr")]
        e_acc = round(sum(1 for r in e_rs if r["correct"]) / max(1, len(e_rs)) * 100.0, 1)
        f_acc = round(sum(1 for r in f_rs if r["correct"]) / max(1, len(f_rs)) * 100.0, 1)
        e_rt = int(round(sum(r["reasoning_tokens"] for r in e_rs if r["error"] is None) / max(1, sum(1 for r in e_rs if r["error"] is None))))
        f_rt = int(round(sum(r["reasoning_tokens"] for r in f_rs if r["error"] is None) / max(1, sum(1 for r in f_rs if r["error"] is None))))
        e_ct = int(round(sum(r["completion_tokens"] for r in e_rs if r["error"] is None) / max(1, sum(1 for r in e_rs if r["error"] is None))))
        f_ct = int(round(sum(r["completion_tokens"] for r in f_rs if r["error"] is None) / max(1, sum(1 for r in f_rs if r["error"] is None))))
        lines.append(
            f"| `{m}` | {e_acc:.1f}% | **{f_acc:.1f}%** | **{f_acc - e_acc:+.1f}%** | {e_rt} → {f_rt} | {e_ct} → {f_ct} |"
        )

    lines.extend([
        "",
        "## 2. Level-by-Level Shift",
        "",
        "| Model | Level | Order | Ans Digits | `expanded` Acc | `factored_expr` Acc | Gain |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for m in args.models:
        for lv in args.levels:
            e_rs = by_mfl[(m, "expanded", lv)]
            f_rs = by_mfl[(m, "factored_expr", lv)]
            if not e_rs and not f_rs:
                continue
            order = (e_rs or f_rs)[0]["order"]
            digs = (e_rs or f_rs)[0]["ans_digits"]
            ea = round(sum(1 for r in e_rs if r["correct"]) / max(1, len(e_rs)) * 100.0, 1)
            fa = round(sum(1 for r in f_rs if r["correct"]) / max(1, len(f_rs)) * 100.0, 1)
            lines.append(f"| `{m}` | L{lv} | {order} | ~{digs} | {ea:.0f}% | **{fa:.0f}%** | **{fa - ea:+.0f}%** |")

    md_path = os.path.abspath(os.path.join(args.save_dir, "ode_format_ablation_report.md"))
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved ODE format ablation report: {md_path}", flush=True)


if __name__ == "__main__":
    main()
