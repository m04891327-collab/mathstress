"""Zero-waste gap auditor & precision patch runner for MathStress experiments.

Features:
  - `--audit` (default, ¥0 cost): scans all `eval_results/*cache*.jsonl` files and reports:
      1) OPEN curves that have not reached 0% or L100 yet
      2) Under-sampled levels (`n < 5`)
      3) Active plateau/transition gaps exceeding `--max-plateau-gap` (default 12)
      4) Ready-to-run staged budget plans (`tier0_free`, `card1_taylor`, `card2_piecewise`,
         `card3_ode_ivp`, `card4_graph_walk`)
  - `--stage <name>`: runs the selected stage with full 3-stage adaptive probing PLUS
    Stage-4 Plateau Midpoint Verification (`--max-plateau-gap 12`), automatically reusing
    every valid cached record (and confirmed timeout walls via `--reuse-timeouts`) across
    account/key switches without re-spending a single token.
  - `--topup-only`: ONLY fills missing seeds (`n < 5`) on already-evaluated levels for a
    given `--task` and `--models`.
  - `--refresh-reports`: regenerates the interactive HTML dashboard and methodology report
    after patching.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.adaptive import (
    _is_fatal_error,
    _is_timeout_error,
    _load_summary_cache,
    run_parallel_models_adaptive,
)
from mathstress.core import DifficultyConfig
from mathstress.evaluator import (
    EVAL_GENERATORS,
    call_openai_compatible,
    extract_final_answer,
    load_dotenv,
)

# Model specs: (model_id, max_tokens, extra_body)
MODEL_SPECS: dict[str, tuple[str, int, dict[str, Any] | None]] = {
    "Qwen/Qwen2.5-7B-Instruct": ("Qwen/Qwen2.5-7B-Instruct", 2048, None),
    "THUDM/GLM-4-9B-0414": ("THUDM/GLM-4-9B-0414", 2048, None),
    "THUDM/GLM-Z1-9B-0414": ("THUDM/GLM-Z1-9B-0414", 3072, None),
    "Qwen/Qwen3-8B": ("Qwen/Qwen3-8B", 2048, {"enable_thinking": False}),
    "Qwen/Qwen3.5-4B": ("Qwen/Qwen3.5-4B", 2048, {"enable_thinking": False}),
    "Qwen/Qwen3.5-9B": ("Qwen/Qwen3.5-9B", 2048, {"enable_thinking": False}),
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": ("deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", 3072, None),
    "THUDM/GLM-4-32B-0414": ("THUDM/GLM-4-32B-0414", 2048, None),
    "Qwen/Qwen3.5-27B": ("Qwen/Qwen3.5-27B", 2048, {"enable_thinking": False}),
    "Qwen/Qwen3.6-27B": ("Qwen/Qwen3.6-27B", 2048, {"enable_thinking": False}),
    "Qwen/Qwen3.8-27B": ("Qwen/Qwen3.8-27B", 2048, {"enable_thinking": False}),
    "ByteDance-Seed/Seed-OSS-36B-Instruct": ("ByteDance-Seed/Seed-OSS-36B-Instruct", 2048, None),
    "deepseek-ai/DeepSeek-V3": ("deepseek-ai/DeepSeek-V3", 2048, None),
    "deepseek-ai/DeepSeek-R1": ("deepseek-ai/DeepSeek-R1", 3072, None),
    "zai-org/GLM-5.2": ("zai-org/GLM-5.2", 3072, None),
    "zai-org/GLM-5.3-Flash": ("zai-org/GLM-5.3-Flash", 3072, None),
    "zai-org/GLM-5.3": ("zai-org/GLM-5.3", 4096, None),
    "deepseek-ai/DeepSeek-V4.1-Flash": ("deepseek-ai/DeepSeek-V4.1-Flash", 4096, None),
    "meituan-longcat/LongCat-2.0": ("meituan-longcat/LongCat-2.0", 4096, None),
    "moonshotai/Kimi-K2.7-Code": ("moonshotai/Kimi-K2.7-Code", 4096, None),
    "Pro/moonshotai/Kimi-K2.6": ("Pro/moonshotai/Kimi-K2.6", 4096, None),
    "tencent/Hy4-preview": ("tencent/Hy4-preview", 4096, None),
}

# Staged SiliconFlow budget plans (seamless resume across ¥16 cards)
STAGE_PLANS: dict[str, dict[str, Any]] = {
    "tier0_free": {
        "desc": "¥0 免费梯队全补齐：闭口 DS-R1-Qwen3-8B、补全免费模型缺样本(Qwen3-8B/3.5-4B/9B/2.5-7B)、免费模型跑 ode_ivp",
        "runs": [
            (
                "taylor_limit",
                [
                    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
                    "Qwen/Qwen3-8B",
                    "Qwen/Qwen3.5-4B",
                ],
            ),
            (
                "piecewise_smooth",
                [
                    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
                    "Qwen/Qwen3-8B",
                    "Qwen/Qwen3.5-9B",
                    "Qwen/Qwen2.5-7B-Instruct",
                ],
            ),
            (
                "ode_ivp",
                [
                    "THUDM/GLM-4-9B-0414",
                    "Qwen/Qwen3.5-4B",
                    "Qwen/Qwen3.5-9B",
                    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
                ],
            ),
        ],
    },
    "card1_taylor": {
        "desc": "卡1 (约¥16)：taylor_limit 全面闭口+加密+平台中点抽检（Hy4/GLM-5.3-Flash/V4.1-Flash/LongCat/GLM-5.3/Kimi/GLM-5.2）",
        "runs": [
            (
                "taylor_limit",
                [
                    "tencent/Hy4-preview",
                    "zai-org/GLM-5.3-Flash",
                    "deepseek-ai/DeepSeek-V4.1-Flash",
                    "meituan-longcat/LongCat-2.0",
                    "zai-org/GLM-5.3",
                    "moonshotai/Kimi-K2.7-Code",
                    "Pro/moonshotai/Kimi-K2.6",
                    "zai-org/GLM-5.2",
                ],
            ),
        ],
    },
    "card2_piecewise": {
        "desc": "卡2 (约¥16)：piecewise_smooth 冲刺 L100 + 补齐 5 大旗舰 + 平台中点抽检",
        "runs": [
            (
                "piecewise_smooth",
                [
                    "deepseek-ai/DeepSeek-V4.1-Flash",
                    "zai-org/GLM-5.3-Flash",
                    "zai-org/GLM-5.3",
                    "meituan-longcat/LongCat-2.0",
                    "moonshotai/Kimi-K2.7-Code",
                    "Pro/moonshotai/Kimi-K2.6",
                    "tencent/Hy4-preview",
                ],
            ),
        ],
    },
    "card3_ode_ivp": {
        "desc": "卡3 (约¥16)：第三微积分板块 ode_ivp（8 个跨梯队中/大/旗舰代表模型完整曲线）",
        "runs": [
            (
                "ode_ivp",
                [
                    "THUDM/GLM-4-32B-0414",
                    "Qwen/Qwen3.6-27B",
                    "deepseek-ai/DeepSeek-V3",
                    "zai-org/GLM-5.2",
                    "zai-org/GLM-5.3-Flash",
                    "deepseek-ai/DeepSeek-V4.1-Flash",
                    "meituan-longcat/LongCat-2.0",
                    "tencent/Hy4-preview",
                ],
            ),
        ],
    },
    "card4_graph_walk": {
        "desc": "卡4 (约¥5–¥8)：同构换皮对照实验 graph_walk (math vs story，6 个跨梯队代表模型)",
        "isomorphic_models": [
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.6-27B",
            "deepseek-ai/DeepSeek-V3",
            "zai-org/GLM-5.3-Flash",
            "deepseek-ai/DeepSeek-V4.1-Flash",
        ],
    },
}


def load_all_cache_records(save_dir: str = "eval_results") -> dict[tuple[str, str, int, int], dict[str, Any]]:
    """Load deduplicated records (error-free + genuine timeouts) across all cache files."""
    all_recs: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(save_dir, "*cache*.jsonl"))):
        for key, rec in _load_summary_cache(path).items():
            if key in all_recs and all_recs[key].get("error") is None and rec.get("error") is not None:
                continue
            all_recs[key] = rec
    return all_recs


def audit_gaps(
    save_dir: str = "eval_results",
    samples_per_level: int = 5,
    max_plateau_gap: int = 12,
) -> dict[str, Any]:
    """Audit OPEN curves, under-sampled levels, and wide active gaps across all tasks."""
    all_recs = load_all_cache_records(save_dir)
    by_tm: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for (model, task, lvl, _seed), rec in all_recs.items():
        by_tm[(task, model)][lvl].append(rec)

    report: dict[str, Any] = {"tasks": {}}
    print("\n================ MathStress 全量数据缺口体检 (¥0 本地扫描) ================")
    for task in ("taylor_limit", "piecewise_smooth", "ode_ivp"):
        models = sorted(m for t, m in by_tm if t == task)
        open_curves: list[tuple[str, int, float]] = []
        undersampled: list[tuple[str, list[tuple[int, int]]]] = []
        wide_gaps: list[tuple[str, list[str]]] = []

        for m in models:
            lvl_map = by_tm[(task, m)]
            lvls = sorted(lvl_map.keys())
            pts: list[tuple[int, float, int]] = []
            u_list: list[tuple[int, int]] = []
            for lv in lvls:
                recs = lvl_map[lv]
                valid = [r for r in recs if r.get("error") is None]
                c = sum(1 for r in valid if r.get("correct"))
                acc = round(c / max(samples_per_level, len(recs)) * 100.0, 1)
                pts.append((lv, acc, len(recs)))
                if len(recs) < samples_per_level:
                    u_list.append((lv, len(recs)))
            if u_list:
                undersampled.append((m, u_list))

            has_zero = any(a == 0.0 for _, a, _ in pts)
            if not has_zero and pts[-1][0] < 100:
                open_curves.append((m, pts[-1][0], pts[-1][1]))

            g_list: list[str] = []
            for i in range(len(pts) - 1):
                a_lv, a_acc, _ = pts[i]
                b_lv, b_acc, _ = pts[i + 1]
                if a_acc == 0.0 and b_acc == 0.0:
                    continue
                if b_lv - a_lv > max_plateau_gap:
                    g_list.append(f"L{a_lv}({int(a_acc)}%)->L{b_lv}({int(b_acc)}%)")
            if g_list:
                wide_gaps.append((m, g_list))

        print(f"\n--- Task: {task} (已测 {len(models)} 个模型) ---")
        if not models:
            print("  [空白] 尚未运行任何模型。")
        else:
            print(f"  1) 断头曲线 (未归零且未达L100): {len(open_curves)} 个")
            for m, last_l, last_a in open_curves:
                print(f"     - {m}: 停在 L{last_l} ({last_a:.0f}%)")
            print(f"  2) 缺样本档位 (n < {samples_per_level}): {len(undersampled)} 个模型")
            for m, ul in undersampled:
                u_str = ", ".join(f"L{lv}(n={n})" for lv, n in ul)
                print(f"     - {m}: {u_str}")
            print(f"  3) 活跃区宽跨度 (跨度 > {max_plateau_gap}，待防坑中点抽检): {len(wide_gaps)} 个模型")
            for m, gl in wide_gaps:
                print(f"     - {m}: {', '.join(gl)}")

        report["tasks"][task] = {
            "models": len(models),
            "open_curves": open_curves,
            "undersampled": undersampled,
            "wide_gaps": wide_gaps,
        }

    # Missing models in piecewise_smooth compared to taylor_limit
    tl_models = {m for t, m in by_tm if t == "taylor_limit"}
    ps_models = {m for t, m in by_tm if t == "piecewise_smooth"}
    missing_ps = sorted(tl_models - ps_models)
    print(f"\n--- 双板块对齐检查：taylor_limit 有但 piecewise_smooth 空白 ({len(missing_ps)} 个) ---")
    for m in missing_ps:
        print(f"  - {m}")

    print("\n--- 可直接一键执行的分卡阶段 (--stage <name>) ---")
    for st_name, info in STAGE_PLANS.items():
        print(f"  * {st_name:16s} : {info['desc']}")
    print()
    return report


def topup_undersampled_levels(
    models: list[str],
    task: str,
    base_url: str,
    api_key: str,
    samples_per_level: int = 5,
    base_seed: int = 2000,
    timeout: int = 180,
    max_workers: int = 3,
    save_dir: str = "eval_results",
) -> int:
    """Fill ONLY missing seeds (n < samples_per_level) on already-evaluated levels."""
    all_recs = load_all_cache_records(save_dir)
    gen = EVAL_GENERATORS[task]
    skin = gen.supported_skins[0]
    total_filled = 0

    for model in models:
        spec = MODEL_SPECS.get(model, (model, 3072, None))
        max_tok, extra_body = spec[1], spec[2]
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        cache_file = os.path.join(save_dir, f"cache_{task}_{safe}.jsonl")

        # Find levels that already have 1..(samples_per_level-1) cached records
        lvl_seeds: dict[int, set[int]] = defaultdict(set)
        for (m, t, lv, sd), _rec in all_recs.items():
            if m == model and t == task:
                lvl_seeds[lv].add(sd)

        jobs: list[tuple[int, int, Any]] = []
        for lv in sorted(lvl_seeds.keys()):
            if len(lvl_seeds[lv]) >= samples_per_level:
                continue
            for idx in range(samples_per_level):
                sd = base_seed + lv * 100 + idx
                if sd not in lvl_seeds[lv]:
                    prob = gen.generate(DifficultyConfig(level=lv, seed=sd, skin=skin))
                    jobs.append((lv, sd, prob))

        if not jobs:
            continue
        print(f"\n>>> [Top-Up n<{samples_per_level}] {model} on {task}: {len(jobs)} missing samples", flush=True)

        def _run_one(job: tuple[int, int, Any]) -> dict[str, Any]:
            lv, sd, prob = job
            resp = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                user_prompt=prob.prompt,
                max_tokens=max_tok,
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
                "level": lv,
                "seed": sd,
                "ground_truth": prob.answer,
                "predicted": pred,
                "correct": ok,
                "elapsed_sec": resp["elapsed_sec"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "error": resp["error"],
            }

        fatal_hit = False
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                err = rec.get("error")
                if _is_fatal_error(err):
                    fatal_hit = True
                    print(f"  [ABORT] Fatal API error during top-up: {err}", flush=True)
                    continue
                if err is None or _is_timeout_error(err):
                    with open(cache_file, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_filled += 1
                    tag = "OK" if rec["correct"] else ("TIMEOUT" if _is_timeout_error(err) else "WRONG")
                    print(
                        f"  [TOP-UP {model.split('/')[-1]} | {task}] L{rec['level']:2d} seed={rec['seed']} -> "
                        f"{tag} ({rec['elapsed_sec']}s, tok={rec['completion_tokens']})",
                        flush=True,
                    )
        if fatal_hit:
            break
    return total_filled


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress zero-waste gap auditor & precision patcher.")
    parser.add_argument("--audit", action="store_true", help="Audit local cache gaps (¥0 cost) and exit.")
    parser.add_argument(
        "--stage",
        choices=list(STAGE_PLANS.keys()),
        default=None,
        help="Run a pre-built staged budget plan.",
    )
    parser.add_argument("--task", choices=list(EVAL_GENERATORS.keys()), default=None, help="Custom task.")
    parser.add_argument("--models", nargs="+", default=None, help="Custom model IDs.")
    parser.add_argument("--topup-only", action="store_true", help="Only fill n<5 partial levels, do not explore new levels.")
    parser.add_argument("--provider", choices=["siliconflow", "tokenplus"], default="siliconflow")
    parser.add_argument("--max-plateau-gap", type=int, default=12, help="Max allowed gap along active curve before midpoint check.")
    parser.add_argument("--max-fine-span", type=int, default=8)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--model-concurrency", type=int, default=2)
    parser.add_argument("--per-model-workers", type=int, default=2)
    parser.add_argument("--no-reuse-timeouts", action="store_true", help="Retry previously timed-out samples instead of reusing them.")
    parser.add_argument("--save-dir", default="eval_results")
    parser.add_argument("--refresh-reports", action="store_true", help="Regenerate global HTML + methodology reports after run.")
    args = parser.parse_args()

    # Default to audit if neither --stage nor --models is specified
    if args.audit or (args.stage is None and not args.models):
        audit_gaps(
            save_dir=args.save_dir,
            samples_per_level=args.samples,
            max_plateau_gap=args.max_plateau_gap,
        )
        return

    load_dotenv()
    if args.provider == "tokenplus":
        api_key = os.environ.get("TOKENPLUS_API_KEY", "").strip()
        base_url = os.environ.get("TOKENPLUS_BASE_URL", "https://api.tokenplus.cn/v1").strip()
    else:
        api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
        base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()

    if not api_key:
        print(f"ERROR: API key for provider '{args.provider}' is not set in .env", file=sys.stderr)
        sys.exit(2)

    reuse_timeouts = not args.no_reuse_timeouts

    if args.stage == "card4_graph_walk":
        iso_script = os.path.join(os.path.dirname(__file__), "run_isomorphic_skin_study.py")
        cmd = [
            sys.executable,
            iso_script,
            "--provider",
            args.provider,
            "--models",
            *STAGE_PLANS["card4_graph_walk"]["isomorphic_models"],
            "--timeout",
            str(args.timeout),
        ]
        print(f"\n>>> Launching Isomorphic Skin Study: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    else:
        runs: list[tuple[str, list[str]]] = []
        if args.stage:
            runs = STAGE_PLANS[args.stage]["runs"]
        elif args.models and args.task:
            runs = [(args.task, args.models)]
        else:
            print("ERROR: Specify --stage <name> or both --task and --models.", file=sys.stderr)
            sys.exit(2)

        for task, model_ids in runs:
            # Step 1: Always top-up any existing under-sampled (n<5) levels cleanly first
            filled = topup_undersampled_levels(
                models=model_ids,
                task=task,
                base_url=base_url,
                api_key=api_key,
                samples_per_level=args.samples,
                timeout=args.timeout,
                max_workers=args.per_model_workers,
                save_dir=args.save_dir,
            )
            if filled:
                print(f"  Topped up {filled} missing samples on {task}.", flush=True)

            if args.topup_only:
                continue

            # Step 2: Run full 3-stage adaptive probe + Stage-4 Plateau Midpoint Verification
            specs = [MODEL_SPECS.get(m, (m, 4096, None)) for m in model_ids]
            print(
                f"\n============================================================\n"
                f"  PATCH TASK={task} | models={len(specs)} | max_plateau_gap={args.max_plateau_gap} | "
                f"reuse_timeouts={reuse_timeouts}\n"
                f"============================================================",
                flush=True,
            )
            results = run_parallel_models_adaptive(
                model_specs=specs,
                task=task,
                base_url=base_url,
                api_key=api_key,
                samples_per_level=args.samples,
                base_seed=2000,
                timeout=args.timeout,
                model_concurrency=args.model_concurrency,
                per_model_workers=args.per_model_workers,
                max_fine_span=args.max_fine_span,
                max_plateau_gap=args.max_plateau_gap,
                coarse_only=False,
                reuse_timeouts=reuse_timeouts,
                save_dir=args.save_dir,
                verbose=True,
            )
            for r in results:
                dips = r.get("plateau_dips_found") or []
                if dips:
                    print(f"  [SUMMARY DIP ALERT] {r['model']} ({task}): {dips}", flush=True)

    if args.refresh_reports:
        turbo = os.path.join(os.path.dirname(__file__), "run_turbo_full_benchmark.py")
        meth = os.path.join(os.path.dirname(__file__), "run_methodology_analysis.py")
        subprocess.run([sys.executable, turbo, "--group", "summarize"], check=True)
        subprocess.run([sys.executable, meth], check=True)


if __name__ == "__main__":
    main()
