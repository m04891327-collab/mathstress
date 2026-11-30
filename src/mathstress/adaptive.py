"""Adaptive Coarse-to-Fine Fibonacci + Binary-Narrowing Phase-Transition Probing."""

from __future__ import annotations

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from mathstress.core import DifficultyConfig
from mathstress.evaluator import (
    EVAL_GENERATORS,
    call_openai_compatible,
    extract_final_answer,
)

FIBONACCI_LEVELS: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)
_FATAL_HTTP_CODES = (
    "HTTP 401",
    "HTTP 402",
    "HTTP 403",
    "HTTP 404",
    "HTTP 500",
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
)


def _is_fatal_error(err: str | None) -> bool:
    if not err:
        return False
    low = err.lower()
    if any(code in err for code in _FATAL_HTTP_CODES):
        return True
    return ("insufficient" in low and "balance" in low) or ("余额不足" in err)


def _is_timeout_error(err: str | None) -> bool:
    if not err:
        return False
    low = err.lower()
    return "timed out" in low or "timeout" in low


def _dynamic_timeout(level: int, base_timeout: int) -> int:
    """Honor the user-specified per-request budget at every difficulty level.

    Shrinking the timeout on low levels (the previous 60s cap) caused false 0%
    collapses when five concurrent calls queued behind a cold provider.  The
    CLI ``--timeout`` value is the contract, so return it unchanged.
    """
    return base_timeout


def _load_valid_cache(cache_path: str) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    """Load only error-free completed records so network/SSL blips are retried cleanly."""
    cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    if not os.path.exists(cache_path):
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is not None:
                    continue  # Never poison cache with transient SSL/timeout/429 errors
                key = (rec["model"], rec["task"], int(rec["level"]), int(rec["seed"]))
                cache[key] = rec
            except Exception:
                continue
    return cache


def _load_summary_cache(cache_path: str) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    """Load both error-free records and genuine timeout records (excluding SSL/429/402/403)."""
    cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    if not os.path.exists(cache_path):
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                err = rec.get("error")
                if err is not None and not _is_timeout_error(err):
                    continue  # Skip SSL disconnects, HTTP 402/403/429
                key = (rec["model"], rec["task"], int(rec["level"]), int(rec["seed"]))
                # Prefer error-free record over a previous timeout record for the same key
                if key in cache and cache[key].get("error") is None and err is not None:
                    continue
                cache[key] = rec
            except Exception:
                continue
    return cache


def run_adaptive_probe(
    model: str,
    task: str,
    base_url: str,
    api_key: str,
    samples_per_level: int = 5,
    base_seed: int = 2000,
    max_tokens: int = 3072,
    timeout: int = 150,
    max_workers: int = 3,
    max_fine_span: int = 8,
    max_plateau_gap: int | None = None,
    coarse_only: bool = False,
    speculative_waves: bool = True,
    reuse_timeouts: bool = False,
    extra_body: dict[str, Any] | None = None,
    cache_path: str | None = None,
    extra_cache_paths: list[str] | None = None,
    eval_fn: Callable[[int, int, Any], dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Adaptive Fibonacci + Binary-Narrowing + Dense + Plateau-Verification Probing.

    Algorithm:
      1. Coarse Sweep along Fibonacci levels (1, 2, 3, 5, 8, 13, 21, 34, 55, 89).
         Stop on first 0% level (or fatal auth/balance error).
      2. Binary Narrowing: if the bracket [last_100, first_zero] exceeds `max_fine_span`,
         binary-search midpoints to tighten the bracket to <= `max_fine_span`, saving
         up to 70% API calls on frontier models.
      3. Dense Fine Sweep: scan every integer level inside the tightened phase-transition
         window (reusing cached results) until TWO consecutive 0% levels occur.
      4. Plateau Midpoint Verification (optional, enabled when `max_plateau_gap` is set):
         checks any wide gap (> `max_plateau_gap`) along the active (non-zero) curve so
         hidden local dips between distant Fibonacci nodes (e.g. L55 -> L89) are caught
         and locally zoomed in on.
    """
    if task not in EVAL_GENERATORS:
        raise ValueError(f"Unknown task: {task}")
    gen = EVAL_GENERATORS[task]
    skin = gen.supported_skins[0]

    cache_loader = _load_summary_cache if reuse_timeouts else _load_valid_cache
    cache_lock = threading.Lock()
    cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for extra in extra_cache_paths or []:
        for k, rec in cache_loader(extra).items():
            if k in cache and cache[k].get("error") is None and rec.get("error") is not None:
                continue
            cache[k] = rec
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        for k, rec in cache_loader(cache_path).items():
            if k in cache and cache[k].get("error") is None and rec.get("error") is not None:
                continue
            cache[k] = rec

    level_results: dict[int, dict[str, Any]] = {}
    fatal_aborted = False
    fatal_error: str | None = None

    def _eval_level(lvl: int) -> dict[str, Any]:
        nonlocal fatal_aborted, fatal_error
        if lvl in level_results:
            return level_results[lvl]

        jobs: list[tuple[int, int, Any]] = []
        cached_recs: list[dict[str, Any]] = []
        for idx in range(samples_per_level):
            seed = base_seed + lvl * 100 + idx
            key = (model, task, lvl, seed)
            if key in cache:
                cached_recs.append(cache[key])
            else:
                prob = gen.generate(DifficultyConfig(level=lvl, seed=seed, skin=skin))
                jobs.append((lvl, seed, prob))

        new_recs: list[dict[str, Any]] = []
        if jobs:
            def _run_one(job: tuple[int, int, Any]) -> dict[str, Any]:
                lv, sd, prob = job
                if eval_fn is not None:
                    return eval_fn(lv, sd, prob)
                resp = call_openai_compatible(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    user_prompt=prob.prompt,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    timeout=_dynamic_timeout(lv, timeout),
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

            workers = max(1, min(max_workers, len(jobs)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futs):
                    rec = fut.result()
                    new_recs.append(rec)
                    # Persist error-free responses AND genuine timeout records (never SSL/429/402/403)
                    err = rec.get("error")
                    if err is None or _is_timeout_error(err):
                        with cache_lock:
                            if cache_path:
                                with open(cache_path, "a", encoding="utf-8") as cf:
                                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            if err is None:
                                cache[(model, task, int(rec["level"]), int(rec["seed"]))] = rec

        recs = sorted(cached_recs + new_recs, key=lambda r: r["seed"])
        n = max(1, len(recs))
        correct = sum(1 for r in recs if r["correct"])
        errors = sum(1 for r in recs if r.get("error") is not None)
        fatal_recs = [r for r in recs if _is_fatal_error(r.get("error"))]
        fatal_cnt = len(fatal_recs)
        if fatal_cnt:
            fatal_error = fatal_recs[0].get("error")
        if fatal_cnt == len(recs) and len(recs) > 0:
            fatal_aborted = True

        acc = round(correct / n * 100.0, 1)
        avg_lat = round(sum(r.get("elapsed_sec", 0.0) for r in recs) / n, 2)
        avg_tok = round(sum(r.get("completion_tokens", 0) for r in recs) / n, 1)

        summary = {
            "level": lvl,
            "samples": len(recs),
            "correct": correct,
            "accuracy": acc,
            "avg_elapsed_sec": avg_lat,
            "avg_completion_tokens": avg_tok,
            "errors": errors,
            "cached": len(cached_recs),
        }
        level_results[lvl] = summary
        if verbose:
            print(
                f"  [{model.split('/')[-1]} | {task}] L{lvl:2d} -> "
                f"{correct}/{len(recs)} ({acc:5.1f}%) | {avg_lat:5.1f}s | tok={avg_tok:6.1f} | err={errors}",
                flush=True,
            )
        return summary

    # --- Stage 1: Fibonacci Coarse Sweep (sequential or fast speculative waves) ---
    if verbose:
        mode_tag = "Coarse-Only Fibonacci" if coarse_only else "1/3 Coarse Fibonacci"
        print(f"\n>>> [{mode_tag}] {model} on {task}", flush=True)
    last_100: int | None = None
    last_nonzero: int | None = None
    first_zero: int | None = None

    if coarse_only and speculative_waves:
        # Speculative Wave 1: probe [1, 3, 8, 13] in parallel -> ~4x faster wall-clock!
        wave1 = (1, 3, 8, 13)
        with ThreadPoolExecutor(max_workers=len(wave1)) as wpool:
            w1_res = {lv: fut.result() for lv, fut in [(lv, wpool.submit(_eval_level, lv)) for lv in wave1]}

        if not fatal_aborted:
            extra_to_run: list[int] = []
            if w1_res[1]["accuracy"] > 0.0 and w1_res[3]["accuracy"] == 0.0:
                extra_to_run.append(2)
            if w1_res[3]["accuracy"] > 0.0 and w1_res[8]["accuracy"] == 0.0:
                extra_to_run.append(5)
            if extra_to_run:
                with ThreadPoolExecutor(max_workers=len(extra_to_run)) as epool:
                    list(epool.map(_eval_level, extra_to_run))

            if w1_res[13]["accuracy"] > 0.0 and not fatal_aborted:
                wave2 = (21, 34, 55, 89)
                with ThreadPoolExecutor(max_workers=len(wave2)) as wpool2:
                    list(wpool2.map(_eval_level, wave2))

        for flvl in FIBONACCI_LEVELS:
            if flvl not in level_results:
                continue
            res = level_results[flvl]
            if res["accuracy"] == 100.0:
                last_100 = flvl
                last_nonzero = flvl
            elif res["accuracy"] > 0.0:
                last_nonzero = flvl
            elif first_zero is None:
                first_zero = flvl
    else:
        for flvl in FIBONACCI_LEVELS:
            res = _eval_level(flvl)
            if fatal_aborted:
                if verbose:
                    print(
                        f"  [ABORT] {model} stopped by fatal API error (HTTP 401/402/403/404 or insufficient balance): "
                        f"{fatal_error}; skipping.",
                        flush=True,
                    )
                break
            if res["accuracy"] == 100.0:
                last_100 = flvl
                last_nonzero = flvl
            elif res["accuracy"] > 0.0:
                last_nonzero = flvl
            else:
                first_zero = flvl
                break

    # --- Stage 2 & 3: Binary Narrowing + Fine Dense Sweep (skipped when coarse_only=True) ---
    if not coarse_only and not fatal_aborted and last_nonzero is not None:
        lo = last_100 if last_100 is not None else 1
        hi = first_zero if first_zero is not None else 100

        if hi - lo > max_fine_span:
            if verbose:
                print(
                    f">>> [2/3 Binary Narrowing] {model} bracket [L{lo}, L{hi}] (span={hi-lo} > {max_fine_span})",
                    flush=True,
                )
            while hi - lo > max_fine_span:
                mid = (lo + hi) // 2
                if mid <= lo or mid >= hi:
                    break
                res = _eval_level(mid)
                if fatal_aborted:
                    break
                if res["accuracy"] == 0.0:
                    hi = mid
                else:
                    lo = mid
                    if res["accuracy"] == 100.0:
                        last_100 = max(last_100 or 0, mid)

        # --- Stage 3: Dense Fine Sweep inside tightened window until 2 consecutive 0% ---
        if not fatal_aborted:
            if verbose:
                print(f">>> [3/3 Fine Dense Sweep] {model} on {task} starting from L{lo}", flush=True)
            consec_zero = 0
            for lvl in range(lo, 101):
                res = _eval_level(lvl)
                if fatal_aborted:
                    break
                if res["accuracy"] == 0.0:
                    consec_zero += 1
                    if consec_zero >= 2:
                        break
                else:
                    consec_zero = 0
                    last_nonzero = lvl
                    if res["accuracy"] == 100.0:
                        last_100 = max(last_100 or 0, lvl)

    # --- Stage 4: Plateau Midpoint Verification (Anti-Dip Guard) ---
    plateau_dips_found: list[dict[str, Any]] = []
    if (
        not coarse_only
        and not fatal_aborted
        and max_plateau_gap is not None
        and max_plateau_gap >= 2
    ):
        dip_target_gap = max(2, min(max_plateau_gap, max(2, max_fine_span // 2)))
        if verbose:
            print(
                f">>> [4/4 Plateau Midpoint Verification] {model} on {task} "
                f"(max_plateau_gap={max_plateau_gap}, dip_zoom_gap={dip_target_gap})",
                flush=True,
            )
        while not fatal_aborted:
            sorted_lvls = sorted(level_results.keys())
            candidate: tuple[int, int, bool] | None = None
            for idx in range(len(sorted_lvls) - 1):
                a, b = sorted_lvls[idx], sorted_lvls[idx + 1]
                acc_a = level_results[a]["accuracy"]
                acc_b = level_results[b]["accuracy"]
                # Skip dead tails where both endpoints are already 0%
                if acc_a == 0.0 and acc_b == 0.0:
                    continue
                is_transition_gap = (0.0 < acc_a < 100.0) or (0.0 < acc_b < 100.0) or (
                    acc_a == 100.0 and acc_b == 0.0
                )
                threshold = dip_target_gap if is_transition_gap else max_plateau_gap
                if b - a > threshold:
                    candidate = (a, b, is_transition_gap)
                    break
            if candidate is None:
                break
            a, b, _ = candidate
            mid = (a + b) // 2
            if mid <= a or mid >= b or mid in level_results:
                break
            res = _eval_level(mid)
            if fatal_aborted:
                break
            if res["accuracy"] < 100.0 and level_results[a]["accuracy"] == 100.0 and level_results[b]["accuracy"] == 100.0:
                plateau_dips_found.append(
                    {
                        "level": mid,
                        "accuracy": res["accuracy"],
                        "bracket": [a, b],
                    }
                )
                if verbose:
                    print(
                        f"  [DIP CAUGHT] {model.split('/')[-1]} | {task}: "
                        f"L{mid}={res['accuracy']:.1f}% inside 100% bracket [L{a}, L{b}] — zooming in!",
                        flush=True,
                    )

    ordered = [level_results[lv] for lv in sorted(level_results.keys())]
    return {
        "model": model,
        "task": task,
        "levels": ordered,
        "last_100_level": last_100,
        "collapse_level": next((d["level"] for d in ordered if d["accuracy"] == 0.0), None),
        "plateau_dips_found": plateau_dips_found,
        "fatal_aborted": fatal_aborted,
        "fatal_error": fatal_error,
    }


def _seed_cache_from_legacy(
    cache_path: str,
    legacy_cache_path: str,
    model: str,
    task: str,
) -> int:
    """Copy valid legacy records for one (model, task) into its dedicated cache file.

    Records reused from the legacy shared cache were previously never persisted to the
    per-model cache, so a model whose whole sweep was already cached ended up with no
    ``cache_<task>_<model>.jsonl`` file at all.  Seeding keeps each model's cache file
    self-contained while remaining idempotent (existing keys are never appended twice).
    """
    if not os.path.exists(legacy_cache_path):
        return 0
    existing = _load_valid_cache(cache_path)
    legacy = _load_valid_cache(legacy_cache_path)
    missing = {
        key: rec
        for key, rec in legacy.items()
        if key[0] == model and key[1] == task and key not in existing
    }
    if not missing:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as f:
        for key in sorted(missing):
            f.write(json.dumps(missing[key], ensure_ascii=False) + "\n")
    return len(missing)


def run_parallel_models_adaptive(
    model_specs: list[tuple[str, int]] | list[tuple[str, int, dict[str, Any] | None]],
    task: str,
    base_url: str,
    api_key: str,
    samples_per_level: int = 5,
    base_seed: int = 2000,
    timeout: int = 150,
    model_concurrency: int = 3,
    per_model_workers: int = 2,
    max_fine_span: int = 8,
    max_plateau_gap: int | None = None,
    coarse_only: bool = False,
    reuse_timeouts: bool = False,
    save_dir: str = "eval_results",
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run multiple models in parallel with isolated per-model cache files.

    Avoids opening dozens of messy terminal windows while achieving high throughput
    (total concurrency = model_concurrency * per_model_workers) without cache collisions.
    """
    os.makedirs(save_dir, exist_ok=True)
    results_map: dict[str, dict[str, Any]] = {}

    def _run_model(spec: tuple) -> tuple[str, dict[str, Any]]:
        model = spec[0]
        max_tok = spec[1]
        extra_body = spec[2] if len(spec) > 2 else None
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
        cache_file = os.path.join(save_dir, f"cache_{task}_{safe}.jsonl")
        legacy_cache = os.path.join(save_dir, f"adaptive_cache_{task}.jsonl")
        seeded = _seed_cache_from_legacy(cache_file, legacy_cache, model, task)
        if verbose and seeded:
            print(f"  [{model.split('/')[-1]} | {task}] seeded {seeded} legacy records into per-model cache", flush=True)
        res = run_adaptive_probe(
            model=model,
            task=task,
            base_url=base_url,
            api_key=api_key,
            samples_per_level=samples_per_level,
            base_seed=base_seed,
            max_tokens=max_tok,
            timeout=timeout,
            max_workers=per_model_workers,
            max_fine_span=max_fine_span,
            max_plateau_gap=max_plateau_gap,
            coarse_only=coarse_only,
            reuse_timeouts=reuse_timeouts,
            extra_body=extra_body,
            cache_path=cache_file,
            extra_cache_paths=[legacy_cache],
            verbose=verbose,
        )
        return model, res

    workers = max(1, min(model_concurrency, len(model_specs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_model, spec) for spec in model_specs]
        for fut in as_completed(futs):
            m, res = fut.result()
            results_map[m] = res

    return [results_map[spec[0]] for spec in model_specs]
