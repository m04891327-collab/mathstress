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
_FATAL_HTTP_CODES = ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")


def _is_fatal_error(err: str | None) -> bool:
    if not err:
        return False
    return any(code in err for code in _FATAL_HTTP_CODES)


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
    extra_body: dict[str, Any] | None = None,
    cache_path: str | None = None,
    extra_cache_paths: list[str] | None = None,
    eval_fn: Callable[[int, int, Any], dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Adaptive Fibonacci + Binary-Narrowing + Dense Probing on a (model, task).

    Algorithm:
      1. Coarse Sweep along Fibonacci levels (1, 2, 3, 5, 8, 13, 21, 34, 55, 89).
         Stop on first 0% level (or fatal auth/balance error).
      2. Binary Narrowing: if the bracket [last_100, first_zero] exceeds `max_fine_span`,
         binary-search midpoints to tighten the bracket to <= `max_fine_span`, saving
         up to 70% API calls on frontier models.
      3. Dense Fine Sweep: scan every integer level inside the tightened phase-transition
         window (reusing cached results) until TWO consecutive 0% levels occur.
    """
    if task not in EVAL_GENERATORS:
        raise ValueError(f"Unknown task: {task}")
    gen = EVAL_GENERATORS[task]
    skin = gen.supported_skins[0]

    cache_lock = threading.Lock()
    cache: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for extra in extra_cache_paths or []:
        cache.update(_load_valid_cache(extra))
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        cache.update(_load_valid_cache(cache_path))

    level_results: dict[int, dict[str, Any]] = {}
    fatal_aborted = False

    def _eval_level(lvl: int) -> dict[str, Any]:
        nonlocal fatal_aborted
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

            workers = max(1, min(max_workers, len(jobs)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futs):
                    rec = fut.result()
                    new_recs.append(rec)
                    # Only persist valid error-free responses to reusable cache
                    if rec.get("error") is None:
                        with cache_lock:
                            if cache_path:
                                with open(cache_path, "a", encoding="utf-8") as cf:
                                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cache[(model, task, int(rec["level"]), int(rec["seed"]))] = rec

        recs = sorted(cached_recs + new_recs, key=lambda r: r["seed"])
        n = max(1, len(recs))
        correct = sum(1 for r in recs if r["correct"])
        errors = sum(1 for r in recs if r.get("error") is not None)
        fatal_cnt = sum(1 for r in recs if _is_fatal_error(r.get("error")))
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

    # --- Stage 1: Fibonacci Coarse Sweep ---
    if verbose:
        print(f"\n>>> [1/3 Coarse Fibonacci] {model} on {task}", flush=True)
    last_100: int | None = None
    last_nonzero: int | None = None
    first_zero: int | None = None

    for flvl in FIBONACCI_LEVELS:
        res = _eval_level(flvl)
        if fatal_aborted:
            if verbose:
                print(f"  [ABORT] {model} returned fatal HTTP 401/402/403/404; skipping.", flush=True)
            break
        if res["accuracy"] == 100.0:
            last_100 = flvl
            last_nonzero = flvl
        elif res["accuracy"] > 0.0:
            last_nonzero = flvl
        else:
            first_zero = flvl
            break

    # --- Stage 2: Binary Narrowing (when bracket [lo, hi] is wide) ---
    if not fatal_aborted and last_nonzero is not None:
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

    ordered = [level_results[lv] for lv in sorted(level_results.keys())]
    return {
        "model": model,
        "task": task,
        "levels": ordered,
        "last_100_level": last_100,
        "collapse_level": next((d["level"] for d in ordered if d["accuracy"] == 0.0), None),
        "fatal_aborted": fatal_aborted,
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
