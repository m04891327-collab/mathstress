"""Methodology proofs, token scaling laws, and failure-mode taxonomy for MathStress."""

from __future__ import annotations

import glob
import math
import os
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any, Callable

from mathstress.adaptive import FIBONACCI_LEVELS, _is_timeout_error, _load_summary_cache


def _simulate_linear_grid(l_star: int, max_level: int = 100) -> tuple[list[int], int]:
    """Baseline 1: Naive linear scan L=1,2,... until 2 consecutive 0% levels."""
    tested: list[int] = []
    consec_zero = 0
    first_zero = max_level
    for lv in range(1, max_level + 1):
        tested.append(lv)
        if lv >= l_star:
            if consec_zero == 0:
                first_zero = lv
            consec_zero += 1
            if consec_zero >= 2:
                break
        else:
            consec_zero = 0
    return tested, first_zero


def _simulate_binary_search(l_star: int, max_level: int = 100) -> tuple[list[int], int]:
    """Baseline 2: Pure binary search over [1, max_level] assuming monotonicity."""
    lo, hi = 1, max_level
    tested: list[int] = []
    while lo < hi:
        mid = (lo + hi) // 2
        tested.append(mid)
        if mid >= l_star:
            hi = mid
        else:
            lo = mid + 1
    return tested, lo


def _simulate_mathstress_adaptive(
    l_star: int, max_fine_span: int = 8, max_level: int = 100
) -> tuple[list[int], int]:
    """MathStress 3-stage: Fibonacci coarse -> Binary narrowing -> Dense fine sweep."""
    tested_set: set[int] = set()
    last_100 = 0
    first_zero = max_level

    # Stage 1: Fibonacci coarse sweep
    for flv in FIBONACCI_LEVELS:
        tested_set.add(flv)
        if flv < l_star:
            last_100 = flv
        else:
            first_zero = flv
            break

    # Stage 2: Binary narrowing when bracket exceeds max_fine_span
    lo = max(1, last_100)
    hi = first_zero
    while hi - lo > max_fine_span:
        mid = (lo + hi) // 2
        if mid <= lo or mid >= hi:
            break
        tested_set.add(mid)
        if mid >= l_star:
            hi = mid
        else:
            lo = mid

    # Stage 3: Dense fine sweep until 2 consecutive zeros
    consec_zero = 0
    est_zero = hi
    for lv in range(lo, max_level + 1):
        tested_set.add(lv)
        if lv >= l_star:
            if consec_zero == 0:
                est_zero = lv
            consec_zero += 1
            if consec_zero >= 2:
                break
        else:
            consec_zero = 0

    return sorted(tested_set), est_zero


def _simulate_coarse_fib(l_star: int) -> tuple[list[int], int]:
    """MathStress Coarse-Only Speculative Fibonacci (--coarse-only)."""
    tested: list[int] = [1, 3, 8, 13]
    if l_star <= 3 and l_star > 1:
        tested.append(2)
    if l_star <= 8 and l_star > 3:
        tested.append(5)
    if l_star > 13:
        tested.extend([21, 34, 55, 89])
    tested = sorted(set(tested))
    est = next((lv for lv in tested if lv >= l_star), 89)
    return tested, est


def benchmark_probing_strategies(
    token_exponent: float = 1.0,
    max_fine_span: int = 8,
) -> dict[str, Any]:
    """Quantitatively compare probing strategies across Small, Mid, and Frontier regimes.

    Token cost per evaluated level L is modeled as L^token_exponent (empirically
    calibrated from actual DeepSeek-V4.1-Flash / GLM-5.3-Flash scaling traces).
    """
    regimes = {
        "small_models (L* in 2..12)": list(range(2, 13)),
        "mid_models (L* in 13..35)": list(range(13, 36)),
        "frontier_models (L* in 36..85)": list(range(36, 86)),
        "overall (L* in 2..85)": list(range(2, 86)),
    }

    strategies = {
        "linear_grid": _simulate_linear_grid,
        "binary_search": _simulate_binary_search,
        "mathstress_adaptive": lambda ls: _simulate_mathstress_adaptive(ls, max_fine_span=max_fine_span),
        "mathstress_coarse_fib": _simulate_coarse_fib,
    }

    out: dict[str, Any] = {"token_exponent": token_exponent, "regimes": {}}
    for rname, thresholds in regimes.items():
        rstats: dict[str, Any] = {}
        for sname, fn in strategies.items():
            calls_list, cost_list, err_list = [], [], []
            for ls in thresholds:
                tested, est = fn(ls)
                calls_list.append(len(tested))
                cost_list.append(sum((lv**token_exponent) for lv in tested))
                err_list.append(abs(est - ls))
            n = len(thresholds)
            rstats[sname] = {
                "avg_levels": round(sum(calls_list) / n, 2),
                "avg_token_cost": round(sum(cost_list) / n, 1),
                "mean_abs_error": round(sum(err_list) / n, 2),
            }
        # Compute savings vs linear_grid and vs binary_search
        lin_cost = max(1e-9, rstats["linear_grid"]["avg_token_cost"])
        bin_cost = max(1e-9, rstats["binary_search"]["avg_token_cost"])
        ms_cost = rstats["mathstress_adaptive"]["avg_token_cost"]
        rstats["mathstress_savings_vs_linear_pct"] = round((1.0 - ms_cost / lin_cost) * 100.0, 1)
        rstats["mathstress_savings_vs_binary_pct"] = round((1.0 - ms_cost / bin_cost) * 100.0, 1)
        out["regimes"][rname] = rstats
    return out


def fit_token_scaling_law(records: list[dict[str, Any]]) -> dict[str, float]:
    """Fit power-law T(L) = c * L^alpha via log-log OLS on error-free records."""
    by_lvl: dict[int, list[int]] = defaultdict(list)
    for r in records:
        if r.get("error") is None and r.get("completion_tokens", 0) > 0:
            by_lvl[int(r["level"])].append(int(r["completion_tokens"]))

    pts = [(math.log(lv), math.log(sum(toks) / len(toks))) for lv, toks in sorted(by_lvl.items()) if lv >= 1]
    if len(pts) < 3:
        return {"alpha": 1.0, "c": 0.0, "r2": 0.0, "n_levels": len(pts)}

    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    syy = sum((y - my) ** 2 for _, y in pts)
    if sxx == 0 or syy == 0:
        return {"alpha": 0.0, "c": math.exp(my), "r2": 0.0, "n_levels": n}

    alpha = sxy / sxx
    intercept = my - alpha * mx
    r2 = (sxy**2) / (sxx * syy)
    return {
        "alpha": round(alpha, 3),
        "c": round(math.exp(intercept), 1),
        "r2": round(r2, 4),
        "n_levels": n,
    }


def _hit_token_cap(tokens: int) -> bool:
    """Detect whether completion_tokens hit standard max_tokens ceilings."""
    for cap in (1024, 1536, 2048, 3072, 4096):
        if cap - 12 <= tokens <= cap + 4:
            return True
    return False


def classify_failure(rec: dict[str, Any]) -> str:
    """Classify a single problem record into a mutually exclusive outcome category."""
    err = rec.get("error")
    if err is not None:
        return "timeout" if _is_timeout_error(err) else "other_error"
    if rec.get("correct"):
        return "correct"
    tok = int(rec.get("completion_tokens", 0))
    if _hit_token_cap(tok):
        return "token_truncation"
    pred = (rec.get("predicted") or "").strip()
    if not pred:
        return "format_miss"
    # Genuine math error: check for exact sign flip!
    gt = (rec.get("ground_truth") or "").strip()
    try:
        if Fraction(pred) == -Fraction(gt) and Fraction(gt) != 0:
            return "sign_flip_error"
    except Exception:
        pass
    return "math_error"


def load_all_dedup_records(save_dir: str = "eval_results") -> list[dict[str, Any]]:
    """Load deduplicated records (error-free + genuine timeouts) across all caches."""
    all_recs: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(save_dir, "*cache*.jsonl"))):
        for key, rec in _load_summary_cache(path).items():
            if key in all_recs and all_recs[key].get("error") is None and rec.get("error") is not None:
                continue
            all_recs[key] = rec
    return list(all_recs.values())


def analyze_failure_modes(
    records: list[dict[str, Any]],
    cohort_fn: Callable[[str], str],
) -> dict[str, Any]:
    """Aggregate failure-mode breakdown globally and by model cohort."""
    global_counts: Counter[str] = Counter()
    by_cohort: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in records:
        cat = classify_failure(rec)
        if cat == "other_error":
            continue
        global_counts[cat] += 1
        cohort = cohort_fn(rec["model"])
        by_cohort[cohort][cat] += 1

    fail_cats = ("math_error", "sign_flip_error", "token_truncation", "format_miss", "timeout")

    def _summarize_counter(c: Counter[str]) -> dict[str, Any]:
        total = sum(c.values())
        correct = c["correct"]
        total_fail = sum(c[k] for k in fail_cats)
        pct_of_fail = {
            k: round(c[k] / max(1, total_fail) * 100.0, 1) for k in fail_cats
        }
        return {
            "total": total,
            "correct": correct,
            "accuracy_pct": round(correct / max(1, total) * 100.0, 1),
            "total_failures": total_fail,
            "counts": {k: c[k] for k in fail_cats},
            "pct_of_failures": pct_of_fail,
        }

    return {
        "overall": _summarize_counter(global_counts),
        "cohorts": {k: _summarize_counter(v) for k, v in sorted(by_cohort.items())},
    }


def render_cost_savings_svg(probing_stats: dict[str, Any]) -> str:
    """Render grouped bar chart comparing token cost across probing strategies."""
    regime_keys = [
        ("small_models (L* in 2..12)", "小模型 (L* 2–12)"),
        ("mid_models (L* in 13..35)", "中参数 (L* 13–35)"),
        ("frontier_models (L* in 36..85)", "旗舰 (L* 36–85)"),
        ("overall (L* in 2..85)", "全局平均"),
    ]
    strats = [
        ("linear_grid", "传统线性全扫", "#94a3b8"),
        ("binary_search", "纯二分搜索", "#f59e0b"),
        ("mathstress_adaptive", "MathStress 三段式", "#4f46e5"),
        ("mathstress_coarse_fib", "MathStress 纯斐波那契", "#10b981"),
    ]
    W, H = 760, 340
    pad_l, pad_r, pad_t, pad_b = 62, 24, 52, 68
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    max_cost = max(
        probing_stats["regimes"][rk][sk]["avg_token_cost"]
        for rk, _ in regime_keys
        for sk, _, _ in strats
    )
    max_y = max(10.0, max_cost * 1.15)
    map_y = lambda v: pad_t + ph - (v / max_y) * ph

    bars, labels = [], []
    group_w = pw / len(regime_keys)
    bar_w = (group_w * 0.72) / len(strats)

    for gi, (rk, rlabel) in enumerate(regime_keys):
        gx = pad_l + gi * group_w + group_w * 0.14
        labels.append(
            f'<text x="{pad_l + (gi + 0.5) * group_w:.1f}" y="{H - pad_b + 20}" '
            f'font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">{rlabel}</text>'
        )
        for si, (sk, _, color) in enumerate(strats):
            val = probing_stats["regimes"][rk][sk]["avg_token_cost"]
            x = gx + si * bar_w
            y = map_y(val)
            bh = max(2.0, (pad_t + ph) - y)
            bars.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 3:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>'
                f'<text x="{x + (bar_w - 3)/2:.1f}" y="{y - 4:.1f}" font-size="9.5" fill="#475569" text-anchor="middle">{val:.0f}</text>'
            )

    legend = []
    for si, (_, slabel, color) in enumerate(strats):
        lx = pad_l + si * 170
        ly = H - 16
        legend.append(
            f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="{ly}" font-size="11" fill="#1e293b">{slabel}</text>'
        )

    alpha = probing_stats["token_exponent"]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'style="width:100%;height:auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;">'
        f'<text x="{W/2:.1f}" y="26" font-size="14" font-weight="700" fill="#0f172a" text-anchor="middle">'
        f'不同相变探测策略的加权 Token 成本对比（越低越省钱，实证幂律 α={alpha}）</text>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H - pad_b}" stroke="#94a3b8"/>'
        f'<line x1="{pad_l}" y1="{H - pad_b}" x2="{W - pad_r}" y2="{H - pad_b}" stroke="#94a3b8"/>'
        + "".join(bars)
        + "".join(labels)
        + "".join(legend)
        + "</svg>"
    )


def render_failure_modes_svg(failure_stats: dict[str, Any]) -> str:
    """Render 100% stacked horizontal bar chart of failure-mode shifts across cohorts."""
    cohorts = list(failure_stats["cohorts"].items())
    if not cohorts:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='680' height='120'></svg>"

    cats = [
        ("math_error", "纯数学/算术错", "#ef4444"),
        ("sign_flip_error", "纯符号反号错", "#f97316"),
        ("token_truncation", "输出上限截断", "#eab308"),
        ("format_miss", "格式提取缺失", "#a855f7"),
        ("timeout", "延迟超时墙", "#3b82f6"),
    ]
    W = 760
    row_h = 44
    pad_l, pad_r, pad_t, pad_b = 185, 28, 48, 44
    H = pad_t + len(cohorts) * row_h + pad_b
    pw = W - pad_l - pad_r

    rows = []
    for idx, (cname, stats) in enumerate(cohorts):
        y = pad_t + idx * row_h
        rows.append(
            f'<text x="{pad_l - 10}" y="{y + 18}" font-size="12" font-weight="600" fill="#1e293b" text-anchor="end">'
            f'{cname} (n={stats["total_failures"]})</text>'
        )
        cur_x = float(pad_l)
        for ck, _, color in cats:
            pct = stats["pct_of_failures"][ck]
            if pct <= 0:
                continue
            bw = (pct / 100.0) * pw
            rows.append(
                f'<rect x="{cur_x:.1f}" y="{y + 3}" width="{bw:.1f}" height="24" fill="{color}" stroke="#fff" stroke-width="1"/>'
            )
            if pct >= 9.0:
                rows.append(
                    f'<text x="{cur_x + bw/2:.1f}" y="{y + 19}" font-size="10.5" font-weight="700" fill="#fff" text-anchor="middle">{pct:.0f}%</text>'
                )
            cur_x += bw

    legend = []
    for ci, (_, clabel, color) in enumerate(cats):
        lx = pad_l - 120 + ci * 136
        ly = H - 14
        legend.append(
            f'<rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="{ly}" font-size="11" fill="#1e293b">{clabel}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'style="width:100%;height:auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;">'
        f'<text x="{W/2:.1f}" y="26" font-size="14" font-weight="700" fill="#0f172a" text-anchor="middle">'
        f'不同梯队模型的失败根因占比迁移（Failure-Mode Shift）</text>'
        + "".join(rows)
        + "".join(legend)
        + "</svg>"
    )
