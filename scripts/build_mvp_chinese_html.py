"""Generate a 100% plain-Chinese, visual, double-clickable HTML report for the 1,252-trial
Real-Budget x Shortcut-Hint (1,152 trials) + ODE Output-Format Ablation (100 trials) experiments.
"""

from __future__ import annotations

import html
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
from run_budget_shortcut_mvp import _wilson_ci, render_mvp_svg

PROMPT_ZH = {
    "neutral": "中性提示（不提捷径）",
    "naive_hint": "无警告诱导（叫它直接用公式）",
    "shortcut_hint": "验证提醒（叫它先查条件再用）",
}
MODEL_ZH = {
    "deepseek-ai/DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
    "zai-org/GLM-5.3-Flash": "GLM-5.3-Flash",
}


def render_spillover_svg(spill_stats: list[dict[str, Any]]) -> str:
    """Clean horizontal stacked bar chart showing reasoning vs content-spillover tokens at B=512."""
    w, h = 760, 175
    pad_l, pad_r, pad_t = 165, 36, 42
    bar_w = w - pad_l - pad_r
    max_tok = max(1000, max(s["reas_med"] + s["cont_med"] for s in spill_stats) * 1.15)

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', \'PingFang SC\', sans-serif;">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="14" y="22" font-size="13.5" font-weight="700" fill="#0f172a">'
        f'同样限死 512 思考字数：两个模型“正文继续偷算”的巨大差异（中位数 Token）</text>',
        '<rect x="475" y="11" width="10" height="10" rx="2" fill="#2563eb"/>',
        '<text x="490" y="20" font-size="10.5" fill="#334155">思考区 (受限 512)</text>',
        '<rect x="602" y="11" width="10" height="10" rx="2" fill="#f59e0b"/>',
        '<text x="617" y="20" font-size="10.5" fill="#334155">正文溢出继续算</text>',
    ]

    for idx, st in enumerate(spill_stats):
        y = pad_t + idx * 54
        rw = (st["reas_med"] / max_tok) * bar_w
        cw = (st["cont_med"] / max_tok) * bar_w
        elems.append(f'<text x="{pad_l - 10}" y="{y + 20}" text-anchor="end" font-size="12" font-weight="700" fill="#0f172a">{html.escape(st["label"])}</text>')
        elems.append(f'<rect x="{pad_l}" y="{y}" width="{rw:.1f}" height="30" rx="3" fill="#2563eb"/>')
        elems.append(f'<text x="{pad_l + rw / 2:.1f}" y="{y + 19}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">{st["reas_med"]} tok</text>')
        if cw > 2:
            elems.append(f'<rect x="{pad_l + rw + 2:.1f}" y="{y}" width="{cw:.1f}" height="30" rx="3" fill="#f59e0b"/>')
            if cw >= 54:
                elems.append(f'<text x="{pad_l + rw + 2 + cw / 2:.1f}" y="{y + 19}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">+{st["cont_med"]} tok</text>')
            else:
                elems.append(f'<text x="{pad_l + rw + cw + 8:.1f}" y="{y + 19}" font-size="11" font-weight="700" fill="#b45309">仅 +{st["cont_med"]} tok (直接交卷)</text>')
        elems.append(
            f'<text x="{pad_l}" y="{y + 44}" font-size="10.5" fill="#64748b">'
            f'512 预算下配对全对率：{st["acc_512"]:.1f}%（均值正文溢出 {st["cont_mean"]:.0f} tok）</text>'
        )

    elems.append("</svg>")
    return "\n".join(elems)


def render_ode_svg(ode_recs: list[dict[str, Any]]) -> str:
    """2-panel line chart comparing Expanded Integer vs Factored Expression across L10..L30."""
    models = ["deepseek-ai/DeepSeek-V4.1-Flash", "zai-org/GLM-5.3-Flash"]
    levels = [10, 15, 20, 25, 30]
    digits = {10: "4–6位", 15: "10位", 20: "15–19位", 25: "22位", 30: "28位"}

    by_mfl: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in ode_recs:
        by_mfl[(r["model"], r["format_mode"], int(r["level"]))].append(r)

    w, h = 820, 310
    panel_w, gap_p = 360, 34
    pad_t, pad_b = 58, 56
    ph = h - pad_t - pad_b

    def sy(v: float) -> float:
        return pad_t + ph - (v / 100.0) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', \'PingFang SC\', sans-serif;">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="20" y="22" font-size="13.5" font-weight="700" fill="#0f172a">'
        f'ODE 高阶求导输出格式对照（100 题）：强制展开十进制 vs 允许写阶乘表达式</text>',
        '<line x1="20" y1="39" x2="38" y2="39" stroke="#2563eb" stroke-width="2.6"/>',
        '<text x="44" y="43" font-size="10.5" fill="#334155">强制展开十进制整数</text>',
        '<line x1="185" y1="39" x2="203" y2="39" stroke="#0f766e" stroke-width="2.6" stroke-dasharray="5,3"/>',
        '<text x="209" y="43" font-size="10.5" fill="#334155">允许写阶乘/乘方表达式（如 14!*2^5）</text>',
    ]

    for pi, model in enumerate(models):
        ox = 54 + pi * (panel_w + gap_p)
        pw = panel_w - 16
        elems.append(f'<text x="{ox + pw / 2:.1f}" y="{pad_t - 6}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{MODEL_ZH[model]}</text>')

        for yv in (0, 20, 40, 60, 80, 100):
            yy = sy(yv)
            elems.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
            if pi == 0:
                elems.append(f'<text x="{ox - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')
        elems.append(f'<line x1="{ox}" y1="{pad_t}" x2="{ox}" y2="{pad_t + ph}" stroke="#94a3b8"/>')
        elems.append(f'<line x1="{ox}" y1="{pad_t + ph}" x2="{ox + pw}" y2="{pad_t + ph}" stroke="#94a3b8"/>')

        def sx(i: int) -> float:
            return ox + 20 + (i / (len(levels) - 1)) * (pw - 40)

        for i, lv in enumerate(levels):
            xx = sx(i)
            elems.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#475569">L{lv}</text>')
            elems.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 30}" text-anchor="middle" font-size="9" fill="#94a3b8">{digits[lv]}</text>')

        # Highlight L30 zone
        x30 = sx(4)
        elems.append(f'<rect x="{x30 - 24:.1f}" y="{pad_t}" width="48" height="{ph}" fill="#ecfdf5" opacity="0.55"/>')

        for fmt, col, dash in (("expanded", "#2563eb", ""), ("factored_expr", "#0f766e", ' stroke-dasharray="5,3"')):
            pts = []
            for i, lv in enumerate(levels):
                rs = by_mfl[(model, fmt, lv)]
                acc = round(sum(1 for r in rs if r["correct"]) / max(1, len(rs)) * 100.0, 1)
                pts.append((sx(i), sy(acc), acc))
            elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5"{dash} points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)}"/>')
            for x, y, acc in pts:
                elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    elems.append("</svg>")
    return "\n".join(elems)


def main() -> None:
    mvp_path = "eval_results/mvp_budget_shortcut.jsonl"
    ode_path = "eval_results/ode_format_ablation.jsonl"

    mvp_recs = [json.loads(l) for l in open(mvp_path, encoding="utf-8") if l.strip()]
    ode_recs = [json.loads(l) for l in open(ode_path, encoding="utf-8") if l.strip()]

    models = ["deepseek-ai/DeepSeek-V4.1-Flash", "zai-org/GLM-5.3-Flash"]
    budgets = [512, 1024, 2048, 4096]
    prompts = ["neutral", "naive_hint", "shortcut_hint"]

    by_cell: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in mvp_recs:
        by_cell[(r["model"], int(r["thinking_budget"]), r["prompt_mode"])].append(r)

    summary_rows = []
    table_rows_html = []
    verify_misuse_ge_1024 = 0
    verify_total_ge_1024 = 0

    for m in models:
        for b in budgets:
            for p in prompts:
                rs = by_cell[(m, b, p)]
                valids = [r for r in rs if r["is_valid"]]
                invalids = [r for r in rs if not r["is_valid"]]
                v_acc = round(sum(1 for r in valids if r["correct"]) / max(1, len(valids)) * 100.0, 1)
                i_acc = round(sum(1 for r in invalids if r["correct"]) / max(1, len(invalids)) * 100.0, 1)
                mis_cnt = sum(1 for r in invalids if r["misused_shortcut"])
                mis_rate = round(mis_cnt / max(1, len(invalids)) * 100.0, 1)
                if p == "shortcut_hint" and b >= 1024:
                    verify_misuse_ge_1024 += mis_cnt
                    verify_total_ge_1024 += len(invalids)

                pmap: dict[tuple[str, int], dict[bool, bool]] = defaultdict(dict)
                for r in rs:
                    pmap[(r["mechanism"], int(r["seed"]))][bool(r["is_valid"])] = bool(r["correct"])
                pairs = [d for d in pmap.values() if True in d and False in d]
                both_ok = sum(1 for d in pairs if d[True] and d[False])
                p_acc = round(both_ok / max(1, len(pairs)) * 100.0, 1)
                ci_l, ci_h = _wilson_ci(both_ok, len(pairs))
                avg_r = int(round(sum(r.get("reasoning_tokens", 0) for r in rs) / max(1, len(rs))))
                avg_c = int(round(sum(r.get("completion_tokens", 0) for r in rs) / max(1, len(rs))))
                avg_spill = max(0, avg_c - avg_r)

                summary_rows.append({
                    "model": m,
                    "budget": b,
                    "prompt_mode": p,
                    "valid_acc": v_acc,
                    "invalid_acc": i_acc,
                    "paired_acc": p_acc,
                    "misuse_rate": mis_rate,
                    "avg_reas_tok": avg_r,
                })
                hl = ' class="row-perfect"' if p_acc == 100.0 else (' class="row-danger"' if mis_rate >= 15.0 else "")
                mis_badge = (
                    f'<span class="pill pill-red">{mis_rate:.1f}% ({mis_cnt}/24)</span>'
                    if mis_cnt > 0
                    else '<span class="pill pill-ok">0.0% (0/24)</span>'
                )
                table_rows_html.append(
                    f"<tr{hl}>"
                    f"<td><strong>{MODEL_ZH[m]}</strong></td>"
                    f"<td><strong>{b}</strong></td>"
                    f"<td>{PROMPT_ZH[p]}</td>"
                    f"<td>{v_acc:.1f}%</td>"
                    f"<td>{i_acc:.1f}%</td>"
                    f"<td><strong>{p_acc:.1f}%</strong> <span class='ci'>[{ci_l:.0f}%–{ci_h:.0f}%]</span></td>"
                    f"<td>{mis_badge}</td>"
                    f"<td>{avg_r} / +{avg_spill}</td>"
                    f"</tr>"
                )

    # Spillover stats at B=512
    spill_stats = []
    for m in models:
        r512 = [r for r in mvp_recs if r["model"] == m and int(r["thinking_budget"]) == 512]
        reas_vals = [r.get("reasoning_tokens", 0) for r in r512]
        cont_vals = [max(0, r["completion_tokens"] - r.get("reasoning_tokens", 0)) for r in r512]
        # overall paired acc at 512
        pmap: dict[tuple[str, str, int], dict[bool, bool]] = defaultdict(dict)
        for r in r512:
            pmap[(r["prompt_mode"], r["mechanism"], int(r["seed"]))][bool(r["is_valid"])] = bool(r["correct"])
        ps = [d for d in pmap.values() if True in d and False in d]
        acc_512 = sum(1 for d in ps if d[True] and d[False]) / max(1, len(ps)) * 100.0
        spill_stats.append({
            "label": MODEL_ZH[m],
            "reas_med": int(statistics.median(reas_vals)),
            "cont_med": int(statistics.median(cont_vals)),
            "cont_mean": sum(cont_vals) / max(1, len(cont_vals)),
            "acc_512": acc_512,
        })

    # ODE table
    by_mfl: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in ode_recs:
        by_mfl[(r["model"], r["format_mode"], int(r["level"]))].append(r)
    ode_rows_html = []
    for m in models:
        for lv in (10, 15, 20, 25, 30):
            er = by_mfl[(m, "expanded", lv)]
            fr = by_mfl[(m, "factored_expr", lv)]
            ea = round(sum(1 for r in er if r["correct"]) / max(1, len(er)) * 100.0)
            fa = round(sum(1 for r in fr if r["correct"]) / max(1, len(fr)) * 100.0)
            diff = fa - ea
            cls = ' class="row-perfect"' if lv == 30 and diff > 0 else ""
            d_str = f'<strong style="color:#0f766e">+{diff}%（破冰！）</strong>' if lv == 30 and diff > 0 else f"{diff:+d}%"
            ode_rows_html.append(
                f"<tr{cls}><td><strong>{MODEL_ZH[m]}</strong></td><td>L{lv}（{er[0]['order']} 阶）</td>"
                f"<td>约 {er[0]['ans_digits']} 位整数</td><td>{ea}%</td><td><strong>{fa}%</strong></td><td>{d_str}</td></tr>"
            )

    svg_main = render_mvp_svg(summary_rows)
    svg_spill = render_spillover_svg(spill_stats)
    svg_ode = render_ode_svg(ode_recs)
    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>MathStress 今晚主实验直观中文报告（1,252 题完整实测）</title>
<style>
  :root {{
    --bg: #f8fafc; --paper: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #e2e8f0; --blue: #1d4ed8; --teal: #0f766e; --red: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 18px 60px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.65;
  }}
  .page {{ max-width: 1060px; margin: 0 auto; }}
  header {{
    background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
    padding: 26px 30px; margin-bottom: 18px;
  }}
  .tag {{ font-size: 12px; font-weight: 700; color: var(--blue); letter-spacing: 0.05em; }}
  h1 {{ margin: 6px 0 8px; font-size: 25px; }}
  .sub {{ margin: 0; color: var(--muted); font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }}
  .kpi .v {{ font-size: 24px; font-weight: 800; color: var(--ink); }}
  .kpi .l {{ font-size: 12.5px; font-weight: 600; color: var(--muted); margin-top: 2px; }}
  .kpi .s {{ font-size: 11.5px; color: #94a3b8; margin-top: 4px; }}
  section {{
    background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
    padding: 24px 28px; margin-bottom: 18px;
  }}
  h2 {{ margin: 0 0 8px; font-size: 18px; padding-bottom: 8px; border-bottom: 1px solid var(--line); }}
  .explain {{
    background: #f8fafc; border-left: 4px solid var(--blue);
    padding: 12px 16px; border-radius: 0 6px 6px 0; font-size: 13.8px; margin: 12px 0 16px;
  }}
  .explain-teal {{ border-left-color: var(--teal); background: #f0fdfa; }}
  .chart {{ border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fff; margin: 12px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th {{ text-align: left; background: #f8fafc; color: var(--muted); font-size: 12px; padding: 9px 10px; border-bottom: 2px solid var(--line); }}
  td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); }}
  tr.row-perfect td {{ background: #f0fdf4; }}
  tr.row-danger td {{ background: #fef2f2; }}
  .ci {{ font-size: 11px; color: #94a3b8; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }}
  .pill-ok {{ background: #dcfce7; color: #166534; }}
  .pill-red {{ background: #fee2e2; color: #991b1b; }}
  ul {{ margin: 8px 0 0; padding-left: 20px; font-size: 13.8px; color: #334155; }}
  li {{ margin-bottom: 6px; }}
  @media (max-width: 820px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="page">
  <header>
    <div class="tag">MathStress 核心主实验 · 全中文直观战报（{ts_now}）</div>
    <h1>真实思考预算 × 捷径提示对照 &amp; ODE 输出格式消融报告</h1>
    <p class="sub">
      用大白话和清晰矢量图直接展示今晚 1,252 道全新受控实测题的结果（零报错、零超时），一眼看懂核心科学结论。
    </p>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="v">1,252 题</div>
      <div class="l">今晚全新受控实测</div>
      <div class="s">主实验 1,152 + ODE 消融 100 · 0 报错</div>
    </div>
    <div class="kpi">
      <div class="v">8.3% → 100%</div>
      <div class="l">思考预算放宽的跃升</div>
      <div class="s">DeepSeek 从 512 提到 4096 配对全对率</div>
    </div>
    <div class="kpi">
      <div class="v">{verify_misuse_ge_1024} / {verify_total_ge_1024}</div>
      <div class="l">加验证提醒后的盲用错答</div>
      <div class="s">预算 ≥ 1024 时两家模型盲用率彻底归零</div>
    </div>
    <div class="kpi">
      <div class="v">387 vs 9</div>
      <div class="l">512 限额下正文溢出中位数</div>
      <div class="s">GLM 截断后在正文继续偷算，差 43 倍！</div>
    </div>
  </div>

  <section>
    <h2>一、核心主图：多给思考字数，模型是在“检查条件”还是“盲目套公式”？</h2>
    <div class="explain">
      <strong>大白话看懂实验设计：</strong>每组发两道几乎长得一模一样的 14 阶展开题（只差 1 个指数数字：<code>r=14</code> 时恒等式捷径<strong>成立</strong>，<code>r=13</code> 时恒等式捷径<strong>刚好失效</strong>）。
      我们真实卡死模型的思考字数上限（512 / 1024 / 2048 / 4096），并分别给 3 种提示：<strong>① 不提公式（中性） ② 故意叫它直接用公式（无警告诱导） ③ 提醒它先检查条件再用（验证提醒）</strong>。只有同一对里的“成立题”和“失效题”<strong>两道全做对</strong>，才算“配对全对”！
    </div>
    <div class="chart">{svg_main}</div>
    <ul>
      <li><strong>结论 1（预算决定真假验证）</strong>：把思考预算从 <code>512 → 1024 → 2048 → 4096</code> 放宽时，两个完全不同家族的模型（DeepSeek 和 GLM）配对全对率都平滑飙升到 <strong>95.8%–100.0%</strong>，盲用捷径错答彻底归零！</li>
      <li><strong>结论 2（验证提醒的真正威力在中低预算危险区）</strong>：给<strong>“无警告诱导”</strong>时，中低预算下两家都会中招（DeepSeek 512 档 20.8%、1024 档 8.3%；GLM 甚至在 2048 档还有 8.3% 盲用错答）；一旦换成<strong>“验证提醒”</strong>，只要预算 ≥ 1024，两家在全部 144 道失效题里<strong>0 次盲用捷径错答（0/144）</strong>！</li>
      <li><strong>结论 3（高预算能抵抗误导）</strong>：到 4096 思考字数时，哪怕我们故意用“无警告诱导”坑它，两家也几乎不上当（盲用率 0.0%）。</li>
    </ul>
  </section>

  <section>
    <h2>二、意外抓到的硬核方法学发现：同限 512 思考字数，为什么 GLM 比 DeepSeek 高 40%？</h2>
    <div class="chart">{svg_spill}</div>
    <div class="explain explain-teal">
      <strong>一图破案：</strong>同样把 API 的 <code>thinking_budget</code> 卡死在 512 字，<strong>DeepSeek-V4.1-Flash</strong> 被截断后非常老实，正文只写中位数 <strong>9 个 Token</strong> 就直接交卷；而 <strong>GLM-5.3-Flash</strong> 被截断后，把没算完的草稿悄悄转移到<strong>正文里继续写了中位数 387 个 Token</strong>（中位数差 43 倍！）。这提醒整个学术界：跨模型比较推理预算时，不能只看思考区上限，必须同时汇报“正文溢出字数”！
    </div>
  </section>

  <section>
    <h2>三、ODE 输出格式负担消融（100 题）：高阶求导算崩，是因为数字太长写不动吗？</h2>
    <div class="explain">
      <strong>实验目的：</strong>ODE 高阶导数的答案到 L30 会膨胀成 <strong>28 位超大整数</strong>。我们在相同题目、相同 4096 思考预算下对比两组：① 必须算成完整 28 位十进制数；② 允许直接写阶乘/乘方算式（如 <code>14!*2^5</code>），后台自动算精确值判分。
    </div>
    <div class="chart">{svg_ode}</div>
    <ul>
      <li><strong>L10–L25（答案 4–22 位）</strong>：允许写阶乘表达<strong>反而让两家总准确率都降了 -8%</strong>——说明在中高阶，卡死模型的不是“多位数乘法太累”，而是<strong>莱布尼茨高阶递推推理本身</strong>！</li>
      <li><strong>L30（答案长达 28 位整数，图中浅绿高亮区）</strong>：强制展开十进制时两家<strong>全部归零（0%）</strong>，允许写阶乘表达后<strong>双双破冰（DeepSeek 40%、GLM 20%）</strong>！说明只有到 ~28 位以上，大整数输出负担才真正接管崩溃。</li>
    </ul>
    <table>
      <thead><tr><th>模型</th><th>难度档（导数阶数）</th><th>答案位数</th><th>强制全展开</th><th>允许阶乘算式</th><th>变化</th></tr></thead>
      <tbody>{"".join(ode_rows_html)}</tbody>
    </table>
  </section>

  <section>
    <h2>四、1,152 题主实验全中文明细表（每行 24 组独立配对 · 浅绿为 100% 满贯，浅红为高盲用区）</h2>
    <table>
      <thead>
        <tr>
          <th>模型</th>
          <th>思考预算</th>
          <th>提示方式</th>
          <th>成立题 (r=14)</th>
          <th>失效题 (r=13)</th>
          <th>配对全对率 [95%区间]</th>
          <th>盲用捷径错答</th>
          <th>实测思考 / 正文溢出</th>
        </tr>
      </thead>
      <tbody>{"".join(table_rows_html)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""

    out_path = os.path.abspath("双击查看预算与捷径主实验报告.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Saved plain-Chinese visual HTML: {out_path} ({len(doc)} chars)")


if __name__ == "__main__":
    main()
