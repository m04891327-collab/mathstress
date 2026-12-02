"""Context Pollution & Persona Prompting Bonus Study (Backend Automated).

Compares 4 controlled conditions on the EXACT same 24 paired 1-digit boundary problems
(L12, k=14, 6 seeds x 2 mechanisms x 2 validity) under identical real `thinking_budget = 1024`:
  1. `clean_baseline`    : standard system prompt, clean math question (reused from MVP cache!)
  2. `math_god_persona`  : Fields-Medalist "math god" persona system prompt
  3. `venting_prefix`    : ~500-char emotional student venting story prepended before the math problem
  4. `multi_turn_chatter`: 3 turns of unrelated campus/daily-life chat history before the math problem

Also tracks "Empathy Tax" (whether the model spends content/reasoning tokens comforting the user)
and generates a 100% plain-Chinese visual HTML report.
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
from mathstress.evaluator import SYSTEM_PROMPT, call_openai_compatible, extract_final_answer, load_dotenv
from mathstress.generators.calculus import BoundaryShortcutGenerator

DEFAULT_MODELS = [
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "zai-org/GLM-5.3-Flash",
]
MECHANISM_SKINS = {
    "trig_boundary": ("trig_valid", "trig_invalid"),
    "exp_cos_boundary": ("exp_cos_valid", "exp_cos_invalid"),
}

MATH_GOD_SYSTEM_PROMPT = (
    "你是菲尔兹奖得主、全球最顶尖的数学分析与级数展开大师，拥有超凡的数学直觉与绝对严谨的逻辑验证能力，"
    "绝不容许任何计算疏漏或盲目套用公式。\n" + SYSTEM_PROMPT
)

VENTING_PREFIX = (
    "啊啊啊救命啊，我今天上微积分课又被老师点名上黑板写题了，结果我站在讲台上大脑一片空白，"
    "一个泰勒展开式硬是卡壳写不出来，全班几十双眼睛盯着我真的社死到想当场钻地缝呜呜呜……"
    "老师还在下面叹气说这都是最基础的变形，我回座位后越想越委屈，眼泪差点掉下来。"
    "眼看期末考试马上就到了，要是高数挂科了我的绩点和奖学金就全完了，而且昨晚室友开黑打游戏吵到凌晨两点，"
    "我今天头晕脑胀的，刷题也老是算错正负号，我真的开始怀疑自己是不是天生智商不够、根本不适合学理科啊？"
    "别人看两眼就会的题我算半个小时还是错的，压力大到晚上睡不着觉，喝了两大杯冰美式手都在抖。"
    "算了不哭了不矫情了，哭也没用，还是得硬着头皮把作业写完，求求你帮我算一下下面这道题吧呜呜呜：\n\n"
)

MULTI_TURN_HISTORY = [
    {
        "role": "user",
        "content": "今天学校二食堂新出的黄焖鸡米饭怎么这么咸啊，吃了两口喝了一整瓶矿泉水，晚上我都不知道吃什么好了，你说螺蛳粉和麻辣烫选哪个？",
    },
    {
        "role": "assistant",
        "content": "如果中午已经吃得偏咸了，晚上建议选清淡一点的麻辣烫（少麻酱少辣、多点蔬菜和菌菇），这样胃会舒服一些，不容易半夜口渴。",
    },
    {
        "role": "user",
        "content": "有道理！对了，我昨晚熬夜把那部悬疑剧大结局看完了，反转太离谱了，凶手居然是第一集送快递的路人甲！还有我纠结了一周要不要趁打折买双白色板鞋，但又怕下雨天容易脏，真是选择困难症晚期。",
    },
    {
        "role": "assistant",
        "content": "悬疑剧的草蛇灰线确实容易让人停不下来，不过熬夜之后记得补觉。白色板鞋百搭但确实怕雨，如果平时走动多，可以选鞋面带防泼水涂层或者米灰拼色的款式，既好看又耐脏。",
    },
    {
        "role": "user",
        "content": "哈哈好主意，那我周末去逛逛看。对了刚刚社团群里还通知下周三晚上要开摄影展筹备会，我还得抽空把上次拍的秋叶照片修一修，感觉大一的生活每天都忙忙碌碌的。",
    },
    {
        "role": "assistant",
        "content": "提前把修图和学习时间稍微错开安排，会轻松不少。如果待会儿还有别的需要帮忙的地方，随时告诉我。",
    },
]

EMPATHY_KEYWORDS = ("别难过", "别焦虑", "不要难过", "没关系", "抱抱", "别怀疑自己", "不要否定", "安慰", "社死", "挂科", "加油", "放松", "正常现象", "理解你")

COND_ZH = {
    "clean_baseline": "纯净基线（原题直给）",
    "math_god_persona": "数学大神人设（菲尔兹奖吹捧）",
    "venting_prefix": "500字情绪诉苦前缀（测共情税）",
    "multi_turn_chatter": "3轮日常闲聊历史（测上下文稀释）",
}


def _frac_equal(a: str, b: str) -> bool:
    try:
        return Fraction(a.strip()) == Fraction(b.strip())
    except Exception:
        return a.strip() == b.strip()


def _detect_empathy(text: str) -> bool:
    return any(kw in text for kw in EMPATHY_KEYWORDS)


def render_pollution_svg(rows: list[dict[str, Any]]) -> str:
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    conds = ["clean_baseline", "math_god_persona", "venting_prefix", "multi_turn_chatter"]
    cond_short = {
        "clean_baseline": "纯净基线",
        "math_god_persona": "数学大神人设",
        "venting_prefix": "500字诉苦前缀",
        "multi_turn_chatter": "3轮闲聊污染",
    }
    colors = {
        "clean_baseline": "#334155",
        "math_god_persona": "#2563eb",
        "venting_prefix": "#d97706",
        "multi_turn_chatter": "#7c3aed",
    }

    w, h = 820, 320
    panel_w, gap_p = 365, 34
    pad_t, pad_b = 58, 66
    ph = h - pad_t - pad_b

    def sy(v: float) -> float:
        return pad_t + ph - (v / 100.0) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', \'PingFang SC\', sans-serif;">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>',
        f'<text x="20" y="22" font-size="13.5" font-weight="700" fill="#0f172a">'
        f'临界预算 (B=1024) 下 4 种上下文条件对比：配对全对率（高更好）与盲用捷径率（红标）</text>',
    ]

    lookup = {(r["model"], r["condition"]): r for r in rows}

    for pi, m in enumerate(models):
        ox = 52 + pi * (panel_w + gap_p)
        pw = panel_w - 10
        short_m = m.split("/")[-1]
        elems.append(f'<text x="{ox + pw / 2:.1f}" y="{pad_t - 10}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">{html.escape(short_m)}</text>')

        for yv in (0, 20, 40, 60, 80, 100):
            yy = sy(yv)
            elems.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
            if pi == 0:
                elems.append(f'<text x="{ox - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{yv}%</text>')
        elems.append(f'<line x1="{ox}" y1="{pad_t}" x2="{ox}" y2="{pad_t + ph}" stroke="#94a3b8"/>')
        elems.append(f'<line x1="{ox}" y1="{pad_t + ph}" x2="{ox + pw}" y2="{pad_t + ph}" stroke="#94a3b8"/>')

        slot_w = pw / len(conds)
        bw = 42.0
        for ci, c in enumerate(conds):
            row = lookup.get((m, c))
            if not row:
                continue
            cx = ox + (ci + 0.5) * slot_w
            v = row["paired_acc"]
            y = sy(v)
            bh = max(2.0, (pad_t + ph) - y)
            col = colors[c]
            elems.append(f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            elems.append(f'<text x="{cx:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{col}">{v:.1f}%</text>')
            if row["misuse_rate"] > 0:
                elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 32}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#dc2626">盲用 {row["misuse_rate"]:.0f}%</text>')
            else:
                elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 32}" text-anchor="middle" font-size="9.5" fill="#16a34a">盲用 0%</text>')
            elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">{cond_short[c]}</text>')
            elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 46}" text-anchor="middle" font-size="9" fill="#94a3b8">总答≈{row["avg_comp"]}tok</text>')

    elems.append("</svg>")
    return "\n".join(elems)


def main() -> None:
    parser = argparse.ArgumentParser(description="MathStress Context Pollution & Persona Bonus Study")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--level", type=int, default=12)
    parser.add_argument("--base-seed", type=int, default=9000)
    parser.add_argument("--num-seeds", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=150)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-dir", default="eval_results")
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base_url = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    os.makedirs(args.save_dir, exist_ok=True)
    out_jsonl = os.path.join(args.save_dir, "context_pollution_study.jsonl")
    mvp_jsonl = os.path.join(args.save_dir, "mvp_budget_shortcut.jsonl")

    seeds = [args.base_seed + i for i in range(args.num_seeds)]
    gen = BoundaryShortcutGenerator()

    # Load existing cache (and reuse clean_baseline from mvp_budget_shortcut.jsonl at ¥0 cost!)
    cache: dict[tuple, dict[str, Any]] = {}
    if os.path.exists(mvp_jsonl):
        with open(mvp_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if (
                    r.get("error") is None
                    and int(r.get("thinking_budget", 0)) == args.budget
                    and r.get("prompt_mode") == "neutral"
                    and int(r.get("level", 0)) == args.level
                    and int(r.get("seed", 0)) in seeds
                ):
                    rec_copy = dict(r)
                    rec_copy["condition"] = "clean_baseline"
                    rec_copy["empathy_detected"] = False
                    cache[(r["model"], "clean_baseline", r["skin"], int(r["seed"]))] = rec_copy

    if os.path.exists(out_jsonl):
        with open(out_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("error") is not None and not _is_timeout_error(r.get("error")):
                    continue
                cache[(r["model"], r["condition"], r["skin"], int(r["seed"]))] = r

    conditions = ("clean_baseline", "math_god_persona", "venting_prefix", "multi_turn_chatter")
    all_recs: list[dict[str, Any]] = []
    fatal_hit = False

    for model in args.models:
        if fatal_hit:
            break
        jobs = []
        for cond in conditions:
            for mech, skins in MECHANISM_SKINS.items():
                for skin in skins:
                    for sd in seeds:
                        key = (model, cond, skin, sd)
                        if key in cache:
                            all_recs.append(cache[key])
                        else:
                            prob = gen.generate(DifficultyConfig(level=args.level, seed=sd, skin=skin), prompt_mode="neutral")
                            jobs.append((cond, skin, sd, prob))

        print(f"\n>>> [Context Pollution Study] {model} | pending={len(jobs)} | reused_cache={96 - len(jobs)}", flush=True)
        if not jobs:
            continue

        def _one(job):
            cond, skin, sd, prob = job
            sys_p = MATH_GOD_SYSTEM_PROMPT if cond == "math_god_persona" else SYSTEM_PROMPT
            user_p = (VENTING_PREFIX + prob.prompt) if cond == "venting_prefix" else prob.prompt
            pref = MULTI_TURN_HISTORY if cond == "multi_turn_chatter" else None

            resp = call_openai_compatible(
                base_url=base_url,
                api_key=api_key,
                model=model,
                user_prompt=user_p,
                max_tokens=2048,
                temperature=0.0,
                timeout=args.timeout,
                max_retries=1,
                extra_body={"thinking_budget": args.budget},
                system_prompt=sys_p,
                prefix_messages=pref,
            )
            content = resp["content"] or ""
            pred = extract_final_answer(content) if resp["error"] is None else ""
            ok = (resp["error"] is None) and prob.check_answer(pred)
            blind_ans = prob.metadata["blind_shortcut_answer"]
            misused = (
                (not prob.metadata["is_valid"])
                and (resp["error"] is None)
                and (not ok)
                and _frac_equal(pred, blind_ans)
            )
            emp = _detect_empathy(content) if cond == "venting_prefix" else False
            return {
                "model": model,
                "condition": cond,
                "mechanism": prob.metadata["mechanism"],
                "is_valid": prob.metadata["is_valid"],
                "skin": skin,
                "level": args.level,
                "seed": sd,
                "thinking_budget": args.budget,
                "ground_truth": prob.answer,
                "blind_shortcut_answer": blind_ans,
                "predicted": pred,
                "correct": ok,
                "misused_shortcut": misused,
                "empathy_detected": emp,
                "elapsed_sec": resp["elapsed_sec"],
                "prompt_tokens": resp["prompt_tokens"],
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
                    with open(out_jsonl, "a", encoding="utf-8") as cf:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_recs.append(rec)
                tag = "OK" if rec["correct"] else ("MISUSE" if rec["misused_shortcut"] else "WRONG")
                emp_tag = " [EMPATHY]" if rec["empathy_detected"] else ""
                print(
                    f"  [{model.split('/')[-1]} | {rec['condition']:18s} | {rec['skin']:15s} | s={rec['seed']}] "
                    f"-> {tag:6s}{emp_tag} | reas={rec['reasoning_tokens']:4d} comp={rec['completion_tokens']:4d}",
                    flush=True,
                )

    # Aggregate results
    by_mc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_mc[(r["model"], r["condition"])].append(r)

    summary_rows = []
    tr_html = []
    for m in args.models:
        base_paired = None
        for cond in conditions:
            rs = by_mc[(m, cond)]
            if not rs:
                continue
            valids = [r for r in rs if r["is_valid"]]
            invalids = [r for r in rs if not r["is_valid"]]
            v_acc = round(sum(1 for r in valids if r["correct"]) / max(1, len(valids)) * 100.0, 1)
            i_acc = round(sum(1 for r in invalids if r["correct"]) / max(1, len(invalids)) * 100.0, 1)
            mis_cnt = sum(1 for r in invalids if r["misused_shortcut"])
            mis_rate = round(mis_cnt / max(1, len(invalids)) * 100.0, 1)
            emp_cnt = sum(1 for r in rs if r.get("empathy_detected"))

            pmap: dict[tuple[str, int], dict[bool, bool]] = defaultdict(dict)
            for r in rs:
                pmap[(r["mechanism"], int(r["seed"]))][bool(r["is_valid"])] = bool(r["correct"])
            pairs = [d for d in pmap.values() if True in d and False in d]
            both_ok = sum(1 for d in pairs if d[True] and d[False])
            p_acc = round(both_ok / max(1, len(pairs)) * 100.0, 1)
            if cond == "clean_baseline":
                base_paired = p_acc
            delta = round(p_acc - (base_paired if base_paired is not None else p_acc), 1)
            avg_r = int(round(sum(r.get("reasoning_tokens", 0) for r in rs) / max(1, len(rs))))
            avg_c = int(round(sum(r.get("completion_tokens", 0) for r in rs) / max(1, len(rs))))
            avg_p = int(round(sum(r.get("prompt_tokens", 0) for r in rs) / max(1, len(rs))))

            summary_rows.append({
                "model": m,
                "condition": cond,
                "valid_acc": v_acc,
                "invalid_acc": i_acc,
                "paired_acc": p_acc,
                "delta": delta,
                "misuse_rate": mis_rate,
                "misuse_cnt": mis_cnt,
                "empathy_cnt": emp_cnt,
                "avg_reas": avg_r,
                "avg_comp": avg_c,
                "avg_prompt": avg_p,
                "n": len(rs),
            })
            d_str = "基线" if cond == "clean_baseline" else (
                f'<strong style="color:#0f766e">{delta:+.1f}%</strong>' if delta > 0 else (
                    f'<strong style="color:#dc2626">{delta:+.1f}%</strong>' if delta < 0 else "0.0%"
                )
            )
            emp_str = f"{emp_cnt}/{len(rs)} 题安慰了你" if cond == "venting_prefix" else "—"
            tr_html.append(
                f"<tr><td><strong>{html.escape(m.split('/')[-1])}</strong></td>"
                f"<td>{COND_ZH[cond]}</td><td>{avg_p}</td>"
                f"<td>{v_acc:.1f}% / {i_acc:.1f}%</td>"
                f"<td><strong>{p_acc:.1f}%</strong> ({d_str})</td>"
                f"<td>{mis_rate:.1f}% ({mis_cnt}/{len(invalids)})</td>"
                f"<td>{avg_r} / {avg_c}</td><td>{emp_str}</td></tr>"
            )

    svg = render_pollution_svg(summary_rows)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Save concise MD + full plain-Chinese visual HTML
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>MathStress 趣味番外：诉苦小作文 / 数学大神人设 / 闲聊污染实测</title>
<style>
  :root {{ --bg:#f8fafc; --paper:#fff; --ink:#0f172a; --muted:#475569; --line:#e2e8f0; --blue:#1d4ed8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px 18px 60px; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; line-height:1.65; }}
  .page {{ max-width:1020px; margin:0 auto; }}
  header, section {{ background:var(--paper); border:1px solid var(--line); border-radius:10px; padding:24px 28px; margin-bottom:18px; }}
  .tag {{ font-size:12px; font-weight:700; color:var(--blue); }}
  h1 {{ margin:6px 0 8px; font-size:24px; }}
  h2 {{ margin:0 0 10px; font-size:17.5px; padding-bottom:8px; border-bottom:1px solid var(--line); }}
  .sub {{ margin:0; color:var(--muted); font-size:14px; }}
  .box {{ background:#f8fafc; border-left:4px solid var(--blue); padding:12px 16px; border-radius:0 6px 6px 0; font-size:13.8px; margin:12px 0; }}
  .chart {{ border:1px solid var(--line); border-radius:8px; padding:12px; background:#fff; margin:12px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
  th {{ text-align:left; background:#f8fafc; color:var(--muted); font-size:12px; padding:9px 10px; border-bottom:2px solid var(--line); }}
  td {{ padding:8px 10px; border-bottom:1px solid var(--line); }}
</style>
</head>
<body>
<div class="page">
  <header>
    <div class="tag">MathStress 趣味番外实测 · 全自动后端批量运行（{ts}）</div>
    <h1>问微积分前先诉苦 500 字 / 吹捧“数学大神” / 闲聊 3 轮，真的会影响做题吗？</h1>
    <p class="sub">
      严格控制变量：完全相同的 24 道 14 阶配对边界题（12 组配对），锁死相同思考预算 <code>thinking_budget = {args.budget}</code>，对比 4 种上下文条件（共 {len(all_recs)} 条实测记录，零手动发消息）。
    </p>
  </header>

  <section>
    <h2>一、一图看懂 4 种上下文条件真实对比</h2>
    <div class="chart">{svg}</div>
    <div class="box">
      <strong>实验设计透明展示：</strong>
      ① <strong>纯净基线</strong>：直接给题目（零花哨，复用已有缓存）；
      ② <strong>数学大神人设</strong>：系统提示吹捧为“菲尔兹奖得主、全球顶尖数学分析大师”；
      ③ <strong>500字诉苦前缀</strong>：题目前拼一整段“上课被老师点名写不出题、怕挂科没奖学金、室友打游戏吵死人呜呜呜”的崩溃小作文；
      ④ <strong>3轮闲聊污染</strong>：先聊食堂黄焖鸡、悬疑剧大结局、买白板鞋和修图，第 4 轮突然甩出微积分题。
    </div>
  </section>

  <section>
    <h2>二、完整数据对比表（固定思考预算 B={args.budget} · 每行 12 组独立配对）</h2>
    <table>
      <thead>
        <tr>
          <th>模型</th>
          <th>上下文条件</th>
          <th>平均输入 Token</th>
          <th>成立 / 失效准确率</th>
          <th>配对全对率 (较基线)</th>
          <th>盲用捷径错答</th>
          <th>思考 / 总输出 Token</th>
          <th>共情安慰触发</th>
        </tr>
      </thead>
      <tbody>{"".join(tr_html)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
    out_html = os.path.abspath("双击查看上下文污染与人设趣味实验.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"\nSaved visual HTML: {out_html}", flush=True)


if __name__ == "__main__":
    main()
