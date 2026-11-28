"""Lightweight zero-dependency local web mini-app for MathStress."""

from __future__ import annotations

import json
import random
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from mathstress.core import DifficultyConfig
from mathstress.evaluator import EvalConfig, run_evaluation
from mathstress.generators import (
    DynamicGraphGenerator,
    IntegralDerivativeGenerator,
    OdeDerivativeGenerator,
    PiecewiseSequenceGenerator,
    PiecewiseSmoothGenerator,
    TaylorLimitGenerator,
)

GENERATORS = {
    "taylor_limit": TaylorLimitGenerator(),
    "piecewise_smooth": PiecewiseSmoothGenerator(),
    "ode_ivp": OdeDerivativeGenerator(),
    "integral_deriv": IntegralDerivativeGenerator(),
    "sequence": PiecewiseSequenceGenerator(),
    "graph_walk": DynamicGraphGenerator(),
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MathStress · 动态数学训练 & AI 压测小程序</title>
<style>
  :root {
    --bg: #f4f6fb;
    --card: #ffffff;
    --text: #1a202c;
    --muted: #64748b;
    --primary: #4f46e5;
    --primary-hover: #4338ca;
    --border: #e2e8f0;
    --ok-bg: #ecfdf5;
    --ok-text: #047857;
    --err-bg: #fef2f2;
    --err-text: #b91c1c;
    --radius: 16px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    justify-content: center;
    padding: 28px 16px 48px;
  }
  .app {
    width: 100%;
    max-width: 680px;
  }
  .header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 18px;
  }
  .brand h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.3px;
  }
  .brand p {
    margin: 4px 0 0;
    font-size: 13px;
    color: var(--muted);
  }
  .stats {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
    color: var(--primary);
  }
  .tabs {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 8px;
    background: #e9eef7;
    padding: 5px;
    border-radius: 14px;
    margin-bottom: 16px;
  }
  .tab {
    border: none;
    background: transparent;
    padding: 10px;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    transition: all .15s ease;
  }
  .tab.active {
    background: var(--card);
    color: var(--text);
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
  }
  .controls {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  .field label {
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 6px;
  }
  select, input[type="text"] {
    width: 100%;
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 14px;
    background: #fff;
    color: var(--text);
    outline: none;
  }
  select:focus, input[type="text"]:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.12);
  }
  .slider-row {
    grid-column: 1 / -1;
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .slider-row input[type="range"] {
    flex: 1;
    accent-color: var(--primary);
  }
  .badge {
    display: inline-block;
    background: #eef2ff;
    color: var(--primary);
    font-weight: 700;
    font-size: 13px;
    padding: 4px 10px;
    border-radius: 999px;
    min-width: 72px;
    text-align: center;
  }
  .btn {
    border: none;
    border-radius: 10px;
    padding: 11px 16px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: all .15s ease;
  }
  .btn-primary {
    background: var(--primary);
    color: #fff;
    width: 100%;
    margin-top: 14px;
  }
  .btn-primary:hover { background: var(--primary-hover); }
  .btn-soft {
    background: #f1f5f9;
    color: var(--text);
  }
  .btn-soft:hover { background: #e2e8f0; }
  .meta-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .prompt-box {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    font-size: 15px;
    line-height: 1.75;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .answer-row {
    display: flex;
    gap: 10px;
    margin-top: 14px;
  }
  .answer-row input { flex: 1; }
  .feedback {
    margin-top: 12px;
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 600;
    display: none;
  }
  .feedback.ok { display: block; background: var(--ok-bg); color: var(--ok-text); }
  .feedback.err { display: block; background: var(--err-bg); color: var(--err-text); }
  .actions {
    display: flex;
    gap: 10px;
    margin-top: 14px;
    flex-wrap: wrap;
  }
  details {
    margin-top: 14px;
    border-top: 1px dashed var(--border);
    padding-top: 12px;
  }
  summary {
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    color: var(--primary);
    user-select: none;
  }
  .trace {
    margin-top: 10px;
    background: #0f172a;
    color: #e2e8f0;
    padding: 12px 14px;
    border-radius: 10px;
    font-family: Consolas, Monaco, monospace;
    font-size: 12.5px;
    line-height: 1.65;
    max-height: 280px;
    overflow-y: auto;
    white-space: pre-wrap;
  }
  .tabs .tab { font-size: 13px; }
  table.eval-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 12px;
    font-size: 13px;
  }
  table.eval-table th, table.eval-table td {
    border-bottom: 1px solid var(--border);
    padding: 8px 6px;
    text-align: center;
  }
  table.eval-table th { color: var(--muted); font-weight: 600; background: #f8fafc; }
  .preset-row {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 6px;
  }
  .chip {
    border: 1px solid var(--border);
    background: #f8fafc;
    color: var(--text);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 12px;
    cursor: pointer;
  }
  .chip:hover { border-color: var(--primary); color: var(--primary); }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="app">
  <div class="header">
    <div class="brand">
      <h1>MathStress 小程序</h1>
      <p>动态数学推理训练 · 大模型压力测试生成器</p>
    </div>
    <div class="stats" id="statsBadge">连对 0 题</div>
  </div>

  <div class="tabs">
    <button class="tab active" id="tabHuman" onclick="setMode('human')">自己刷题训练</button>
    <button class="tab" id="tabAI" onclick="setMode('ai')">手动复制出题</button>
    <button class="tab" id="tabEval" onclick="setMode('eval')">API 自动压测画图</button>
  </div>

  <div class="card" id="generatorCard">
    <div class="controls">
      <div class="field">
        <label>选择题型板块</label>
        <select id="taskSelect" onchange="syncSkins()">
          <optgroup label="高等数学核心板块">
            <option value="taylor_limit">高阶泰勒展开与 0/0 极限</option>
            <option value="piecewise_smooth">含参分段函数 C^k 光滑反推</option>
            <option value="ode_ivp">变系数微分方程高阶导数 y^(n)(0)</option>
            <option value="integral_deriv">变限积分高阶导数 F^(k)(0)</option>
            <option value="sequence">分段函数 / 递推数列演化</option>
          </optgroup>
          <optgroup label="离散逻辑与状态追踪">
            <option value="graph_walk">动态开关图演化</option>
          </optgroup>
        </select>
      </div>
      <div class="field">
        <label>题目表征（同构换皮）</label>
        <select id="skinSelect"></select>
      </div>
      <div class="field slider-row">
        <label style="margin:0; min-width:56px;">难度</label>
        <input type="range" id="levelSlider" min="1" max="100" value="1" oninput="updateLevelLabel()" />
        <span class="badge" id="levelBadge" style="min-width:142px;">Level 1 · 本科练手</span>
      </div>
    </div>
    <button class="btn btn-primary" onclick="generateProblem()">生成新题</button>
  </div>

  <div class="card hidden" id="problemCard">
    <div class="meta-bar">
      <span id="problemId">ID</span>
      <span id="problemSteps"></span>
    </div>
    <div class="prompt-box" id="promptBox"></div>

    <div id="humanPanel">
      <div class="answer-row">
        <input type="text" id="answerInput" placeholder="输入你的答案（整数或最简分数如 17/2）" onkeydown="if(event.key==='Enter') checkAnswer()" />
        <button class="btn btn-primary" style="width:auto; margin:0;" onclick="checkAnswer()">提交核对</button>
      </div>
      <div class="feedback" id="feedbackBox"></div>
    </div>

    <div id="aiPanel" class="hidden">
      <div class="actions">
        <button class="btn btn-primary" style="width:auto; margin:0;" onclick="copyPrompt()">一键复制题目发给 GPT</button>
        <button class="btn btn-soft" onclick="toggleAnswer()">显示 / 隐藏标准答案</button>
      </div>
      <div class="feedback ok hidden" id="aiAnswerBox" style="display:block;"></div>
    </div>

    <details id="traceDetails">
      <summary>查看精确分步演化过程（Ground-Truth Trace）</summary>
      <div class="trace" id="traceBox"></div>
    </details>
  </div>

  <div class="card hidden" id="evalCard">
    <div class="controls">
      <div class="field" style="grid-column: 1 / -1;">
        <label>API Base URL（官方直连，无需反代）</label>
        <input type="text" id="evalBaseUrl" value="https://api.siliconflow.cn/v1" />
        <div class="preset-row">
          <button class="chip" onclick="setProvider('https://api.siliconflow.cn/v1', 'Qwen/Qwen2.5-7B-Instruct')">硅基流动 (Qwen-7B)</button>
          <button class="chip" onclick="setProvider('https://api.siliconflow.cn/v1', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B')">硅基流动 (R1-7B)</button>
          <button class="chip" onclick="setProvider('https://api.deepseek.com/v1', 'deepseek-chat')">DeepSeek 官方</button>
          <button class="chip" onclick="setProvider('https://dashscope.aliyuncs.com/compatible-mode/v1', 'qwen-plus')">阿里云百炼</button>
        </div>
      </div>
      <div class="field" style="grid-column: 1 / -1;">
        <label>API Key（仅在本地内存使用，绝不写入 Git 仓库）</label>
        <input type="password" id="evalApiKey" placeholder="粘贴你的 sk-... 密钥" />
      </div>
      <div class="field">
        <label>模型名称（Model ID）</label>
        <input type="text" id="evalModel" value="Qwen/Qwen2.5-7B-Instruct" />
      </div>
      <div class="field">
        <label>压测题型</label>
        <select id="evalTask">
          <option value="taylor_limit">高阶泰勒展开与 0/0 极限</option>
          <option value="piecewise_smooth">含参分段函数 C^k 光滑反推</option>
          <option value="ode_ivp">变系数微分方程 y^(n)(0)</option>
          <option value="integral_deriv">变限积分高阶导数 F^(k)(0)</option>
          <option value="sequence">分段函数 / 递推数列演化</option>
          <option value="graph_walk">动态开关图演化</option>
        </select>
      </div>
      <div class="field">
        <label>难度梯度（逗号分隔，1~100）</label>
        <input type="text" id="evalLevels" value="1, 4, 8, 12, 16" />
      </div>
      <div class="field">
        <label>每档题数 / Max Tokens 上限</label>
        <div style="display:flex; gap:8px;">
          <input type="text" id="evalSamples" value="2" style="width:45%;" title="每档题数" />
          <input type="text" id="evalMaxTokens" value="1024" style="width:55%;" title="Max Tokens 防烧钱" />
        </div>
      </div>
    </div>
    <button class="btn btn-primary" id="runEvalBtn" onclick="runApiEval()">开始自动压测并生成崩溃曲线</button>
    <div id="evalStatus" style="margin-top:12px; font-size:13px; color:var(--muted);"></div>
    <div id="evalChartBox" style="margin-top:14px;"></div>
    <div id="evalTableBox"></div>
    <div class="actions hidden" id="evalExportRow">
      <button class="btn btn-soft" onclick="downloadSvg()">下载高清 SVG 论文插图</button>
    </div>
  </div>
</div>

<script>
const SKINS = {
  taylor_limit: [{ value: "math", label: "高数极限标准表述" }],
  piecewise_smooth: [{ value: "math", label: "分段函数光滑性反推" }],
  ode_ivp: [{ value: "math", label: "常微分方程初值问题" }],
  integral_deriv: [{ value: "math", label: "变限积分高阶求导" }],
  sequence: [
    { value: "function", label: "复合函数 f^(k)(x)" },
    { value: "math", label: "标准递推数列" },
    { value: "story", label: "温控装置故事换皮" }
  ],
  graph_walk: [
    { value: "math", label: "有向开关图（数学版）" },
    { value: "story", label: "自动分拣仓库（故事版）" }
  ]
};

let currentMode = "human";
let currentProblem = null;
let streak = 0;

function syncSkins() {
  const task = document.getElementById("taskSelect").value;
  const sel = document.getElementById("skinSelect");
  sel.innerHTML = "";
  SKINS[task].forEach(s => {
    const opt = document.createElement("option");
    opt.value = s.value;
    opt.textContent = s.label;
    sel.appendChild(opt);
  });
}

function updateLevelLabel() {
  const val = Number(document.getElementById("levelSlider").value);
  let tier = "本科练手";
  if (val >= 71) tier = "终极崩坏";
  else if (val >= 36) tier = "算力炼狱";
  else if (val >= 16) tier = "AI 旗舰压测";
  else if (val >= 6) tier = "考研/竞赛";
  document.getElementById("levelBadge").textContent = "Level " + val + " · " + tier;
}

function setMode(mode) {
  currentMode = mode;
  document.getElementById("tabHuman").classList.toggle("active", mode === "human");
  document.getElementById("tabAI").classList.toggle("active", mode === "ai");
  document.getElementById("tabEval").classList.toggle("active", mode === "eval");
  document.getElementById("generatorCard").classList.toggle("hidden", mode === "eval");
  document.getElementById("problemCard").classList.toggle("hidden", mode === "eval" || !currentProblem);
  document.getElementById("evalCard").classList.toggle("hidden", mode !== "eval");
  document.getElementById("humanPanel").classList.toggle("hidden", mode !== "human");
  document.getElementById("aiPanel").classList.toggle("hidden", mode !== "ai");
  document.getElementById("statsBadge").classList.toggle("hidden", mode !== "human");
  if (mode === "ai" && Number(document.getElementById("levelSlider").value) < 5) {
    document.getElementById("levelSlider").value = 8;
    updateLevelLabel();
  }
}

let lastEvalSvg = "";
let lastEvalName = "mathstress_curve.svg";

function setProvider(url, model) {
  document.getElementById("evalBaseUrl").value = url;
  document.getElementById("evalModel").value = model;
}

async function runApiEval() {
  const apiKey = document.getElementById("evalApiKey").value.trim();
  if (!apiKey) {
    alert("请先粘贴你的 API Key！");
    return;
  }
  const baseUrl = document.getElementById("evalBaseUrl").value.trim();
  const model = document.getElementById("evalModel").value.trim();
  const task = document.getElementById("evalTask").value;
  const levels = document.getElementById("evalLevels").value
    .split(/[,，\\s]+/).map(x => parseInt(x, 10)).filter(x => !isNaN(x) && x >= 1 && x <= 100);
  const samples = Math.max(1, Math.min(20, parseInt(document.getElementById("evalSamples").value, 10) || 2));
  const maxTokens = Math.max(128, Math.min(8192, parseInt(document.getElementById("evalMaxTokens").value, 10) || 1024));

  const btn = document.getElementById("runEvalBtn");
  const status = document.getElementById("evalStatus");
  btn.disabled = true;
  btn.textContent = "压测运行中（约需 15~60 秒，请稍候）...";
  status.textContent = "正在向 " + model + " 发送 " + (levels.length * samples) + " 道精确数学题...";
  document.getElementById("evalChartBox").innerHTML = "";
  document.getElementById("evalTableBox").innerHTML = "";
  document.getElementById("evalExportRow").classList.add("hidden");

  try {
    const res = await fetch("/api/eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_url: baseUrl,
        api_key: apiKey,
        model: model,
        task: task,
        levels: levels,
        samples_per_level: samples,
        max_tokens: maxTokens
      })
    });
    const data = await res.json();
    if (!res.ok) {
      status.textContent = "压测失败：" + (data.error || "未知错误");
      return;
    }
    lastEvalSvg = data.svg || "";
    lastEvalName = (model.replace(/[^a-zA-Z0-9_-]+/g, "_") + "_" + task + ".svg");
    status.textContent = "压测完成！原始可复现日志已保存至：" + data.log_path;
    document.getElementById("evalChartBox").innerHTML = lastEvalSvg;

    let rows = data.levels.map(r =>
      "<tr><td>Level " + r.level + "</td><td>" + r.correct + "/" + r.samples + " (" + r.accuracy + "%)</td>" +
      "<td>" + r.avg_elapsed_sec + "s</td><td>" + r.avg_completion_tokens + "</td><td>" + r.errors + "</td></tr>"
    ).join("");
    document.getElementById("evalTableBox").innerHTML =
      '<table class="eval-table"><thead><tr><th>难度</th><th>准确率</th><th>平均耗时</th><th>平均输出 Token</th><th>报错数</th></tr></thead><tbody>' + rows + '</tbody></table>';
    document.getElementById("evalExportRow").classList.remove("hidden");
  } catch (e) {
    status.textContent = "请求异常：" + e;
  } finally {
    btn.disabled = false;
    btn.textContent = "开始自动压测并生成崩溃曲线";
  }
}

function downloadSvg() {
  if (!lastEvalSvg) return;
  const blob = new Blob([lastEvalSvg], { type: "image/svg+xml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = lastEvalName;
  a.click();
}

async function generateProblem() {
  const task = document.getElementById("taskSelect").value;
  const skin = document.getElementById("skinSelect").value;
  const level = Number(document.getElementById("levelSlider").value);

  const res = await fetch("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task, skin, level })
  });
  currentProblem = await res.json();

  document.getElementById("problemCard").classList.remove("hidden");
  document.getElementById("problemId").textContent = "题号: " + currentProblem.problem_id;
  document.getElementById("problemSteps").textContent = "演化步数: " + (currentProblem.metadata.steps || "-") + " 步";
  document.getElementById("promptBox").textContent = currentProblem.prompt;
  document.getElementById("traceBox").textContent = currentProblem.trace.join("\\n");
  document.getElementById("traceDetails").open = false;

  document.getElementById("answerInput").value = "";
  const fb = document.getElementById("feedbackBox");
  fb.className = "feedback";
  fb.textContent = "";

  const aiAns = document.getElementById("aiAnswerBox");
  aiAns.classList.add("hidden");
  aiAns.textContent = "标准答案：" + currentProblem.answer;
}

function checkAnswer() {
  if (!currentProblem) return;
  const raw = document.getElementById("answerInput").value.trim().replace(/\\s+/g, "");
  if (!raw) return;
  const expected = currentProblem.answer.trim().replace(/\\s+/g, "");
  const fb = document.getElementById("feedbackBox");
  if (raw === expected) {
    streak += 1;
    fb.className = "feedback ok";
    fb.textContent = "回答正确！标准答案确实是 " + currentProblem.answer + "。";
  } else {
    streak = 0;
    fb.className = "feedback err";
    fb.textContent = "答错了哦！你的答案是 " + raw + "，标准答案是 " + currentProblem.answer + "。可以展开下方查看每一步演化。";
  }
  document.getElementById("statsBadge").textContent = "连对 " + streak + " 题";
}

function copyPrompt() {
  if (!currentProblem) return;
  navigator.clipboard.writeText(currentProblem.prompt).then(() => {
    alert("题目已复制！直接粘贴发给 GPT 吧~");
  });
}

function toggleAnswer() {
  document.getElementById("aiAnswerBox").classList.toggle("hidden");
}

syncSkins();
updateLevelLabel();
generateProblem();
</script>
</body>
</html>
"""


class MathStressHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Keep terminal output clean

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            data = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if parsed.path == "/api/generate":
            task = body.get("task", "sequence")
            level = max(1, min(100, int(body.get("level", 1))))
            skin = body.get("skin", "math")
            seed = body.get("seed")
            if seed is None:
                seed = random.randint(1, 100000)

            gen = GENERATORS.get(task)
            if gen is None:
                self._send_json({"error": f"Unknown task: {task}"}, HTTPStatus.BAD_REQUEST)
                return
            problem = gen.generate(DifficultyConfig(level=level, seed=seed, skin=skin))
            self._send_json(problem.to_dict())
            return

        if parsed.path == "/api/eval":
            try:
                cfg = EvalConfig(
                    base_url=body["base_url"],
                    api_key=body["api_key"],
                    model=body["model"],
                    task=body.get("task", "taylor_limit"),
                    levels=[max(1, min(100, int(x))) for x in body.get("levels", [1, 4, 8])],
                    samples_per_level=max(1, min(20, int(body.get("samples_per_level", 2)))),
                    max_tokens=max(128, min(8192, int(body.get("max_tokens", 1024)))),
                )
                summary = run_evaluation(cfg)
                self._send_json(summary)
            except Exception as e:
                self._send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def launch_web_app(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), MathStressHandler)
    url = f"http://{host}:{port}"
    print(f"MathStress 小程序已启动: {url}")
    print("关闭此窗口即可退出服务。")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
