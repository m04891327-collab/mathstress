"""Fast parallel availability pre-check for candidate SiliconFlow models."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.evaluator import call_openai_compatible, load_dotenv

CANDIDATES = [
    ("Qwen/Qwen3.6-27B", {"enable_thinking": False}),
    ("MiniMaxAI/MiniMax-H3", None),
    ("zai-org/GLM-5.2", None),
    ("zai-org/GLM-5.3", None),
    ("deepseek-ai/DeepSeek-R1", None),
    ("meituan-longcat/LongCat-2.0", None),
    ("moonshotai/Kimi-K2.7-Code", None),
    ("Pro/moonshotai/Kimi-K2.6", None),
    ("ByteDance-Seed/Seed-OSS-36B-Instruct", None),
    ("tencent/Hy4-preview", None),
]


def main() -> None:
    load_dotenv(".env")
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    base = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    if not key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    def _probe(spec):
        model, eb = spec
        r = call_openai_compatible(
            base_url=base,
            api_key=key,
            model=model,
            user_prompt="1+1=? FINAL_ANSWER: <num>",
            max_tokens=64,
            timeout=25,
            max_retries=0,
            extra_body=eb,
        )
        return model, r

    print("=== PARALLEL MODEL PRE-CHECK ===")
    with ThreadPoolExecutor(max_workers=10) as pool:
        for model, r in pool.map(_probe, CANDIDATES):
            ok = r["error"] is None
            err = (r["error"] or "").replace("\n", " ")[:90]
            print(f"{model:40s} | ok={str(ok):5s} | {r['elapsed_sec']:5.1f}s | tok={r['completion_tokens']:3d} | {err}")


if __name__ == "__main__":
    main()
