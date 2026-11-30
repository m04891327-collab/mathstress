"""Fast parallel availability pre-check and model discovery for SiliconFlow & TokenPlus."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mathstress.evaluator import call_openai_compatible, list_models, load_dotenv

DEFAULT_SF_CANDIDATES = [
    ("Qwen/Qwen3.6-27B", {"enable_thinking": False}),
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
    parser = argparse.ArgumentParser(description="Pre-check model availability on SiliconFlow or TokenPlus.")
    parser.add_argument("--provider", choices=["siliconflow", "tokenplus"], default="siliconflow")
    parser.add_argument("--list-matching", nargs="*", default=None, help="Filter /models by keywords (e.g., qwen4 kimi gemini gpt)")
    parser.add_argument("--models", nargs="+", default=None, help="Specific model IDs to probe")
    args = parser.parse_args()

    load_dotenv(".env")
    if args.provider == "tokenplus":
        key = os.environ.get("TOKENPLUS_API_KEY", "").strip()
        base = os.environ.get("TOKENPLUS_BASE_URL", "https://api.tokenplus.cn/v1").strip()
        if not key:
            raise RuntimeError("Missing TOKENPLUS_API_KEY in .env")
    else:
        key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
        base = os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip()
        if not key:
            raise RuntimeError("Missing SILICONFLOW_API_KEY in .env")

    if args.list_matching is not None:
        all_ms = sorted(list_models(base, key))
        kws = [k.lower() for k in args.list_matching]
        matched = [m for m in all_ms if not kws or any(k in m.lower() for k in kws)]
        print(f"=== {args.provider.upper()} MODELS MATCHING {kws or ['ALL']} ({len(matched)}/{len(all_ms)}) ===")
        for m in matched:
            print(" ", m)
        if not args.models:
            return

    specs = [(m, None) for m in args.models] if args.models else DEFAULT_SF_CANDIDATES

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

    print(f"=== PARALLEL MODEL PRE-CHECK ({args.provider}) ===")
    with ThreadPoolExecutor(max_workers=min(10, len(specs))) as pool:
        for model, r in pool.map(_probe, specs):
            ok = r["error"] is None
            err = (r["error"] or "").replace("\n", " ")[:90]
            print(f"{model:42s} | ok={str(ok):5s} | {r['elapsed_sec']:5.1f}s | tok={r['completion_tokens']:3d} | {err}")


if __name__ == "__main__":
    main()
