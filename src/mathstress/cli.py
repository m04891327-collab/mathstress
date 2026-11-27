"""Command-line interface for MathStress (batch generation & human quiz mode)."""

from __future__ import annotations

import argparse
import json
import random
import sys

from mathstress.core import DifficultyConfig, ProblemGenerator
from mathstress.generators.graph_walk import DynamicGraphGenerator
from mathstress.generators.sequence import PiecewiseSequenceGenerator

GENERATORS: dict[str, ProblemGenerator] = {
    "sequence": PiecewiseSequenceGenerator(),
    "graph_walk": DynamicGraphGenerator(),
}


def cmd_generate(args: argparse.Namespace) -> int:
    gen = GENERATORS[args.task]
    problems = gen.generate_batch(
        count=args.count, level=args.difficulty, skin=args.skin, base_seed=args.seed
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for p in problems:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        print(f"Saved {len(problems)} problems to {args.output}")
    else:
        for idx, p in enumerate(problems, start=1):
            print(f"=== [{idx}/{len(problems)}] {p.problem_id} ===")
            print(p.prompt)
            if args.show_answer:
                print(f"--> Ground Truth: {p.answer}")
            print()
    return 0


def cmd_play(args: argparse.Namespace) -> int:
    gen = GENERATORS[args.task]
    seed = args.seed if args.seed is not None else random.randint(1, 100000)
    problem = gen.generate(DifficultyConfig(level=args.difficulty, seed=seed, skin=args.skin))

    print(f"\n[MathStress 自测模式] 题号: {problem.problem_id} | 难度: Level {problem.difficulty}\n")
    print(problem.prompt)
    print()

    try:
        user_ans = input("请输入你的答案（输入 q 跳过并看解析）: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")
        return 0

    if user_ans.lower() == "q":
        print(f"标准答案：{problem.answer}")
    elif problem.check_answer(user_ans):
        print(f"回答正确！标准答案确实是 {problem.answer}。")
    else:
        print(f"答错了哦！你的答案是 {user_ans}，标准答案是 {problem.answer}。")

    print("\n--- 精确分步演化过程 ---")
    for line in problem.trace:
        print(" ", line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mathstress",
        description="MathStress: Dynamic mathematical reasoning benchmark & self-quiz CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate a batch of problems for LLM evaluation.")
    p_gen.add_argument("--task", choices=list(GENERATORS.keys()), default="sequence")
    p_gen.add_argument("--difficulty", type=int, default=2)
    p_gen.add_argument("--skin", type=str, default="math")
    p_gen.add_argument("--count", type=int, default=3)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--show-answer", action="store_true")
    p_gen.add_argument("--output", type=str, default=None, help="Optional JSONL output path.")
    p_gen.set_defaults(func=cmd_generate)

    p_play = sub.add_parser("play", help="Interactive human self-practice quiz mode.")
    p_play.add_argument("--task", choices=list(GENERATORS.keys()), default="sequence")
    p_play.add_argument("--difficulty", type=int, default=1)
    p_play.add_argument("--skin", type=str, default="math")
    p_play.add_argument("--seed", type=int, default=None)
    p_play.set_defaults(func=cmd_play)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
