"""Dynamic rule-evolving graph state tracking generator (zero linear algebra required)."""

from __future__ import annotations

import random

from mathstress.core import DifficultyConfig, Problem, ProblemGenerator


class DynamicGraphGenerator(ProblemGenerator):
    """Generates dynamic token-routing problems on a directed ring/graph with toggling edges.

    No matrix algebra is required; difficulty scales with node count and step count.
    """

    task_name = "graph_walk"
    supported_skins = ("math", "story")

    def generate(self, config: DifficultyConfig) -> Problem:
        if config.skin not in self.supported_skins:
            raise ValueError(
                f"Unsupported skin '{config.skin}'. Choose from {self.supported_skins}."
            )

        rng = random.Random(config.seed)
        num_nodes = min(4 + config.level // 2, 30)
        steps = 3 + 2 * config.level

        # Each node u has two outgoing edges: primary (0) and secondary (1), plus a toggle state
        edges: dict[int, tuple[int, int]] = {}
        state: dict[int, int] = {}
        for u in range(num_nodes):
            candidates = [v for v in range(num_nodes) if v != u]
            e0, e1 = rng.sample(candidates, 2)
            edges[u] = (e0, e1)
            state[u] = rng.choice([0, 1])

        initial_state = dict(state)
        start_node = rng.randrange(num_nodes)

        # Deterministic simulation:
        # At each step, move along the current active edge of current node,
        # then flip that node's switch (0 <-> 1).
        curr = start_node
        trace = [f"step 0: at node {curr}, switches={state}"]
        for s in range(1, steps + 1):
            active_idx = state[curr]
            nxt = edges[curr][active_idx]
            state[curr] = 1 - active_idx  # toggle switch after leaving
            trace.append(
                f"step {s}: node {curr} (switch={active_idx}) -> node {nxt}; "
                f"node {curr} switch flipped to {state[curr]}"
            )
            curr = nxt

        prompt = self._render_prompt(config.skin, num_nodes, edges, initial_state, start_node, steps)
        pid = f"graph_L{config.level}_{config.skin}_S{config.seed}"

        return Problem(
            problem_id=pid,
            task=self.task_name,
            difficulty=config.level,
            skin=config.skin,
            prompt=prompt,
            answer=str(curr),
            trace=trace,
            metadata={
                "num_nodes": num_nodes,
                "steps": steps,
                "start_node": start_node,
                "edges": edges,
                "initial_state": initial_state,
                "seed": config.seed,
            },
        )

    @staticmethod
    def _render_prompt(
        skin: str,
        num_nodes: int,
        edges: dict[int, tuple[int, int]],
        initial_state: dict[int, int],
        start_node: int,
        steps: int,
    ) -> str:
        lines = []
        for u in range(num_nodes):
            e0, e1 = edges[u]
            s = initial_state[u]
            lines.append(f"  - 节点 {u}：开关=0 时指向节点 {e0}，开关=1 时指向节点 {e1}（初始开关={s}）")
        table = "\n".join(lines)

        if skin == "math":
            return (
                f"考虑包含 {num_nodes} 个节点（编号 0 到 {num_nodes - 1}）的有向开关图，规则如下：\n"
                f"{table}\n"
                f"一个标记初始位于节点 {start_node}。每一步，标记沿当前节点激活开关所指的边移动到下一个节点，"
                f"同时**刚刚离开的节点**的开关立即翻转（0 变 1，1 变 0）。\n"
                f"请问严格执行 {steps} 步后，标记停在哪个节点（请直接输出节点编号）？"
            )
        return (
            f"一座自动分拣仓库有 {num_nodes} 个站点（0 号到 {num_nodes - 1} 号），每个站点都有一个双向道岔：\n"
            f"{table}\n"
            f"一个小包裹初始放在 {start_node} 号站点。每经过 1 轮，包裹沿着当前站点道岔所指方向去往下一站点，"
            f"包裹离开后，原站点的道岔立刻自动切换到另一侧（0 变 1，1 变 0）。\n"
            f"请问经过 {steps} 轮转运后，包裹最终停在几号站点（请直接输出数字）？"
        )
