"""Unit tests for MathStress procedural generators."""

import unittest

from mathstress import DifficultyConfig, DynamicGraphGenerator, PiecewiseSequenceGenerator


class TestPiecewiseSequenceGenerator(unittest.TestCase):
    def test_reproducibility_and_isomorphic_answers(self) -> None:
        gen = PiecewiseSequenceGenerator()
        p_math = gen.generate(DifficultyConfig(level=3, seed=100, skin="math"))
        p_func = gen.generate(DifficultyConfig(level=3, seed=100, skin="function"))
        p_story = gen.generate(DifficultyConfig(level=3, seed=100, skin="story"))

        # Same seed across isomorphic skins MUST yield identical exact answers
        self.assertEqual(p_math.answer, p_func.answer)
        self.assertEqual(p_math.answer, p_story.answer)
        self.assertNotEqual(p_math.prompt, p_func.prompt)
        self.assertNotEqual(p_math.prompt, p_story.prompt)
        self.assertTrue(p_math.check_answer(p_math.answer))

    def test_difficulty_scaling(self) -> None:
        gen = PiecewiseSequenceGenerator()
        easy = gen.generate(DifficultyConfig(level=1, seed=7))
        hard = gen.generate(DifficultyConfig(level=5, seed=7))
        self.assertLess(easy.metadata["steps"], hard.metadata["steps"])


class TestDynamicGraphGenerator(unittest.TestCase):
    def test_reproducibility_and_valid_node(self) -> None:
        gen = DynamicGraphGenerator()
        p1 = gen.generate(DifficultyConfig(level=2, seed=2026, skin="math"))
        p2 = gen.generate(DifficultyConfig(level=2, seed=2026, skin="story"))

        self.assertEqual(p1.answer, p2.answer)
        node_id = int(p1.answer)
        self.assertGreaterEqual(node_id, 0)
        self.assertLess(node_id, p1.metadata["num_nodes"])


if __name__ == "__main__":
    unittest.main()
