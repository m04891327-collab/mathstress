"""Core data structures and base classes for MathStress."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DifficultyConfig:
    """Parameters controlling problem difficulty and reproducibility."""

    level: int = 1
    seed: int | None = None
    skin: str = "math"

    def __post_init__(self) -> None:
        if self.level < 1:
            raise ValueError(f"Difficulty level must be >= 1, got {self.level}")


@dataclass
class Problem:
    """A single generated mathematical reasoning problem with exact ground truth."""

    problem_id: str
    task: str
    difficulty: int
    skin: str
    prompt: str
    answer: str
    trace: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def check_answer(self, candidate: str) -> bool:
        """Exact normalized string comparison against ground truth."""
        return candidate.strip().replace(" ", "") == self.answer.strip().replace(" ", "")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProblemGenerator(ABC):
    """Abstract base class for all procedural problem generators."""

    task_name: str = "base"
    supported_skins: tuple[str, ...] = ("math",)

    @abstractmethod
    def generate(self, config: DifficultyConfig) -> Problem:
        """Generate a single reproducible Problem instance."""
        raise NotImplementedError

    def generate_batch(
        self, count: int, level: int = 1, skin: str = "math", base_seed: int = 42
    ) -> list[Problem]:
        """Generate a reproducible batch of problems."""
        return [
            self.generate(DifficultyConfig(level=level, seed=base_seed + i, skin=skin))
            for i in range(count)
        ]
