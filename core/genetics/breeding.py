"""Selective breeding: a line of meat-eaters raised from animals the world already has (#164).

§2.5 forbids writing a genome down, so an introduced species cannot be a list of gene values. This
raises one instead: generations of `inherit_genes`, the draw every birth in the world uses, with
the breeder choosing who breeds. No gene is ever set. What the breeder decides is the *goal*, eats
meat and smells unlike the stock, and everything else a founder carries is whatever the stock had
and drift did to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.genetics.inheritance import inherit_genes
from core.genetics.service import Genetics


@dataclass(frozen=True)
class BreedingConfig:
    """How a line is bred. Per-world rules, with no defaults (§2.1).

    meat_share: dimensionless in (0, 1). The diet allocation to flesh the breeder is after. Selection
        on diet stops at it, so it is a target and not a ceiling.
    litter: young raised per place in the line, at least 2. One in `litter` is kept, so it is how
        hard the breeder selects.
    max_generations: when the breeder stops trying. A stock that varies too little may not get
        there, and then what is introduced is what was bred: a poor hunter, for the world to judge.
    """

    meat_share: float
    litter: int
    max_generations: int

    def __post_init__(self) -> None:
        if not 0.0 < self.meat_share < 1.0:
            raise ValueError(f"meat_share must be inside (0, 1), got {self.meat_share}")
        if self.litter < 2:
            raise ValueError(
                f"litter must be at least 2, got {self.litter}; keeping every young selects nothing"
            )
        if self.max_generations < 1:
            raise ValueError(f"max_generations must be at least 1, got {self.max_generations}")


def breed_hunters(
    genetics: Genetics,
    stock: np.ndarray,
    diet_column: int,
    scent_columns: np.ndarray,
    threshold: float,
    config: BreedingConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Breed `stock` toward meat and an unfamiliar scent; returns the line and its generations.

    stock: (n, n_genes) float32, raw genomes. The line keeps this size throughout.
    threshold: mutation steps apart at which two animals can no longer breed (`SpeciationConfig`).
        A step is the line's own mean mutability, the ruler every distance in the world is read in
        (#304).

    There are four goals: eat meat; smell at least `threshold` from the stock; smell within half of
    it from the rest of the line, so that any two of them are inside it and can breed; and keep a
    mutability within a factor of two of the stock's. The last two are here because lines bred
    without them could not breed, or ran away in every gene (docs/spikes/introduced-hunters.md).

    Each young is scored on how much of each goal it has reached, capped at 1, so breeding never
    pushes on past a goal, and going far past one cannot make up for missing another.
    """
    line = np.asarray(stock, dtype=np.float32)
    size = len(line)
    diet = np.array([diet_column], dtype=np.int64)
    home = line[:, scent_columns].astype(np.float64).mean(axis=0)

    column = genetics.expression.mutability_index
    herds_mutability = float(np.abs(line[:, column]).mean())

    def reached(genomes: np.ndarray) -> np.ndarray:
        """(len(genomes),) float64 in [0, 4]: 1 for each goal met, less for one still approached."""
        meat = genetics.expression.phenotype_of(genomes[:, diet], diet)[:, 0]
        mutability = np.maximum(np.abs(genomes[:, column]), np.finfo(np.float32).tiny)
        step = float(mutability.mean())
        scent = genomes[:, scent_columns].astype(np.float64)
        from_herd = np.linalg.norm(scent - home, axis=1) / step
        from_line = np.linalg.norm(scent - scent.mean(axis=0), axis=1) / step
        ratio = mutability / herds_mutability
        goals = (
            meat / config.meat_share,
            from_herd / threshold,
            (threshold / 2.0) / np.maximum(from_line, threshold / 2.0),
            2.0 * np.minimum(ratio, 1.0 / ratio),
        )
        return np.sum([np.minimum(goal, 1.0) for goal in goals], axis=0)

    generations = 0
    while generations < config.max_generations and (reached(line) < 4.0).any():
        young = _young(genetics, line, config.litter * size, rng)
        line = young[np.argsort(-reached(young), kind="stable")[:size]]
        generations += 1
    return line, generations


def _young(
    genetics: Genetics, line: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """(count, n_genes) float32: young of `count` random couples, by the world's own inheritance."""
    mothers = rng.integers(0, len(line), count)
    # Any member but the mother herself: an animal here has two parents (#20).
    fathers = (mothers + rng.integers(1, len(line), count)) % len(line)
    column = genetics.expression.mutability_index
    mutability = (np.abs(line[mothers, column]) + np.abs(line[fathers, column])) / 2.0
    return inherit_genes(
        line[mothers], line[fathers], mutability, genetics.config.drift_margin, rng
    )
