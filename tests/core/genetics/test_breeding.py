"""A line bred, never written (#164): `breed_hunters` reaches its goals by choosing who breeds."""

import numpy as np
import pytest

from core.genetics.breeding import BreedingConfig, breed_hunters
from worlds.demo import build_demo_world


@pytest.fixture(scope="module")
def built():
    world = build_demo_world(seed=2, n_entities=200)
    world.loop.advance(300)
    return world


def stock_of(built, n, seed=0):
    born = np.flatnonzero(built.store.alive & (built.store.age >= 0))
    return built.store.genes[np.random.default_rng(seed).choice(born, n, replace=False)].copy()


def bred(built, stock, seed=0, config=None):
    return breed_hunters(
        built.genetics,
        stock,
        built.feeding.diet.animal_derived_index,
        built.speciation.columns,
        built.speciation.config.threshold,
        config or built.config.breeding,
        np.random.default_rng(seed),
    )


def mutability(built, genomes):
    return np.abs(genomes[:, built.genetics.expression.mutability_index])


@pytest.mark.parametrize("seed", range(4))
class TestTheLineReachesItsGoals:
    def test_it_eats_meat_smells_unlike_the_herd_and_can_breed(self, built, seed):
        stock = stock_of(built, 40, seed)
        line, generations = bred(built, stock, seed)
        diet = built.feeding.diet.animal_derived_index
        scent = built.speciation.columns
        speciation = built.speciation.config

        assert generations < built.config.breeding.max_generations
        assert line.shape == stock.shape

        meat = built.genetics.expression.phenotype(line)[:, diet]
        assert meat.min() >= built.config.breeding.meat_share

        step = mutability(built, line).mean()
        away = np.linalg.norm(line[:, scent] - stock[:, scent].mean(axis=0), axis=1) / step
        assert away.min() >= speciation.threshold * (1 - 1e-6)

        # Every couple in the line is close enough to have young: a line of strangers to each
        # other would die out without a predator in sight.
        a, b = np.triu_indices(len(line), k=1)
        apart = np.linalg.norm(line[a][:, scent] - line[b][:, scent], axis=1) / step
        assert (apart < speciation.threshold).mean() > 0.95

        ratio = mutability(built, line) / mutability(built, stock).mean()
        assert ratio.min() >= 0.5 * (1 - 1e-6) and ratio.max() <= 2.0 * (1 + 1e-6)


class TestNoGenomeIsAuthored:
    def test_a_different_herd_gives_different_hunters(self, built):
        """What the breeder does not select on is what the stock carried, moved by drift alone."""
        stock = stock_of(built, 40)
        size = built.genes.index_of("size")
        larger = stock.copy()
        larger[:, size] += 5.0

        ordinary, _ = bred(built, stock)
        large, _ = bred(built, larger)

        assert abs(large[:, size].mean() - larger[:, size].mean()) < 1.0
        assert abs(ordinary[:, size].mean() - stock[:, size].mean()) < 1.0

    def test_the_stock_is_not_changed(self, built):
        stock = stock_of(built, 20)
        before = stock.copy()
        bred(built, stock)
        np.testing.assert_array_equal(stock, before)

    def test_breeding_stops_at_the_limit_with_what_it_has(self, built):
        line, generations = bred(
            built, stock_of(built, 20), config=BreedingConfig(0.95, litter=2, max_generations=1)
        )
        assert generations == 1 and np.isfinite(line).all()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ((1.0, 10, 5), "meat_share"),
        ((0.0, 10, 5), "meat_share"),
        ((0.9, 1, 5), "litter"),
        ((0.9, 10, 0), "max_generations"),
    ],
)
def test_a_breeder_that_cannot_select_is_rejected(values, message):
    with pytest.raises(ValueError, match=message):
        BreedingConfig(*values)
