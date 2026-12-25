"""Introducing hunters bred from the world's own animals (#164)."""

import numpy as np
import pytest

from core.world.interventions import Interventions
from core.world.introduce import Introduce
from worlds.demo import build_demo_world


def world(ticks=40, seed=1, founders=80):
    built = build_demo_world(seed=seed, n_entities=founders)
    built.loop.advance(ticks)
    built.loop.interventions = Interventions(balance=1_000.0)
    return built


def introduction(built, count, species_id=0):
    return Introduce(
        built.genetics,
        built.speciation,
        built.feeding.diet,
        built.movement,
        built.store,
        built.config.cull,
        built.config.breeding,
        species_id,
        count,
        lambda: built.loop.tick_count,
        built.rng,
    )


def born(built, species=0):
    store = built.store
    return np.flatnonzero(store.alive & (store.age >= 0) & (store.species_id == species))


class TestWhatArrives:
    def test_hunters_stand_where_the_stock_stood_with_the_energy_it_held(self):
        """§2.5's closed loop: nothing is created, animal for animal."""
        built = world()
        store = built.store
        before = {
            int(store.row_ids()[row]): (store.x[row], store.y[row], store.energy[row])
            for row in born(built)
        }
        held, living = store.energy[store.alive].sum(), int(store.alive.sum())

        introduction(built, 20).apply(store)

        arrived = born(built, species=1)
        gone = set(before) - set(store.row_ids()[store.alive].tolist())
        assert len(arrived) == len(gone) == 20
        assert sorted(before[id_] for id_ in gone) == sorted(
            (store.x[row], store.y[row], store.energy[row]) for row in arrived
        )
        assert int(store.alive.sum()) == living
        assert store.energy[store.alive].sum() == pytest.approx(held, rel=1e-12)

    def test_an_id_is_never_handed_to_a_hunter(self):
        built = world()
        known = set(built.store.row_ids()[built.store.alive].tolist())
        introduction(built, 20).apply(built.store)
        assert known.isdisjoint(built.store.row_ids()[born(built, species=1)].tolist())

    def test_they_stand_on_the_ground(self):
        built = world()
        introduction(built, 20).apply(built.store)
        rows, store = born(built, species=1), built.store
        np.testing.assert_allclose(
            store.z[rows], built.terrain.elevation_at(store.x[rows], store.y[rows]), rtol=1e-5
        )

    def test_the_lineage_says_the_player_put_them_there(self):
        built = world(ticks=40)
        built.loop.interventions.request(introduction(built, 20))
        built.loop.advance(1)

        (split,) = built.speciation.lineage.splits()
        assert (split.species_id, split.parent_species_id) == (1, 0)
        assert (split.tick, split.founders, split.introduced) == (40, 20, True)

    def test_every_invariant_holds_through_the_ticks_after(self):
        built = world()
        built.loop.debug_checks = True
        built.loop.interventions.request(introduction(built, 20))
        built.loop.advance(5)
        assert built.loop.interventions.history[-1].refusal is None


class TestWhatIsRefused:
    def test_the_stock_species_keeps_the_guard_a_cull_would_leave(self):
        """§2.7: taking stock removes animals from a species, so it answers to the same guard."""
        built = world()
        spare = len(born(built)) - built.config.cull.survivors
        assert introduction(built, spare).refusal() is None
        assert "§2.7" in introduction(built, spare + 1).refusal()

    def test_too_few_to_be_a_species(self):
        built = world()
        fewest = built.speciation.config.min_founders
        assert introduction(built, fewest).refusal() is None
        assert "at least" in introduction(built, fewest - 1).refusal()

    def test_a_species_with_nobody_in_it(self):
        assert "no living members" in introduction(world(), 20, species_id=9).refusal()

    def test_none_at_all_is_rejected_when_made(self):
        with pytest.raises(ValueError, match="at least one"):
            introduction(world(ticks=1), 0)
