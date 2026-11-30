import numpy as np
import pytest

from core.ecology.metabolism import Metabolism, MetabolismConfig
from core.ecology.plants import Plants, PlantsConfig
from core.ecology.service import Ecology
from core.entities.store import EntityStore
from core.genetics.expression import GeneticsConfig
from core.genetics.service import Genetics
from core.genetics.species import SpeciesRegistry
from core.selection import Selection
from core.services import ColumnOwnershipError, ColumnRegistry
from core.world.climate import Climate, ClimateConfig
from core.world.diffusion import DiffusionConfig
from core.world.terrain import Terrain
from core.world.water import Water

from tests.support.genes import gene_registry


GENE_NAMES = ("size", "speed", "sight", "heat_tolerance", "cold_tolerance", "mutability")

# Every gene declares how its stored value is read (#104). These are all quantities, so all fold
# across zero; `mutability` is in the vocabulary because inheritance's spread floor is a gene, and
# every world needs one even when — as here — nothing in these tests breeds.
GENETICS_CONFIG = GeneticsConfig(
    mutability_gene="mutability",
    drift_margin=2.0,
    senescence=None,
)
GENE_REGISTRY = gene_registry(GENE_NAMES, {"size": 2.0, "speed": 3.0, "heat_tolerance": 1.0, "cold_tolerance": 1.0})

PLANTS_CONFIG = PlantsConfig(
    solar_constant=10.0,
    latitude_tilt=0.0,
    min_growth_temperature=0.0,
    optimal_growth_temperature=25.0,
    max_growth_temperature=45.0,
    nutrient_per_biomass=0.1,
    initial_soil_nutrients=100.0,
    senescence_rate=0.05,
    soil_diffusivity=0.0,
    saturation_accumulation=50.0,
    max_rooting_depth=0.5,
    forage_diffusion=DiffusionConfig(range=4.0, climb_penalty=0.5),
)

METABOLISM_CONFIG = MetabolismConfig(
    dehydration_penalty=0.0,
    basal_rate=1.0,
    thermoregulation_rate=0.5,
    neutral_temperature=20.0,
    heat_tolerance_gene="heat_tolerance",
    cold_tolerance_gene="cold_tolerance",
)


def make_world(initial_capacity=8, temperature=20.0):
    """A store, its services, and a flat world whose temperature is uniform by construction.

    A constant elevation with the equator on the world's only row makes `temperature_at` return
    `temperature` everywhere, so a test that is not about climate never has to care where it put
    its entities.
    """
    store = EntityStore(initial_capacity=initial_capacity, n_drives=1, n_genes=len(GENE_NAMES))
    registry = ColumnRegistry()
    vocabulary = GENE_REGISTRY
    species = SpeciesRegistry(vocabulary)
    genetics = Genetics(store, registry, species, vocabulary, GENETICS_CONFIG)
    terrain = Terrain(np.zeros((4, 4), dtype=np.float32), cell_size=10.0)
    climate = Climate(
        terrain,
        ClimateConfig(equator_y=0.0, equator_temperature=temperature, latitude_gradient=0.0),
    )
    metabolism = Metabolism(
        GENE_REGISTRY, METABOLISM_CONFIG
    )
    plants = Plants(terrain, climate, Water.generate(terrain), PLANTS_CONFIG)
    # These tests hand animals an energy endowment directly rather than letting them graze for it,
    # so the export ledger has to account for bodies the field never supplied — otherwise the first
    # `spend` excretes against nothing and `return_nutrients` rightly refuses (#21). Sized past
    # anything the suite allocates; the assembled world seeds exactly its founders instead.
    plants.record_founding_stock(1000.0 * initial_capacity)
    ecology = Ecology(store, registry, genetics, climate, metabolism, plants)
    return store, registry, species, genetics, ecology, plants


def selection_for(store, ids):
    rows = [store._id_to_row[i] for i in np.asarray(ids).tolist()]
    return Selection.from_indices(np.array(rows, dtype=np.int64), capacity=store.capacity)


def gene_row(**genes):
    row = np.zeros(len(GENE_NAMES), dtype=np.float32)
    for name, value in genes.items():
        row[GENE_NAMES.index(name)] = value
    return row


class TestColumnOwnership:
    def test_claims_the_energy_column(self):
        _, registry, *_ = make_world()
        assert registry.owner_of("energy") == "Ecology"

    def test_a_rival_service_cannot_also_claim_energy(self):
        store, registry, _, genetics, ecology, _ = make_world()

        class RivalEcology(Ecology):
            pass

        with pytest.raises(ColumnOwnershipError):
            RivalEcology(
                store, registry, genetics, ecology.climate, ecology.metabolism, ecology.plants
            )

    def test_ecology_cannot_write_a_column_it_does_not_own(self):
        store, _, _, _, ecology, _ = make_world()
        ids = store.allocate(1)
        selection = selection_for(store, ids)

        with pytest.raises(ColumnOwnershipError):
            ecology.write("genes", selection, np.zeros((1, len(GENE_NAMES)), dtype=np.float32))


class TestUpkeepFromExpressedGenes:
    def test_an_unexpressed_gene_costs_nothing(self):
        """A gene's cost and its benefit are inseparable (issue #17): a species that does not
        express a trait does not pay for it, and one that does pays every tick it lives.
        """
        store, _, species, genetics, ecology, _ = make_world()
        sprinter = species.register(("size", "speed", "sight", "heat_tolerance", "cold_tolerance"))
        plodder = species.register(("size", "sight", "heat_tolerance", "cold_tolerance"))
        ids = store.allocate(2, species_id=np.array([sprinter, plodder], dtype=np.int32))
        selection = selection_for(store, ids)
        # Identical genotypes -- only the expression masks differ.
        genetics.set_genes(selection, np.stack([gene_row(speed=4.0), gene_row(speed=4.0)]))

        upkeep = ecology.upkeep(selection)

        assert upkeep[0] == pytest.approx(1.0 + 3.0 * 4.0)
        assert upkeep[1] == pytest.approx(1.0)

    def test_upkeep_reads_the_temperature_at_each_entitys_own_position(self):
        """Thermoregulation is a per-entity cost sampled from the climate field, so two members
        of one species in different places pay differently for identical genes.
        """
        store = EntityStore(initial_capacity=4, n_drives=1, n_genes=len(GENE_NAMES))
        registry = ColumnRegistry()
        vocabulary = GENE_REGISTRY
        species = SpeciesRegistry(vocabulary)
        genetics = Genetics(store, registry, species, vocabulary, GENETICS_CONFIG)
        # A north-south gradient: 30 at y=0, falling 1 temperature unit per world unit.
        terrain = Terrain(np.zeros((21, 21), dtype=np.float32), cell_size=1.0)
        climate = Climate(
            terrain,
            ClimateConfig(equator_y=0.0, equator_temperature=30.0, latitude_gradient=1.0),
        )
        ecology = Ecology(
            store,
            registry,
            genetics,
            climate,
            Metabolism(GENE_REGISTRY, METABOLISM_CONFIG),
            Plants(terrain, climate, Water.generate(terrain), PLANTS_CONFIG),
        )
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            2,
            x=np.array([0.0, 0.0], dtype=np.float32),
            y=np.array([10.0, 20.0], dtype=np.float32),
            species_id=np.full(2, species_id, dtype=np.int32),
        )
        selection = selection_for(store, ids)

        upkeep = ecology.upkeep(selection)

        # y=10 sits at 20 (neutral, no thermal cost); y=20 sits at 10, ten temperature units
        # below neutral, so it pays 0.5 energy units/tick per squared temperature unit (#176) on top of the same basal
        # rate.
        assert upkeep[0] == pytest.approx(1.0)
        assert upkeep[1] == pytest.approx(1.0 + 0.5 * 10.0**2)


class TestDrain:
    def test_drain_subtracts_exactly_one_tick_of_upkeep(self):
        store, _, species, genetics, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            2,
            energy=np.array([100.0, 100.0], dtype=np.float32),
            species_id=np.full(2, species_id, dtype=np.int32),
        )
        selection = selection_for(store, ids)
        genetics.set_genes(selection, np.stack([gene_row(speed=1.0), gene_row(speed=2.0)]))

        upkeep = ecology.upkeep(selection)
        ecology.drain(selection)

        assert ecology.energy(selection) == pytest.approx(100.0 - upkeep)

    def test_drain_leaves_entities_outside_the_selection_untouched(self):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            2,
            energy=np.array([100.0, 100.0], dtype=np.float32),
            species_id=np.full(2, species_id, dtype=np.int32),
        )
        drained = selection_for(store, ids[:1])
        untouched = selection_for(store, ids[1:])

        ecology.drain(drained)

        assert ecology.energy(untouched) == pytest.approx([100.0])

    def test_drain_floors_at_zero_and_never_goes_negative(self):
        """CLAUDE.md §2.5: the metabolic pool is a hard budget. Upkeep can empty it, never
        overdraw it -- the invariant registered by #7 asserts exactly this every tick.
        """
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            1,
            energy=np.array([0.5], dtype=np.float32),
            species_id=np.array([species_id], dtype=np.int32),
        )
        selection = selection_for(store, ids)

        ecology.drain(selection)

        assert ecology.energy(selection) == pytest.approx([0.0])

    def test_drain_never_raises_an_entitys_energy(self):
        store, _, species, genetics, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        rng = np.random.default_rng(3)
        ids = store.allocate(
            8,
            energy=rng.uniform(0.0, 50.0, size=8).astype(np.float32),
            species_id=np.full(8, species_id, dtype=np.int32),
        )
        selection = selection_for(store, ids)
        genetics.set_genes(
            selection, rng.uniform(0.0, 5.0, size=(8, len(GENE_NAMES))).astype(np.float32)
        )

        before = ecology.energy(selection).copy()
        ecology.drain(selection)

        # Energy is never created here (issue #17): plant growth (#18) and feeding (#19) own
        # every path that adds to the pool.
        assert (ecology.energy(selection) <= before).all()


class TestSpend:
    """Upkeep is not the only draw on the pool: locomotion charges through here too (#25), because
    this service owns `energy` and a mover cannot subtract from the column itself.
    """

    def _one_entity(self, energy):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            1,
            energy=np.array([energy], dtype=np.float32),
            species_id=np.array([species_id], dtype=np.int32),
        )
        return ecology, selection_for(store, ids)

    def test_it_subtracts_the_charge(self):
        ecology, selection = self._one_entity(100.0)

        ecology.spend(selection, np.array([30.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([70.0])

    def test_it_floors_at_zero_rather_than_running_a_debt(self):
        """The same hard-budget rule `drain` obeys, asserted on the general charge because that is
        now where the floor lives (CLAUDE.md §2.5).
        """
        ecology, selection = self._one_entity(10.0)

        ecology.spend(selection, np.array([25.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([0.0])

    def test_a_negative_charge_is_rejected_rather_than_becoming_income(self):
        """Energy enters the world as sunlight (#18) and through feeding (#19). A cost with its
        sign flipped would be a third, unaudited income and would break §2.5's closed loop with
        nothing to flag it (§8.7).
        """
        ecology, selection = self._one_entity(100.0)

        with pytest.raises(ValueError, match="cannot be negative"):
            ecology.spend(selection, np.array([-5.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([100.0])


class TestSpendingExcretes:
    """§2.5's loop closes here, not in decomposition alone (#21).

    Over a life an animal eats `H`, assimilates `H×c`, burns `S` on upkeep and locomotion, and dies
    holding `H×c − S`. Faeces return `H×(1−c)` and a carcass returns the remainder, so **`S` — every
    unit it ever metabolised — would sit on the export ledger forever.** Over a long life that is
    nearly all of it, and the field starves while the ledger grows.

    So every energy unit burned is a nutrient unit excreted where the animal stands. One rule, in
    the one place energy leaves an animal, covering upkeep and locomotion and anything that spends
    later.
    """

    def _one_entity(self, energy, x=0.0, y=0.0):
        store, _, species, _, ecology, plants = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            1,
            x=np.array([x], dtype=np.float32),
            y=np.array([y], dtype=np.float32),
            energy=np.array([energy], dtype=np.float32),
            species_id=np.array([species_id], dtype=np.int32),
        )
        return ecology, plants, selection_for(store, ids)

    def test_burning_energy_returns_nutrients_to_the_cell(self):
        ecology, plants, selection = self._one_entity(100.0)
        before = plants.soil_nutrients[0, 0]

        ecology.spend(selection, np.array([30.0], dtype=np.float32))

        assert plants.soil_nutrients[0, 0] > before

    def test_the_world_total_is_unmoved(self):
        ecology, plants, selection = self._one_entity(100.0)
        opening = plants.total_nutrients()

        ecology.spend(selection, np.array([30.0], dtype=np.float32))

        assert plants.total_nutrients() == pytest.approx(opening, rel=1e-9)

    def test_only_what_was_actually_burned_is_excreted(self):
        """The pool floors at zero, so an animal billed more than it holds pays what it has. The
        excretion has to follow the payment and not the bill, or the ledger loses the difference."""
        ecology, plants, selection = self._one_entity(10.0)
        before = plants.soil_nutrients[0, 0]

        ecology.spend(selection, np.array([25.0], dtype=np.float32))

        returned = plants.soil_nutrients[0, 0] - before
        assert returned == pytest.approx(10.0 * PLANTS_CONFIG.nutrient_per_biomass)

    def test_an_empty_animal_excretes_nothing(self):
        ecology, plants, selection = self._one_entity(0.0)
        opening = plants.total_nutrients()
        before = plants.soil_nutrients[0, 0]

        ecology.spend(selection, np.array([5.0], dtype=np.float32))

        assert plants.soil_nutrients[0, 0] == pytest.approx(before)
        assert plants.total_nutrients() == pytest.approx(opening, rel=1e-9)


class TestGain:
    """The other half of the pool, and the only one that adds to it. Sunlight is #18's and enters
    the plant field; this is where it reaches an animal (#19)."""

    def _one_entity(self, energy):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            1,
            energy=np.array([energy], dtype=np.float32),
            species_id=np.array([species_id], dtype=np.int32),
        )
        return ecology, selection_for(store, ids)

    def test_it_adds_to_the_pool(self):
        ecology, selection = self._one_entity(40.0)

        ecology.gain(selection, np.array([12.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([52.0])

    def test_a_negative_gain_is_rejected_rather_than_becoming_an_uncharged_cost(self):
        """The mirror of `spend`'s guard, and for the mirrored reason: an income with its sign
        flipped is a withdrawal that no cost table accounts for, so §2.5's loop would leak with
        nothing to flag it (§8.7)."""
        ecology, selection = self._one_entity(40.0)

        with pytest.raises(ValueError, match="cannot be negative"):
            ecology.gain(selection, np.array([-5.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([40.0])

    def test_it_leaves_rows_outside_the_selection_alone(self):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            2,
            energy=np.array([10.0, 10.0], dtype=np.float32),
            species_id=np.full(2, species_id, dtype=np.int32),
        )
        fed = selection_for(store, ids[:1])

        ecology.gain(fed, np.array([5.0], dtype=np.float32))

        assert ecology.energy(selection_for(store, ids)) == pytest.approx([15.0, 10.0])

    def test_gaining_nothing_changes_nothing(self):
        """The ordinary case once feeding runs every tick: most animals are standing on ground
        they have already stripped, so a zero harvest must be free rather than an error."""
        ecology, selection = self._one_entity(40.0)

        ecology.gain(selection, np.array([0.0], dtype=np.float32))

        assert ecology.energy(selection) == pytest.approx([40.0])

    def test_the_pool_is_credited_exactly_what_the_ledger_recorded(self):
        """Feeding puts a mouthful on the float64 export ledger and credits its assimilated part
        here. A pool that rounds the credit to float32 holds a different amount from what the
        ledger says it owes, and that gap does not shrink with the population: on a world starving
        to its last fraction of a body, the final unit burned read as more than had ever left the
        field (#240). So the credit has to land exactly, at the ledger's own precision."""
        ecology, selection = self._one_entity(40.0)
        # 0.1 has no exact binary form, so float32 and float64 disagree about it.
        credit = 0.1

        ecology.gain(selection, np.array([credit]))

        # `float()` first: NumPy compares a float32 against a Python float *at float32*, which
        # would hide exactly the rounding this asserts is gone.
        assert float(ecology.energy(selection)[0]) == 40.0 + credit


class TestStarving:
    def test_selects_the_entities_whose_pool_has_run_out(self):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            3,
            energy=np.array([0.0, 10.0, 0.0], dtype=np.float32),
            species_id=np.full(3, species_id, dtype=np.int32),
        )
        alive = selection_for(store, ids)

        starving = ecology.starving(alive)

        assert starving == selection_for(store, [ids[0], ids[2]])

    def test_ignores_free_rows_that_merely_hold_zero_energy(self):
        """A released row's energy column still reads 0, and #21 will turn this selection into
        deaths -- so a free row must never appear in it.
        """
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            2,
            energy=np.array([10.0, 10.0], dtype=np.float32),
            species_id=np.full(2, species_id, dtype=np.int32),
        )
        store.release(ids[:1])

        starving = ecology.starving(Selection.all(store.capacity))

        assert len(starving) == 0

    def test_an_entity_drained_to_empty_becomes_starving(self):
        store, _, species, _, ecology, _ = make_world()
        species_id = species.register(GENE_NAMES)
        ids = store.allocate(
            1,
            energy=np.array([0.5], dtype=np.float32),
            species_id=np.array([species_id], dtype=np.int32),
        )
        selection = selection_for(store, ids)
        assert len(ecology.starving(selection)) == 0

        ecology.drain(selection)

        assert ecology.starving(selection) == selection
