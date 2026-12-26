"""The api boundary's contract (#35), test-first where it could be.

Tests reach into `session._world` only to *set up* a world state or to read the truth a session
should report. Nothing here asserts on how the session computes it.
"""

import numpy as np
import pytest

import api
from api import CullRequest, FenceRequest, IntroduceRequest, RazeRequest, Refused
from core.ecology.plants import Plants, PlantsConfig
from core.world.climate import Climate, ClimateConfig
from core.world.diffusion import DiffusionConfig
from core.world.terrain import Terrain
from core.world.water import Water


def session_on(founders=40, seed=3, world="demo", scenario=None):
    return api.create(world, seed=seed, founders=founders, scenario=scenario)


def row_of(session, entity_id):
    return int(np.flatnonzero(session._world.store.row_ids() == entity_id)[0])


class TestCreate:
    def test_the_named_worlds_are_offered(self):
        assert set(api.worlds()) == {"demo", "temperate"}

    def test_the_named_scenarios_are_offered(self):
        assert api.scenarios() == ("first-split",)

    def test_an_unknown_scenario_is_refused_rather_than_dropped(self):
        with pytest.raises(ValueError, match="unknown scenario"):
            session_on(scenario="no-such-goal")

    def test_a_scenario_is_refused_on_a_world_it_was_not_written_for(self):
        with pytest.raises(ValueError, match="runs on the 'demo' world"):
            session_on(world="temperate", scenario="first-split")

    def test_an_unknown_world_is_refused_rather_than_defaulted(self):
        with pytest.raises(ValueError, match="unknown world"):
            api.create("atlantis", seed=0, founders=10)

    def test_it_describes_the_world_it_opened(self):
        info = session_on(founders=12, seed=5).describe()

        assert info.name == "demo"
        assert info.seed == 5
        assert info.width > 0 and info.height > 0
        assert "speed" in info.gene_names
        assert info.field_layers == api.FIELD_LAYERS
        assert info.conditions == api.CONDITIONS


class TestControl:
    def test_advance_runs_the_ticks_and_says_where_the_world_stands(self):
        session = session_on()

        status = session.advance(7)

        assert status.tick == 7
        assert not status.collapsed
        assert status.living == len(session.frame().ids.to_numpy())

    def test_advancing_no_ticks_is_refused(self):
        with pytest.raises(ValueError, match="at least one tick"):
            session_on().advance(0)

    def test_a_save_reloads_into_the_same_world(self, tmp_path):
        session = session_on()
        session.advance(5)
        path = session.save(str(tmp_path / "slot.npz"))
        saved = session.frame()
        session.advance(10)

        status = session.load(path)

        assert status.tick == 5
        assert session.frame() == saved

    def test_loading_nothing_is_a_refusal_not_a_crash(self, tmp_path):
        with pytest.raises(Refused, match="no save"):
            session_on().load(str(tmp_path / "missing.npz"))

    def test_a_snapshot_from_other_rules_is_refused(self, tmp_path):
        """§2.8: a world runs under the rules it was made with, so a snapshot cannot be opened
        into a differently tuned one. Here the founder count changes the config."""
        path = session_on(founders=40).save(str(tmp_path / "slot.npz"))

        with pytest.raises(Refused, match="different world config"):
            session_on(founders=41).load(path)


class TestFrame:
    def test_it_holds_every_living_animal_once(self):
        session = session_on()
        store = session._world.store
        living = store.alive & (store.age >= 0)

        ids = session.frame().ids.to_numpy()

        assert sorted(ids.tolist()) == sorted(store.row_ids()[living].tolist())

    def test_a_gestating_young_is_not_drawn(self):
        """It is allocated but not yet a participant (#20), and it stands motionless where it
        was conceived."""
        session = session_on()
        some_id = int(session.frame().ids.to_numpy()[0])
        session._world.store.age[row_of(session, some_id)] = -10

        assert some_id not in session.frame().ids.to_numpy()

    def test_columns_are_parallel(self):
        frame = session_on().frame()
        n = frame.ids.shape[0]

        assert frame.x.shape == frame.y.shape == frame.z.shape == frame.species.shape == (n,)

    def test_a_survivor_keeps_its_id_across_ticks(self):
        """The property a client blends two frames by. A row would not have it (#119)."""
        session = session_on()
        before = session.frame()
        session.advance(3)
        after = session.frame()

        survivors = np.intersect1d(before.ids.to_numpy(), after.ids.to_numpy())

        assert survivors.size > 0
        for entity_id in survivors[:5]:
            row = row_of(session, int(entity_id))
            index = int(np.flatnonzero(after.ids.to_numpy() == entity_id)[0])
            assert after.x.to_numpy()[index] == session._world.store.x[row]


class TestCondition:
    def test_it_is_aligned_with_the_frame_of_the_same_tick(self):
        session = session_on()
        frame = session.frame()

        for mode in api.CONDITIONS:
            reading = session.condition(mode)
            assert reading.tick == frame.tick
            assert reading.values.shape == frame.ids.shape

    def test_a_hungrier_animal_has_the_larger_deficit(self):
        session = session_on()
        world = session._world
        first, second = (int(i) for i in session.frame().ids.to_numpy()[:2])
        world.store.energy[row_of(session, first)] = world.config.hunger.satiation_energy
        world.store.energy[row_of(session, second)] = 0.0

        values = session.condition("hunger").values.to_numpy()

        assert values[0] == pytest.approx(0.0)
        assert values[1] == pytest.approx(1.0)

    def test_a_thirstier_animal_has_the_larger_deficit(self):
        session = session_on()
        first, second = (int(i) for i in session.frame().ids.to_numpy()[:2])
        session._world.store.dehydration[row_of(session, first)] = 0.0
        session._world.store.dehydration[row_of(session, second)] = 1.0

        values = session.condition("thirst").values.to_numpy()

        assert values[0] < values[1]

    def test_deficits_beyond_either_end_are_clipped(self):
        """Energy can exceed satiation, and neither bound is a client's to guess."""
        session = session_on()
        world = session._world
        first, second = (int(i) for i in session.frame().ids.to_numpy()[:2])
        world.store.energy[row_of(session, first)] = world.config.hunger.satiation_energy * 10.0
        world.store.energy[row_of(session, second)] = -50.0

        values = session.condition("hunger").values.to_numpy()

        assert values[0] == 0.0
        assert values[1] == 1.0

    def test_an_unknown_condition_is_refused(self):
        with pytest.raises(ValueError, match="unknown condition"):
            session_on().condition("ennui")


class TestFieldReferences:
    """The value each layer reads as full at: fixed for the session and never measured off the
    field, because a scale that rescales itself renders a starving world and a lush one alike."""

    def test_biomass_reads_full_at_the_light_limited_steady_state(self):
        session = session_on(founders=12, seed=1)
        world = session._world
        expected = world.plants.potential_growth.max() / world.config.plants.senescence_rate

        assert session.field("biomass").reference == pytest.approx(expected)

    def test_the_light_limited_steady_state_is_where_unlimited_biomass_settles(self):
        """Justifies the number above rather than taking it on trust: with soil so deep that
        growth is never nutrient-limited, biomass converges on exactly this reference."""
        terrain = Terrain(np.full((6, 6), 50.0, dtype=np.float32), cell_size=1.0)
        climate = Climate(terrain, ClimateConfig(equator_y=3.0, equator_temperature=30.0))
        deep_soil = PlantsConfig(
            solar_constant=10.0,
            latitude_tilt=0.02,
            min_growth_temperature=0.0,
            optimal_growth_temperature=25.0,
            max_growth_temperature=45.0,
            nutrient_per_biomass=0.1,
            initial_soil_nutrients=1.0e9,
            senescence_rate=0.05,
            soil_diffusivity=0.0,
            saturation_accumulation=50.0,
            max_rooting_depth=0.5,
            forage_diffusion=DiffusionConfig(range=4.0, climb_penalty=0.5),
        )
        field = Plants(terrain, climate, Water.generate(terrain), deep_soil)
        reference = field.potential_growth.max() / deep_soil.senescence_rate
        for _ in range(400):
            field.grow()

        assert field.biomass.max() == pytest.approx(reference, rel=1e-3)

    def test_carrion_reads_full_at_what_one_strike_can_leave(self):
        """`strike_power`, not a whole body: scaled to one, the brightest cell of a settled world
        rendered at 13% and the layer looked empty for a mechanic that was running (#179)."""
        session = session_on(founders=12, seed=1)

        assert session.field("carrion").reference == pytest.approx(
            session._world.config.predation.strike_power
        )

    def test_soil_reads_full_at_the_starting_per_cell_pool(self):
        session = session_on(founders=12, seed=1)

        assert session.field("soil_nutrients").reference == pytest.approx(
            session._world.config.plants.initial_soil_nutrients
        )

    def test_the_reference_does_not_move_when_the_field_does(self):
        session = session_on(founders=12, seed=1)
        before = session.field("biomass").reference

        session._world.plants.biomass[:] = 0.0

        assert session.field("biomass").reference == before

    def test_every_offered_layer_has_a_reference(self):
        session = session_on(founders=12, seed=1)

        for layer in api.FIELD_LAYERS:
            view = session.field(layer)
            assert view.reference > view.low

    def test_temperature_runs_from_the_coolest_to_the_hottest_of_the_year(self):
        """Zero means nothing for a temperature, so its scale needs a low end of its own, and a
        fixed one, or summer and winter would be drawn alike."""
        session = session_on(founders=12, seed=1)
        climate = session._world.climate
        view = session.field("temperature")
        year = session._world.config.climate.seasons.year_length
        summer_and_winter = [climate.field_at(year // 4), climate.field_at(3 * year // 4)]

        assert view.low <= min(field.min() for field in summer_and_winter) + 1.0
        assert view.reference >= max(field.max() for field in summer_and_winter) - 1.0
        climate.advance_to(year // 2)
        assert session.field("temperature").low == view.low


class TestField:
    def test_a_layer_reads_its_grid_from_the_service_that_owns_it(self):
        """Carrion does not live on `Plants`, which is why the source is a table."""
        session = session_on(founders=12, seed=1)
        world = session._world
        world.carrion.mass[3, 3] = 9.0

        assert np.array_equal(session.field("carrion").values.to_numpy(), world.carrion.mass)
        assert np.array_equal(session.field("biomass").values.to_numpy(), world.plants.biomass)

    def test_the_scent_layer_is_the_strength_of_the_whole_reading(self):
        """Whatever it smells of: one channel of eight means nothing alone (§2.5)."""
        session = session_on(founders=12, seed=1)
        air = session._world.scent.field.concentration
        air[:] = 0.0
        air[0, 2, 2], air[5, 2, 2] = 3.0, -4.0

        scent = session.field("scent").values.to_numpy()
        assert scent[2, 2] == pytest.approx(5.0)
        assert scent.sum() == pytest.approx(5.0)

    def test_an_unknown_layer_is_refused(self):
        with pytest.raises(ValueError, match="unknown field"):
            session_on(founders=12, seed=1).field("nutrient_soup")


class TestInspect:
    def test_it_reports_the_animal_it_was_asked_about(self):
        session = session_on()
        session.advance(5)
        some_id = int(session.frame().ids.to_numpy()[0])
        row = row_of(session, some_id)

        report = session.inspect(some_id)

        assert report.id == some_id
        assert report.species == int(session._world.store.species_id[row])
        assert report.energy == pytest.approx(float(session._world.store.energy[row]))
        assert report.upkeep > 0.0
        assert report.top_speed > 0.0
        assert 0.0 < report.pace <= 1.0

    def test_every_drive_appears_largest_first(self):
        """"62% of that heading was hunger" says more than a winner's name (#114)."""
        session = session_on()
        session.advance(2)
        report = session.inspect(int(session.frame().ids.to_numpy()[0]))

        names = [share.name for share in report.drives]
        contributions = [share.contribution for share in report.drives]
        assert set(names) == set(session._world.behaviour.drive_names)
        assert contributions == sorted(contributions, reverse=True)

    def test_every_gene_is_read_both_ways(self):
        session = session_on()
        report = session.inspect(int(session.frame().ids.to_numpy()[0]))

        assert [gene.name for gene in report.genes] == list(session.describe().gene_names)

    def test_a_gestating_young_reports_its_gestation_clock(self):
        session = session_on()
        some_id = int(session.frame().ids.to_numpy()[0])
        session._world.store.age[row_of(session, some_id)] = -14

        assert session.inspect(some_id).age == -14

    def test_a_dead_animal_is_nobody_rather_than_a_corpse(self):
        """`release` leaves a row's columns untouched (#119), so a freed row still reads like an
        animal. By id, a dead one is simply gone."""
        session = session_on()
        some_id = int(session.frame().ids.to_numpy()[0])
        session._world.store.release(np.array([some_id], dtype=np.int64))

        assert session.inspect(some_id) is None

    def test_the_free_row_marker_is_not_an_animal(self):
        """A free row's id reads -1, so a lookup by id alone would describe a free row."""
        session = session_on()
        session._world.store.release(session.frame().ids.to_numpy()[:1])

        assert session.inspect(-1) is None


class TestInterventions:
    def test_a_quote_names_the_price_the_boundary_then_charges(self):
        session = session_on(founders=60, seed=1)
        cull = CullRequest(species_id=0, count=3)
        quote = session.quote(cull)

        session.request(cull)
        session.advance(1)

        record = session.ledger().records[-1]
        assert quote.refusal is None
        assert record.refusal is None
        assert record.cost == quote.cost

    def test_a_quote_gives_the_refusal_the_boundary_then_records(self):
        """§2.7: a cull may never take a species below the world's guard (#28)."""
        session = session_on(founders=30, seed=1)
        greedy = CullRequest(species_id=0, count=25)
        quote = session.quote(greedy)

        session.request(greedy)
        session.advance(1)

        assert quote.refusal is not None
        assert session.ledger().records[-1].refusal == quote.refusal

    def test_the_cull_guard_is_the_worlds_and_a_client_is_told_it(self):
        """#28, decision 2: the request carries no floor, so the world's is the only one, and
        `describe()` says what it is so a client can offer only culls that will land."""
        session = session_on(founders=60, seed=1)
        guard = session.describe().cull_survivors
        born = next(report.living for report in session.species() if report.id == 0)

        assert guard == session._world.config.cull.survivors == 20
        assert session.quote(CullRequest(species_id=0, count=born - guard)).refusal is None
        assert session.quote(CullRequest(species_id=0, count=born - guard + 1)).refusal is not None

    def test_a_quote_charges_nothing(self):
        session = session_on(founders=60, seed=1)
        before = session.ledger()

        session.quote(FenceRequest(1.0, 1.0, 20.0, 20.0))

        assert session.ledger() == before

    def test_a_requested_fence_stands_after_the_next_boundary(self):
        session = session_on(founders=20, seed=1)
        session.request(FenceRequest(10.0, 10.0, 30.0, 30.0))

        assert not session.barriers().blocked_north.to_numpy().any()
        session.advance(1)
        assert session.barriers().blocked_north.to_numpy().any()
        assert session.ledger().records[-1].name == "fence"

    def test_the_fewest_hunters_is_the_worlds_and_a_client_is_told_it(self):
        session = session_on(founders=60, seed=1)
        fewest = session.describe().species_minimum

        assert session.quote(IntroduceRequest(species_id=0, count=fewest)).refusal is None
        assert session.quote(IntroduceRequest(species_id=0, count=fewest - 1)).refusal is not None

    def test_introduced_hunters_are_a_new_species_and_not_a_split(self):
        """#164: the lineage says the player put them there, and the split count leaves them out."""
        session = session_on(founders=60, seed=1)
        request = IntroduceRequest(species_id=0, count=20)
        quote = session.quote(request)

        session.request(request)
        session.advance(1)

        record = session.ledger().records[-1]
        hunters = session.species()[1]
        assert quote.refusal is None and record.refusal is None
        assert record.name == "hunters" and record.cost == quote.cost
        assert (hunters.parent, hunters.founders, hunters.introduced) == (0, 20, True)
        assert session.status().splits == 0

    def test_a_razing_shows_the_wire_it_will_take_down_and_then_takes_it_down(self):
        """#376: the player sees which fence they chose, and pays half what it cost to build."""
        session = session_on(founders=20, seed=1)
        fence = FenceRequest(10.0, 10.0, 30.0, 30.0)
        built_for = session.quote(fence).cost
        session.request(fence)
        session.advance(1)
        standing = session.barriers()

        quote = session.quote(RazeRequest(20.0, 20.0))
        session.request(RazeRequest(20.0, 20.0))
        session.advance(1)

        assert quote.refusal is None and quote.wire == standing
        assert quote.cost == built_for / 2
        record = session.ledger().records[-1]
        assert (record.name, record.refusal, record.cost) == ("fence removal", None, quote.cost)
        assert not session.barriers().blocked_north.to_numpy().any()
        assert not session.barriers().blocked_west.to_numpy().any()

    def test_only_a_razing_that_would_happen_shows_a_wire(self):
        session = session_on(founders=20, seed=1)
        assert session.quote(RazeRequest(20.0, 20.0)).wire is None
        assert session.quote(FenceRequest(10.0, 10.0, 30.0, 30.0)).wire is None

    def test_something_that_is_not_a_request_is_refused(self):
        with pytest.raises(TypeError, match="not a request"):
            session_on(founders=20).request("cull everything")


class TestSpecies:
    """#314: the lineage list a client draws, and the names the player gives it."""

    def split_off(self, session, count=12):
        from core.genetics.speciation import split
        from core.selection import Selection

        world = session._world
        rows = np.flatnonzero(world.store.alive & (world.store.age >= 0))[:count]
        return split(
            world.genetics,
            world.speciation.lineage,
            Selection.from_indices(rows, world.store.capacity),
            tick=world.loop.tick_count,
        )

    def test_a_founding_species_has_no_parent_and_holds_everyone(self):
        session = session_on(founders=30)

        (only,) = session.species()

        assert only == api.SpeciesReport(
            id=0, name=None, parent=None, split_tick=None, founders=None,
            introduced=False, living=30,
        )

    def test_a_split_is_listed_after_its_parent_with_when_and_from_how_many(self):
        session = session_on(founders=30)
        session.advance(4)
        daughter = self.split_off(session, count=12)

        parent, child = session.species()

        assert child.id == daughter
        assert (child.parent, child.split_tick, child.founders) == (0, 4, 12)
        assert parent.living + child.living == session.status().living

    def test_the_status_counts_the_splits(self):
        session = session_on(founders=30)
        assert session.status().splits == 0

        self.split_off(session)

        assert session.status().splits == 1

    def test_a_name_is_applied_at_once_and_trimmed(self):
        session = session_on(founders=30)

        named = session.name(api.SpeciesNameRequest(species_id=0, name="  Grazers "))

        assert named.name == "Grazers"
        assert session.species()[0].name == "Grazers"

    @pytest.mark.parametrize(
        ("species_id", "name", "message"),
        [(7, "Ghosts", "no species 7"), (0, "   ", "blank"), (0, "x" * 41, "at most 40")],
    )
    def test_a_bad_name_is_refused(self, species_id, name, message):
        with pytest.raises(ValueError, match=message):
            session_on(founders=30).name(api.SpeciesNameRequest(species_id=species_id, name=name))

    def test_names_survive_a_save_and_a_load_rolls_them_back(self, tmp_path):
        """A restore brings back names from the snapshot's moment, not the latest ones."""
        session = session_on(founders=30)
        session.name(api.SpeciesNameRequest(species_id=0, name="Grazers"))
        path = session.save(str(tmp_path / "slot.npz"))
        session.name(api.SpeciesNameRequest(species_id=0, name="Renamed later"))

        session.load(path)

        assert session.species()[0].name == "Grazers"


class TestScenario:
    """#317: the scenario a world was founded with, and its goal, read afresh on every call."""

    def test_a_sandbox_world_has_none(self):
        assert session_on(founders=20).scenario() is None

    def test_the_report_carries_the_scenarios_own_words_and_an_open_goal(self):
        from worlds import SCENARIOS

        session = session_on(founders=20, scenario="first-split")
        session.advance(20)

        report = session.scenario()
        written = SCENARIOS["first-split"]

        assert (report.title, report.goal_text, report.briefing) == (
            written.title,
            written.goal_text,
            written.briefing,
        )
        assert report.outcome == "open"
        assert report.parent is None and report.resolved_tick is None

    def test_a_scenario_changes_nothing_the_world_does(self):
        """It is layered on the sandbox (§2.7), so the same seed runs the same world with or
        without one."""
        sandbox = session_on(founders=20, seed=5)
        playing = session_on(founders=20, seed=5, scenario="first-split")
        sandbox.advance(30)
        playing.advance(30)

        np.testing.assert_array_equal(sandbox.frame().x.to_numpy(), playing.frame().x.to_numpy())


class TestATickThatRaisesStopsTheWorld:
    """#333: a tick that raised partway may have left columns half-written, so the session stops
    rather than running on from them (§8.7), and says why."""

    def broken(self, monkeypatch, ticks=5):
        session = session_on(founders=20)
        session.advance(ticks)

        def raises(_ticks):
            raise RuntimeError("a system broke")

        monkeypatch.setattr(session._world.loop, "advance", raises)
        return session

    def test_the_error_reaches_whoever_advanced(self, monkeypatch):
        session = self.broken(monkeypatch)

        with pytest.raises(RuntimeError, match="a system broke"):
            session.advance(1)

    def test_the_status_says_the_world_stopped_and_why(self, monkeypatch):
        session = self.broken(monkeypatch)
        assert session.status().failure is None

        with pytest.raises(RuntimeError):
            session.advance(1)

        assert session.status().failure == "RuntimeError: a system broke"
        assert session.status().tick == 5

    def test_nothing_changes_or_saves_a_stopped_world(self, monkeypatch, tmp_path):
        """Not even a snapshot: one saved now would replace the last good one with a world that
        may be half-written."""
        session = self.broken(monkeypatch)
        with pytest.raises(RuntimeError):
            session.advance(1)

        for call in (
            lambda: session.advance(1),
            lambda: session.request(CullRequest(species_id=0, count=2)),
            lambda: session.name(api.SpeciesNameRequest(species_id=0, name="Grazers")),
            lambda: session.save(str(tmp_path / "late.npz")),
            lambda: session.load(str(tmp_path / "late.npz")),
        ):
            with pytest.raises(Refused, match="stopped at tick 5: RuntimeError: a system broke"):
                call()
        assert not (tmp_path / "late.npz").exists()

    def test_a_stopped_world_can_still_be_read(self, monkeypatch):
        """What it looked like when it stopped is what a player wants to see next."""
        session = self.broken(monkeypatch)
        with pytest.raises(RuntimeError):
            session.advance(1)

        assert session.frame().ids.shape == (session.status().living,)
        assert session.quote(CullRequest(species_id=0, count=2)).cost > 0


class TestTraits:
    """#157, #369: what a population's bodies look like, not only how many there are."""

    def test_every_living_animal_is_counted_once_in_every_trait(self):
        session = session_on()
        session.advance(30)
        report = session.traits()

        assert report.tick == 30
        assert [trait.name for trait in report.traits] == list(session.describe().gene_names)
        for trait in report.traits:
            assert sum(map(sum, trait.counts)) == session.status().living

    def test_the_mean_is_the_one_the_history_records(self):
        """The client compares the two, so they must be one quantity."""
        session = session_on()
        session.advance(20)
        sample = session.history()[-1]

        assert sample.tick == 20
        assert [t.mean for t in session.traits().traits] == pytest.approx(
            sample.expressed_mean, rel=1e-4
        )

    def test_the_bins_place_each_species_on_one_shared_axis(self):
        session = session_on()
        world = session._world
        rows = np.flatnonzero(world.store.alive & (world.store.age >= 0))
        daughter = world.species.derive(0)
        world.store.species_id[rows[:10]] = daughter
        speed = session.describe().gene_names.index("speed")
        values = world.genetics.heritable_at(rows)[:, speed].astype(np.float64)

        report = session.traits()
        trait = report.traits[speed]

        assert report.species == (0, daughter)
        for row, mine in zip(trait.counts, (values[10:], values[:10])):
            expected, _ = np.histogram(mine, bins=len(row), range=(trait.low, trait.high))
            assert list(row) == expected.tolist()

    def test_an_empty_world_has_no_distributions(self):
        session = session_on(founders=3)
        session._world.store.release(session.frame().ids.to_numpy())

        assert session.traits().traits == ()
        assert session.clusters().x.shape == (0,)


class TestClusters:
    """#369: the space species split in."""

    def test_it_lines_up_with_the_frame(self):
        session = session_on()
        view, frame = session.clusters(), session.frame()

        assert np.array_equal(view.ids.to_numpy(), frame.ids.to_numpy())
        assert np.array_equal(view.species.to_numpy(), frame.species.to_numpy())
        assert 0.0 < view.shown <= 1.0

    def test_two_populations_apart_in_scent_are_apart_in_the_picture_by_as_much(self):
        """Distances are the split check's own, so a gap can be read against `split_gap`."""
        session = session_on(founders=60)
        world = session._world
        rows = np.flatnonzero(world.store.alive)
        columns = world.speciation.columns
        world.store.genes[np.ix_(rows[:30], columns)] = 0.0
        world.store.genes[np.ix_(rows[30:], columns)] = 1.0
        mutability = world.genetics.expression.mutability_index
        world.store.genes[rows, mutability] = 0.1

        view = session.clusters()
        x, group = view.x.to_numpy(), view.group.to_numpy()

        # Eight genes, each 1.0 apart, in steps of 0.1.
        assert abs(x[0] - x[-1]) == pytest.approx(8**0.5 / 0.1, rel=1e-3)
        assert len(set(group[:30])) == 1 and set(group[:30]) != set(group[30:])
        assert view.shown == pytest.approx(1.0)

    def test_looking_changes_nothing(self):
        looked, alone = session_on(), session_on()
        for _ in range(3):
            looked.advance(10)
            looked.traits()
            looked.clusters()
        alone.advance(30)

        assert np.array_equal(looked.frame().x.to_numpy(), alone.frame().x.to_numpy())
