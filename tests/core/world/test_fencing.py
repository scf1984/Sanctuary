"""Fences: edges nothing crosses, and the isolation that falls out (#27).

The last class is the one that matters and it is statistical (§6, §8.1): a fence that *mostly*
holds is not a fence, and the two ways it leaked before it worked were both invisible to unit
assertions — the walk stepping clean over a cell edge in the middle of a segment, and an animal
landing exactly on the line and indexing to the far side of it.
"""

import numpy as np
import pytest

from worlds.demo import build_demo_world
from core.genetics.registry import Unit
from core.selection import Selection
from core.world.barriers import WIRE_MARGIN, Barriers
from core.world.diffusion import CostAwareDiffusion, DiffusionConfig
from core.world.fence import Fence, Raze
from core.world.terrain import Terrain


def flat(size=21):
    return Terrain(np.zeros((size, size), dtype=np.float32), cell_size=1.0)


def at(*points):
    return (
        np.array([p[0] for p in points], dtype=np.float64),
        np.array([p[1] for p in points], dtype=np.float64),
    )


class TestABarrierIsAnEdge:
    def test_a_new_world_is_unfenced(self):
        barriers = Barriers(flat())

        assert not barriers.any_blocked

    def test_enclosing_blocks_the_perimeter_and_not_the_interior(self):
        """Blocking the area would not pen a herd, it would freeze each animal in its own cell."""
        barriers = Barriers(flat())

        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        # 5 cells a side: 5 north edges top, 5 south, 5 west, 5 east.
        assert int(barriers.blocked_north.sum() + barriers.blocked_west.sum()) == 20
        assert not barriers.blocked_north[7, 7]
        assert not barriers.blocked_west[7, 7]

    def test_a_rectangle_thinner_than_a_cell_blocks_nothing(self):
        barriers = Barriers(flat())

        assert barriers.enclose(5.0, 5.0, 5.2, 9.0) == 0
        assert not barriers.any_blocked

    def test_the_same_edge_written_twice_is_one_edge(self):
        """A cell's south edge is its neighbour's north, so there is no second place to hold the
        fact and no way for two places to disagree."""
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)
        once = int(barriers.blocked_north.sum() + barriers.blocked_west.sum())

        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        assert int(barriers.blocked_north.sum() + barriers.blocked_west.sum()) == once

    def test_clearing_takes_every_fence_down(self):
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        barriers.clear()

        assert not barriers.any_blocked

    def test_every_edit_bumps_the_revision(self):
        """What a cached derivation compares against. A stamp a writer must remember to set is one
        that is eventually not set, and the failure is silent — the field keeps routing through a
        fence that is standing (§8.7)."""
        barriers = Barriers(flat())
        start = barriers.revision

        barriers.enclose(5.0, 5.0, 10.0, 10.0)
        barriers.clear()

        assert barriers.revision == start + 2


class TestCrossingQuery:
    def test_a_move_inside_one_cell_crosses_nothing(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True

        assert not barriers.crossing_blocked(*at((5.6, 5.5)), *at((5.9, 5.5)))[0]

    def test_a_move_across_a_blocked_edge_is_blocked(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True

        assert barriers.crossing_blocked(*at((5.9, 5.5)), *at((6.1, 5.5)))[0]

    def test_a_move_across_an_open_edge_is_not(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True

        assert not barriers.crossing_blocked(*at((7.9, 5.5)), *at((8.1, 5.5)))[0]

    def test_a_diagonal_is_blocked_if_either_component_edge_is(self):
        """A fence corner has no gap in it; permitting the diagonal would let animals leak through
        the join one at a time."""
        barriers = Barriers(flat())
        barriers.blocked_north[6, :] = True

        assert barriers.crossing_blocked(*at((5.9, 5.9)), *at((6.1, 6.1)))[0]


def ray(start, heading, distance):
    """`Barriers.reach`'s arguments for rays from `start` along each of `heading`."""
    heading = np.atleast_1d(np.asarray(heading, dtype=np.float64))
    x = np.full(heading.shape, float(start[0]))
    y = np.full(heading.shape, float(start[1]))
    return x, y, np.cos(heading), np.sin(heading), np.full(heading.shape, float(distance))


def first_blocked_crossing(barriers, x, y, unit_x, unit_y, distance, spacing=1e-4):
    """The obvious answer, one tiny step at a time: how far a ray goes before it first steps from
    one cell to another across a blocked edge, or None if it never does."""
    t = np.arange(0.0, distance + spacing, spacing)
    t[-1] = distance
    px, py = x + unit_x * t, y + unit_y * t
    blocked = barriers.crossing_blocked(px[:-1], py[:-1], px[1:], py[1:])
    hits = np.flatnonzero(blocked)
    return None if hits.size == 0 else float(t[hits[0] + 1])


class TestHowFarARayGets:
    """`Barriers.reach`: the one answer to "where along this straight line does the wire stop a
    body", read by `Movement` to stop an animal and by `Behaviour` to place a candidate (#278)."""

    def test_an_unfenced_world_lets_every_ray_run_its_full_length(self):
        barriers = Barriers(flat())

        x, y, ux, uy, distance = ray((5.5, 5.5), np.linspace(0.0, 6.0, 7), 4.0)

        assert np.array_equal(barriers.reach(x, y, ux, uy, distance), distance)

    def test_a_ray_into_the_wire_stops_a_margin_short_of_it(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True  # the wire at x = 6
        barriers.revision += 1

        free = barriers.reach(*ray((4.5, 5.5), 0.0, 4.0))

        assert free[0] == pytest.approx(1.5 - WIRE_MARGIN, abs=1e-12)

    def test_a_ray_that_ends_short_of_the_wire_is_untouched(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True
        barriers.revision += 1

        assert barriers.reach(*ray((4.5, 5.5), 0.0, 1.2))[0] == 1.2

    def test_a_ray_along_the_wire_is_not_stopped_by_it(self):
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True
        barriers.revision += 1

        assert barriers.reach(*ray((5.8, 2.5), np.pi / 2, 4.0))[0] == 4.0

    def test_a_ray_ending_exactly_on_the_wire_is_stopped_short_of_it(self):
        """A point on the line indexes to the cell beyond it, so arriving there is being through."""
        barriers = Barriers(flat())
        barriers.blocked_west[:, 6] = True
        barriers.revision += 1

        free = barriers.reach(*ray((4.5, 5.5), 0.0, 1.5))

        assert free[0] == pytest.approx(1.5 - WIRE_MARGIN, abs=1e-12)

    def test_a_ray_cutting_a_pen_corner_stops_at_its_first_crossing(self):
        """Both ends lie outside the pen, in one region, so comparing regions would let it through;
        its straight path still crosses the wire twice."""
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)  # wires at 5 and 10 on both axes
        # In through the west wire at y = 5.12, out through the south one at x = 5.32.
        heading = -np.pi / 9
        x, y, ux, uy, distance = ray((4.5, 5.3), heading, 2.0)
        assert barriers.same_region(x, y, x + ux * distance, y + uy * distance)[0]

        free = barriers.reach(x, y, ux, uy, distance)

        assert free[0] == pytest.approx(0.5 / np.cos(heading) - WIRE_MARGIN, abs=1e-9)

    @pytest.mark.parametrize("seed", range(4))
    def test_it_agrees_with_stepping_along_the_ray(self, seed):
        """Arbitrary walls and arbitrary rays, against the definition rather than the one shape
        `enclose` draws; the same margin is taken off wherever a wire is met."""
        rng = np.random.default_rng(seed)
        barriers = Barriers(flat(17))
        barriers.blocked_north[...] = rng.random((17, 17)) < 0.2
        barriers.blocked_west[...] = rng.random((17, 17)) < 0.2
        barriers.revision += 1
        n = 40
        # Starts well inside a cell, as a body always is: nowhere within the margin of a line.
        x = np.round(rng.uniform(2.0, 14.0, n)) + 0.75
        y = np.round(rng.uniform(2.0, 14.0, n)) + 0.25
        heading = rng.uniform(0.0, 2.0 * np.pi, n)
        ux, uy = np.cos(heading), np.sin(heading)
        distance = rng.uniform(0.0, 2.0, n)

        free = barriers.reach(x, y, ux, uy, distance)

        stopped = 0
        for i in range(n):
            crossing = first_blocked_crossing(barriers, x[i], y[i], ux[i], uy[i], distance[i])
            if crossing is None:
                assert free[i] == distance[i]
            else:
                stopped += 1
                assert free[i] == pytest.approx(crossing - WIRE_MARGIN, abs=2e-4)
            end = (x[i : i + 1] + ux[i] * free[i], y[i : i + 1] + uy[i] * free[i])
            assert barriers.same_region(x[i : i + 1], y[i : i + 1], *end)[0]
        assert stopped > 0, "no ray met a wire, so the test would pass vacuously"


def slid(barriers, start, end):
    """`Barriers.slide` for one segment from `start` to `end`: (first leg length, stop x, stop y)."""
    first, stop_x, stop_y = barriers.slide(*at(start), *at(end))
    return float(first[0]), float(stop_x[0]), float(stop_y[0])


def wire_at_x_6():
    barriers = Barriers(flat())
    barriers.blocked_west[:, 6] = True
    barriers.revision += 1
    return barriers


class TestSlidingAlongTheWire:
    """`Barriers.slide` (#286, option B): at the first blocked crossing the part of the step normal
    to the wire is dropped and the rest is walked along it, as the world's rim projects a landing
    per axis. The path is two straight legs, start to bend and bend to stop, and both are walked."""

    def test_a_ray_into_the_wire_slides_along_it(self):
        first, stop_x, stop_y = slid(wire_at_x_6(), (4.5, 5.5), (6.5, 7.5))

        # The bend is a margin short of the line *perpendicular to it*, on the ray, and the rest of
        # the step keeps only its component along the wire.
        assert first == pytest.approx((1.5 - WIRE_MARGIN) * np.sqrt(2.0), abs=1e-12)
        assert stop_x == pytest.approx(6.0 - WIRE_MARGIN, abs=1e-12)
        assert stop_y == 7.5

    def test_a_ray_straight_into_the_wire_stops_where_reach_stops_it(self):
        first, stop_x, stop_y = slid(wire_at_x_6(), (4.5, 5.5), (6.5, 5.5))

        assert first == pytest.approx(1.5 - WIRE_MARGIN, abs=1e-12)
        assert stop_x == pytest.approx(6.0 - WIRE_MARGIN, abs=1e-12)
        assert stop_y == 5.5

    def test_a_pen_corner_stops_it(self):
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)  # wires at 5 and 10 on both axes

        _first, stop_x, stop_y = slid(barriers, (9.5, 9.5), (11.0, 10.5))

        assert stop_x == pytest.approx(10.0 - WIRE_MARGIN, abs=1e-12)
        assert stop_y == pytest.approx(10.0 - WIRE_MARGIN, abs=1e-12)

    def test_a_ray_nothing_blocks_is_returned_exactly(self):
        """Bit for bit, so an animal no wire touches moves exactly as in an unfenced world."""
        barriers = wire_at_x_6()
        x, y = at((4.5, 5.5), (7.5, 2.5), (1.5, 1.5))
        end_x, end_y = at((5.8, 7.6), (10.4, 2.7), (1.5, 1.5))

        first, stop_x, stop_y = barriers.slide(x, y, end_x, end_y)

        assert np.array_equal(stop_x, end_x) and np.array_equal(stop_y, end_y)
        assert np.array_equal(first, np.hypot(end_x - x, end_y - y))

    @pytest.mark.parametrize("seed", range(4))
    def test_the_slid_path_never_crosses_a_wire(self, seed):
        """Arbitrary walls and rays: neither leg crosses a blocked edge, the bend lies on the ray,
        the second leg runs along one axis, and the stop is in the start's region."""
        rng = np.random.default_rng(seed)
        barriers = Barriers(flat(17))
        barriers.blocked_north[...] = rng.random((17, 17)) < 0.2
        barriers.blocked_west[...] = rng.random((17, 17)) < 0.2
        barriers.revision += 1
        n = 60
        x = np.round(rng.uniform(2.0, 14.0, n)) + 0.75
        y = np.round(rng.uniform(2.0, 14.0, n)) + 0.25
        heading = rng.uniform(0.0, 2.0 * np.pi, n)
        length = rng.uniform(0.0, 2.0, n)
        ux, uy = np.cos(heading), np.sin(heading)

        first, stop_x, stop_y = barriers.slide(x, y, x + ux * length, y + uy * length)

        bend_x, bend_y = x + ux * first, y + uy * first
        slides = 0
        for i in range(n):
            leg = np.hypot(stop_x[i] - bend_x[i], stop_y[i] - bend_y[i])
            assert first[i] <= length[i] + 1e-12
            assert first_blocked_crossing(barriers, x[i], y[i], ux[i], uy[i], first[i]) is None
            if leg > 1e-12:
                slides += 1
                along_one_axis = min(abs(stop_x[i] - bend_x[i]), abs(stop_y[i] - bend_y[i]))
                assert along_one_axis < 1e-12
                lx, ly = (stop_x[i] - bend_x[i]) / leg, (stop_y[i] - bend_y[i]) / leg
                assert first_blocked_crossing(barriers, bend_x[i], bend_y[i], lx, ly, leg) is None
            stop = at((stop_x[i], stop_y[i]))
            assert barriers.same_region(x[i : i + 1], y[i : i + 1], *stop)[0]
        assert slides > 0, "no ray slid, so the test would pass vacuously"


def flood_fill_regions(blocked_north, blocked_west):
    """The obvious labelling, one cell at a time: what `Barriers.regions` must agree with."""
    rows, cols = blocked_north.shape
    labels = np.full((rows, cols), -1, dtype=np.int64)
    count = 0
    for start in range(rows * cols):
        if labels.flat[start] >= 0:
            continue
        stack = [divmod(start, cols)]
        labels.flat[start] = count
        while stack:
            r, c = stack.pop()
            steps = (
                (r - 1, c, r > 0 and not blocked_north[r, c]),
                (r + 1, c, r + 1 < rows and not blocked_north[r + 1, c]),
                (r, c - 1, c > 0 and not blocked_west[r, c]),
                (r, c + 1, c + 1 < cols and not blocked_west[r, c + 1]),
            )
            for nr, nc, open_edge in steps:
                if open_edge and labels[nr, nc] < 0:
                    labels[nr, nc] = count
                    stack.append((nr, nc))
        count += 1
    return labels, count


class TestSealedRegions:
    """A fence seals what it surrounds, so the grid falls into regions nothing crosses between
    (#169). Every drive reads the labels, through which candidates an animal can reach."""

    def test_an_unfenced_world_is_one_region(self):
        barriers = Barriers(flat())

        assert barriers.n_regions == 1
        assert not barriers.regions.any()

    def test_a_pen_is_its_own_region(self):
        barriers = Barriers(flat())

        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        regions = barriers.regions
        assert barriers.n_regions == 2
        # The rectangle covers cells [5, 10) on both axes (`enclose`'s half-open rule).
        assert len(np.unique(regions[5:10, 5:10])) == 1
        assert regions[7, 7] != regions[7, 4]
        assert regions[7, 7] != regions[4, 7]
        assert regions[7, 4] == regions[15, 15] == regions[0, 0] == 0

    def test_two_pens_are_two_regions_and_the_outside_a_third(self):
        barriers = Barriers(flat())

        barriers.enclose(2.0, 2.0, 6.0, 6.0)
        barriers.enclose(12.0, 12.0, 18.0, 18.0)

        assert barriers.n_regions == 3
        assert barriers.regions[3, 3] != barriers.regions[14, 14]

    def test_a_fence_with_a_gap_does_not_divide_anything(self):
        """An animal can walk round the end of it, so both sides are one place."""
        barriers = Barriers(flat())

        barriers.blocked_west[:15, 9] = True
        barriers.revision += 1

        assert barriers.n_regions == 1

    def test_corners_do_not_leak(self):
        """Two pens meeting only at a corner stay apart: connectivity is through edges, as
        `Movement` crosses them one at a time."""
        barriers = Barriers(flat())

        barriers.enclose(2.0, 2.0, 6.0, 6.0)
        barriers.enclose(6.0, 6.0, 10.0, 10.0)

        assert barriers.n_regions == 3
        assert barriers.regions[5, 5] != barriers.regions[6, 6]

    def test_the_labels_follow_every_edit(self):
        """Recomputed on `revision`, so a fence taken down rejoins the world."""
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)
        assert barriers.n_regions == 2

        barriers.clear()

        assert barriers.n_regions == 1
        assert not barriers.regions.any()

    def test_the_labels_are_read_only(self):
        """Every reader shares one array until the next fence edit."""
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        with pytest.raises(ValueError):
            barriers.regions[0, 0] = 1

    @pytest.mark.parametrize("seed", range(6))
    def test_the_labels_agree_with_a_flood_fill(self, seed):
        """Arbitrary walls, not only rectangles, so the sweeps are checked against the definition
        rather than against the one shape `enclose` draws."""
        rng = np.random.default_rng(seed)
        barriers = Barriers(flat(17))
        barriers.blocked_north[...] = rng.random((17, 17)) < 0.35
        barriers.blocked_west[...] = rng.random((17, 17)) < 0.35
        barriers.blocked_north[0, :] = False
        barriers.blocked_west[:, 0] = False
        barriers.revision += 1

        expected, count = flood_fill_regions(barriers.blocked_north, barriers.blocked_west)

        assert barriers.n_regions == count
        assert np.array_equal(barriers.regions, expected)

    def test_each_region_knows_its_bounding_box(self):
        """What each region's scent field is spread over (#139): a pen's box is the pen, and the
        outside's is the whole grid."""
        barriers = Barriers(flat())
        assert barriers.region_boxes.tolist() == [[0, 21, 0, 21]]

        barriers.enclose(5.0, 6.0, 10.0, 12.0)

        pen = barriers.regions[8, 7]
        assert barriers.region_boxes[pen].tolist() == [6, 12, 5, 10]
        assert barriers.region_boxes[0].tolist() == [0, 21, 0, 21]

    def test_same_region_compares_the_cells_two_points_lie_in(self):
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)

        inside, outside, also_inside = (7.5, 7.5), (3.5, 7.5), (9.9, 5.5)

        assert barriers.same_region(*at(inside, inside), *at(also_inside, outside)).tolist() == [
            True,
            False,
        ]


class TestPerceptionRoutesAround:
    """Why a fence is an intervention rather than a multiplier (§2.5). The operator is a walk over
    the neighbour graph, so what arrives behind a barrier is only what came round the end of it —
    nothing here attenuates, an edge is simply not there."""

    def field(self, barriers):
        return CostAwareDiffusion(flat(), DiffusionConfig(range=6.0, climb_penalty=0.5), barriers)

    def source(self):
        source = np.zeros((21, 21), dtype=np.float32)
        source[10, 7] = 100.0
        return source

    def test_a_sealed_pen_receives_nothing_from_outside(self):
        """Exactly nothing: with no sequence of open edges from the source, a cell in the pen only
        ever averages zeros. This test once allowed five parts in a million and called that
        round-off; it was the east-west wires leaking (#289)."""
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        unfenced = diffusion.spread(self.source())[10, 11]
        assert unfenced > 0.0

        barriers.enclose(9.0, 1.0, 14.0, 21.0)

        assert diffusion.spread(self.source())[10, 11] == 0.0

    def test_the_field_is_rebuilt_when_a_fence_goes_up(self):
        """On a revision comparison rather than an invalidation call, so nothing has to remember."""
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        diffusion.spread(self.source())

        barriers.enclose(9.0, 1.0, 14.0, 21.0)
        diffusion.spread(self.source())

        assert diffusion._built_for_revision == barriers.revision

    def test_taking_the_fence_down_restores_what_was_there(self):
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        before = diffusion.spread(self.source())
        barriers.enclose(9.0, 1.0, 14.0, 21.0)
        diffusion.spread(self.source())

        barriers.clear()

        assert diffusion.spread(self.source()) == pytest.approx(before)

    def test_a_fence_that_does_not_seal_is_walked_around(self):
        """The point of a neighbour-graph walk: a signal reaches the far side by going round the
        end, so a gap in a fence is a gap rather than an attenuation."""
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        unfenced = diffusion.spread(self.source())[18, 11]
        barriers.blocked_west[:15, 9] = True
        barriers.revision += 1

        behind = diffusion.spread(self.source())[18, 11]

        assert 0.0 < behind < unfenced

    @pytest.mark.parametrize("source_row, far_rows", [(9, np.s_[10:]), (10, np.s_[:10])])
    def test_nothing_crosses_an_east_west_wire_even_from_the_row_touching_it(
        self, source_row, far_rows
    ):
        """From either side. The wire's own edge once stayed open, so whatever stood beside it
        crossed, and standing crop stands beside nearly every wire (#289)."""
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        barriers.blocked_north[10, :] = True
        barriers.revision += 1
        source = np.zeros((21, 21), dtype=np.float32)
        source[source_row, :] = 100.0

        assert diffusion.spread(source)[far_rows].max() == 0.0

    def test_the_rows_beside_an_east_west_wire_still_hear_their_own_side(self):
        """The same defect from the other end: both rows beside the wire read as empty."""
        barriers = Barriers(flat())
        diffusion = self.field(barriers)
        barriers.blocked_north[10, :] = True
        barriers.revision += 1
        source = np.zeros((21, 21), dtype=np.float32)
        source[8, :] = 100.0

        assert diffusion.spread(source)[9, 10] > 0.0

    def test_a_wire_does_the_same_along_either_axis(self):
        """On flat ground the two axes are one operator, so a field and its mirror must agree."""
        along_x, along_y = Barriers(flat()), Barriers(flat())
        along_x.blocked_west[:, 10] = True
        along_x.revision += 1
        along_y.blocked_north[10, :] = True
        along_y.revision += 1
        source = np.zeros((21, 21), dtype=np.float32)
        source[6, 8] = 100.0

        read_x = self.field(along_x).spread(source)
        read_y = self.field(along_y).spread(source.T)

        assert read_x == pytest.approx(read_y.T, abs=1e-5)


class TestMovementRefusesRatherThanPays:
    """A ridge is expensive and a fence is impassable, and that distinction is deliberate: priced
    instead of refused, a fence would be a very steep hill a desperate animal crosses."""

    def walker(self, x):
        world = build_demo_world(seed=1, n_entities=4)
        world.barriers.blocked_west[:, 21] = True
        world.barriers.revision += 1
        living = Selection.from_mask(world.store.alive & (world.store.age >= 0))
        rows = living.to_indices()
        world.store.x[rows] = x
        world.store.y[rows] = 30.5
        world.store.energy[rows] = 5000.0
        world.store.velocity_x[rows] = 0.0
        world.store.velocity_y[rows] = 0.0
        return world, living, rows

    def drive_east(self, world, living, rows, ticks):
        target_x = np.full(rows.size, 60.5)
        target_y = np.full(rows.size, 30.5)
        for _ in range(ticks):
            world.movement.step(living, target_x, target_y, np.full(rows.size, 5.0))

    def test_an_animal_walks_up_to_the_fence_and_stops(self):
        world, living, rows = self.walker(18.5)

        self.drive_east(world, living, rows, ticks=8)

        _rows, cols = world.terrain.cell_indices(world.store.x[rows], world.store.y[rows])
        assert set(cols.tolist()) == {20}

    def test_it_stops_short_of_the_line_rather_than_on_it(self):
        """A cell owns the half-open span `[c, c + 1)`, so a position landing exactly on the
        boundary indexes to the cell *beyond* it — and the walk puts an animal exactly there on
        every ordinary pass. Stopping on the line reads as already through."""
        world, living, rows = self.walker(18.5)

        self.drive_east(world, living, rows, ticks=8)

        assert np.all(world.store.x[rows] < 21.0)

    def test_a_candidate_toward_the_wire_is_read_exactly_where_the_walk_stops(self):
        """One crossing finder for both (#278): the option an animal scores is the ground it would
        be standing on, not a point a hair to either side of it."""
        world, living, rows = self.walker(18.5)
        east = np.zeros((rows.size, 1))
        candidate_x, _y = world.behaviour.candidate_positions(living, east)

        self.drive_east(world, living, rows, ticks=8)

        assert candidate_x[:, 0] == pytest.approx(21.0 - WIRE_MARGIN, abs=1e-12)
        assert world.store.x[rows] == pytest.approx(candidate_x[:, 0], abs=1e-5)

    def test_a_step_into_the_wire_slides_along_it(self):
        """The wire is the rim's rule (#286): heading into it at an angle, an animal keeps the part
        of its step along the wire, rather than being held there by a step that goes nowhere."""
        world, living, rows = self.walker(18.5)
        target_x = np.full(rows.size, 60.5)
        target_y = np.full(rows.size, 60.5)
        for _ in range(8):
            world.movement.step(living, target_x, target_y, np.full(rows.size, 5.0))

        assert np.all(world.store.x[rows] < 21.0)
        assert np.all(world.store.x[rows] > 21.0 - 2.0 * WIRE_MARGIN)
        # Stopped dead, as before #286, every one of them stands at y = 32.3.
        assert np.all(world.store.y[rows] > 34.5), "pressed into the wire, not sliding along it"

    def test_a_candidate_at_an_angle_is_read_where_the_step_slides_to(self):
        """What an animal reads and where it goes follow one rule: a step whose displacement is a
        candidate's, from a standstill, lands on that candidate, slid along the wire."""
        world, living, rows = self.walker(19.5)
        heading = np.full((rows.size, 1), np.pi / 6)
        candidate_x, candidate_y = world.behaviour.candidate_positions(living, heading)
        look_ahead = world.behaviour.config.look_ahead
        speed = world.genes.index_of("speed", unit=Unit.LENGTH)
        agility = world.genes.index_of("agility", unit=Unit.LENGTH)
        haste = world.genes.index_of("haste", unit=Unit.DIMENSIONLESS)
        world.store.age[rows] = 0  # no senescent decay, so the speed expressed is the one stored
        world.store.genes[rows, agility] = 1e6
        world.store.genes[rows, haste] = 0.0
        pace = world.movement.pace(living, np.zeros(rows.size))
        world.store.genes[rows, speed] = look_ahead / pace[0]

        world.movement.step(
            living,
            world.store.x[rows] + look_ahead * np.cos(np.pi / 6),
            world.store.y[rows] + look_ahead * np.sin(np.pi / 6),
            np.zeros(rows.size),
        )

        assert candidate_x[:, 0] == pytest.approx(21.0 - WIRE_MARGIN, abs=1e-12)
        assert world.store.x[rows] == pytest.approx(candidate_x[:, 0], abs=1e-5)
        assert world.store.y[rows] == pytest.approx(candidate_y[:, 0], abs=1e-5)

    def test_it_is_not_charged_for_the_crossing_it_did_not_make(self):
        """Refused, not priced. An animal that paid to cross a fence would empty its pool against
        the wire and die there, so a fence would read as a killing field rather than a boundary."""
        world, living, rows = self.walker(18.5)
        self.drive_east(world, living, rows, ticks=8)
        settled = world.store.energy[rows].copy()

        self.drive_east(world, living, rows, ticks=4)

        assert world.store.energy[rows] == pytest.approx(settled, rel=1e-4)

    def test_an_unfenced_world_lets_the_same_animal_through(self):
        """The control: without the fence this walk crosses that column easily, so the test above
        is measuring the barrier rather than an animal that could not get there anyway."""
        world, living, rows = self.walker(18.5)
        world.barriers.clear()

        self.drive_east(world, living, rows, ticks=8)

        _rows, cols = world.terrain.cell_indices(world.store.x[rows], world.store.y[rows])
        assert min(cols.tolist()) > 21


class TestTheFenceIntervention:
    def world(self):
        world = build_demo_world(seed=1, n_entities=40)
        world.loop.interventions.balance = 1.0e6
        return world

    def test_building_one_blocks_edges_at_a_tick_boundary(self):
        world = self.world()
        world.loop.interventions.request(Fence(world.barriers, 20.0, 20.0, 40.0, 40.0))
        assert not world.barriers.any_blocked

        world.loop.advance(1)

        assert world.barriers.any_blocked

    def test_it_costs_its_perimeter(self):
        """Scaled rather than flat, or fencing the whole map would be the obviously correct
        opening move."""
        small = Fence(Barriers(flat()), 5.0, 5.0, 10.0, 10.0)
        large = Fence(Barriers(flat()), 5.0, 5.0, 15.0, 15.0)

        assert large.cost() == pytest.approx(2.0 * small.cost())

    def test_a_rectangle_thinner_than_a_cell_is_refused(self):
        world = self.world()

        world.loop.interventions.request(Fence(world.barriers, 20.0, 20.0, 20.5, 40.0))
        world.loop.advance(1)

        assert "at least one cell" in world.loop.interventions.history[-1].refusal
        assert not world.barriers.any_blocked

    def test_a_refused_fence_is_not_charged(self):
        world = self.world()
        before = world.loop.interventions.balance

        world.loop.interventions.request(Fence(world.barriers, 20.0, 20.0, 20.5, 40.0))
        world.loop.advance(1)

        assert world.loop.interventions.balance == pytest.approx(before)

    def test_a_fence_does_not_evict(self):
        """Whoever is inside when it goes up is inside. That is what makes it an isolation rather
        than a round-up, and it is why "did I fence enough of them, with enough food and water" is
        the player's question to get wrong."""
        world = self.world()
        living = Selection.from_mask(world.store.alive & (world.store.age >= 0))
        before = world.store.x[living.to_mask()].copy()

        world.loop.interventions.request(Fence(world.barriers, 20.0, 20.0, 40.0, 40.0))
        world.loop.advance(1)

        assert world.store.x[living.to_mask()].shape == before.shape


def edges(barriers):
    return int(barriers.blocked_north.sum() + barriers.blocked_west.sum())


class TestTakingAPenDown:
    """#376: a point names a pen, and only the wire between it and the land beside it comes down."""

    def test_a_pen_opens_and_nothing_is_left_standing(self):
        barriers = Barriers(flat())
        barriers.enclose(5.0, 5.0, 10.0, 10.0)
        before = barriers.revision

        assert barriers.raze(7.0, 7.0) == 20
        assert not barriers.any_blocked
        assert barriers.n_regions == 1
        assert barriers.revision != before

    def test_another_pen_elsewhere_is_untouched(self):
        barriers, alone = Barriers(flat()), Barriers(flat())
        for each in (barriers, alone):
            each.enclose(12.0, 12.0, 18.0, 18.0)
        barriers.enclose(3.0, 3.0, 8.0, 8.0)

        barriers.raze(5.0, 5.0)

        np.testing.assert_array_equal(barriers.blocked_north, alone.blocked_north)
        np.testing.assert_array_equal(barriers.blocked_west, alone.blocked_west)

    def test_a_pen_sharing_a_side_keeps_it(self):
        """Two pens built against each other share a wire, and it is the other one's too."""
        barriers, alone = Barriers(flat()), Barriers(flat())
        barriers.enclose(3.0, 3.0, 8.0, 8.0)
        for each in (barriers, alone):
            each.enclose(8.0, 3.0, 13.0, 8.0)

        assert barriers.raze(5.0, 5.0) == 15

        np.testing.assert_array_equal(barriers.blocked_north, alone.blocked_north)
        np.testing.assert_array_equal(barriers.blocked_west, alone.blocked_west)

    def test_a_pen_inside_a_pen_opens_into_it(self):
        barriers = Barriers(flat())
        barriers.enclose(2.0, 2.0, 18.0, 18.0)
        outer = edges(barriers)
        barriers.enclose(6.0, 6.0, 10.0, 10.0)

        barriers.raze(7.0, 7.0)

        assert edges(barriers) == outer
        assert barriers.n_regions == 2

    def test_the_outer_pen_comes_down_and_leaves_the_inner(self):
        barriers = Barriers(flat())
        barriers.enclose(2.0, 2.0, 14.0, 14.0)
        barriers.enclose(6.0, 6.0, 10.0, 10.0)

        barriers.raze(3.0, 3.0)

        assert edges(barriers) == 16
        assert barriers.n_regions == 2

    @pytest.mark.parametrize("seed", range(8))
    def test_no_wire_is_ever_left_with_one_region_on_both_sides(self, seed):
        """Overlapping boxes at random, taken down one pen at a time. Each razing joins exactly two
        regions, and wire that divides nothing would block bodies and isolate nobody."""
        rng = np.random.default_rng(seed)
        barriers = Barriers(flat())
        for _ in range(4):
            x0, y0 = rng.integers(0, 14, 2)
            w, h = rng.integers(2, 8, 2)
            barriers.enclose(float(x0), float(y0), float(x0 + w), float(y0 + h))
        while barriers.n_regions > 1:
            regions, count = barriers.regions, barriers.n_regions
            largest = np.bincount(regions.ravel()).argmax()
            rows, cols = np.nonzero(regions != largest)
            pick = rng.integers(0, len(rows))
            assert barriers.raze(cols[pick] + 0.5, rows[pick] + 0.5) > 0
            assert barriers.n_regions == count - 1
            after = barriers.regions
            assert not (barriers.blocked_north[1:] & (after[1:] == after[:-1])).any()
            assert not (barriers.blocked_west[:, 1:] & (after[:, 1:] == after[:, :-1])).any()
        assert not barriers.any_blocked

    def test_open_land_is_not_a_pen(self):
        barriers = Barriers(flat())
        assert "no fence" in Raze(barriers, 7.0, 7.0).refusal()
        barriers.enclose(5.0, 5.0, 10.0, 10.0)
        assert "open land" in Raze(barriers, 1.0, 1.0).refusal()
        assert "outside" in Raze(barriers, -1.0, 7.0).refusal()
        assert Raze(barriers, 7.0, 7.0).refusal() is None

    @pytest.mark.parametrize("corner", [0.0, 5.0])
    def test_it_costs_half_of_building_and_leaves_nothing_even_at_the_rim(self, corner):
        barriers = Barriers(flat())
        built = Fence(barriers, corner, corner, corner + 5.0, corner + 5.0)
        built.apply(None)
        razing = Raze(barriers, corner + 2.0, corner + 2.0)

        assert razing.cost() == built.cost() / 2
        razing.apply(None)
        assert not barriers.any_blocked

    def test_animals_mix_again_once_it_is_down(self):
        world = build_demo_world(seed=1, n_entities=200)
        world.loop.interventions.balance = 1.0e6
        world.loop.interventions.request(Fence(world.barriers, 20.0, 20.0, 60.0, 60.0))
        world.loop.advance(1)
        store = world.store

        def inside():
            rows = store.alive & (store.x > 20) & (store.x < 60) & (store.y > 20) & (store.y < 60)
            return set(store.row_ids()[rows].tolist())

        penned = inside()
        world.loop.interventions.request(Raze(world.barriers, 40.0, 40.0))
        world.loop.debug_checks = True
        world.loop.advance(60)

        assert world.loop.interventions.history[-1].refusal is None
        living = set(store.row_ids()[store.alive].tolist())
        assert (penned & living) - inside(), "someone who was penned has left"


class TestAFencedPopulationStaysFenced:
    """The claim the whole issue rests on, over a run long enough for it to fail.

    Both ways it leaked before were invisible to a unit assertion. The walk sampled only the
    *elevation node* lattice, so a segment stepped clean over a cell edge lying half a cell off it;
    and an animal landing exactly on a boundary indexed to the far cell. Each lost about 15% of a
    pen per hundred ticks while every direct test of the barrier passed.
    """

    def test_nothing_crosses_in_either_direction(self):
        world = build_demo_world(seed=1, n_entities=300)
        world.loop.advance(200)
        width, height = world.terrain.world_width, world.terrain.world_height
        corners = (width * 0.25, height * 0.25, width * 0.75, height * 0.75)
        world.loop.interventions.balance = 1.0e6
        world.loop.interventions.request(Fence(world.barriers, *corners))
        world.loop.advance(1)

        cell = world.terrain.cell_size
        low_col, high_col = (int(np.floor(corners[i] / cell + 0.5)) for i in (0, 2))
        low_row, high_row = (int(np.floor(corners[i] / cell + 0.5)) for i in (1, 3))

        def penned_ids():
            living = world.store.alive & (world.store.age >= 0)
            rows, cols = world.terrain.cell_indices(
                np.clip(world.store.x, 0.0, width), np.clip(world.store.y, 0.0, height)
            )
            inside = living & (cols >= low_col) & (cols < high_col)
            inside &= (rows >= low_row) & (rows < high_row)
            return set(world.store.row_ids()[inside].tolist())

        def living_ids():
            return set(world.store.row_ids()[world.store.alive & (world.store.age >= 0)].tolist())

        penned = penned_ids()
        outsiders = living_ids() - penned
        assert len(penned) > 10, "nothing was fenced in, so the test would pass vacuously"

        world.loop.advance(400)

        alive = living_ids()
        inside_now = penned_ids()
        assert not (penned & alive) - inside_now, "a penned animal got out"
        assert not (outsiders & alive) & inside_now, "an outsider got in"
