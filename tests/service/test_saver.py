"""Saving a served world as it runs (#366): a crash costs the last interval, not the whole world."""

import threading
import time

import pytest

import api
from service import Saver, open_world


@pytest.fixture
def world(tmp_path):
    session, _ = open_world(
        tmp_path, now=0.0, ticks_per_second=1.0, world="demo", seed=4, founders=20
    )
    return session


def reopened(state):
    """The world as a restarted service would find it."""
    return open_world(state, now=0.0, ticks_per_second=1.0)[0]


def saver(session, state, interval=60.0, report=lambda line: None):
    return Saver(session, threading.Lock(), state, interval, report)


def test_a_save_holds_what_the_player_has_done(world, tmp_path):
    keeper = saver(world, tmp_path)
    world.request(api.FenceRequest(10.0, 10.0, 40.0, 40.0))
    world.advance(5)

    assert keeper.save_if_changed()

    assert reopened(tmp_path).status().tick == 5
    assert reopened(tmp_path).ledger() == world.ledger()


def test_an_unchanged_world_is_not_written_again(world, tmp_path):
    """An unwatched world stands still for an hour at a time (§2.4)."""
    keeper = saver(world, tmp_path)
    world.advance(5)
    keeper.save_if_changed()

    assert not keeper.save_if_changed()


def test_a_name_is_saved_although_no_tick_has_passed(world, tmp_path):
    keeper = saver(world, tmp_path)
    world.advance(5)
    keeper.save_if_changed()

    world.name(api.SpeciesNameRequest(species_id=0, name="Grazers"))

    assert keeper.save_if_changed()
    assert reopened(tmp_path).species()[0].name == "Grazers"


def test_a_world_that_stopped_is_not_saved_over_its_last_good_snapshot(
    world, tmp_path, monkeypatch
):
    """#333: a tick that raised may have left the world half-written."""
    from core.world.tick import TickLoop

    keeper = saver(world, tmp_path)
    world.advance(5)
    keeper.save_if_changed()
    good = (tmp_path / "snapshot.npz").read_bytes()

    def raises(self, ticks):
        raise RuntimeError("a system broke")

    monkeypatch.setattr(TickLoop, "advance", raises)
    with pytest.raises(RuntimeError):
        world.advance(1)

    assert not keeper.save_if_changed()
    assert (tmp_path / "snapshot.npz").read_bytes() == good


def test_a_failed_save_is_reported_and_tried_again(world, tmp_path, monkeypatch):
    """A full disk must not end the saving silently, or the player learns of it from a crash."""
    from service import saver as module

    real, failures, lines = module.save_world, [OSError("no space left")], []

    def flaky(session, state):
        if failures:
            raise failures.pop()
        return real(session, state)

    monkeypatch.setattr(module, "save_world", flaky)
    keeper = saver(world, tmp_path, interval=0.01, report=lines.append)
    keeper.start()
    deadline = time.time() + 10.0
    while not (tmp_path / "snapshot.npz").exists():
        assert time.time() < deadline, "the save was never tried again"
        time.sleep(0.01)
    keeper.stop()

    assert len(lines) == 1 and "no space left" in lines[0]


def test_an_interval_must_be_positive(world, tmp_path):
    with pytest.raises(ValueError, match="positive"):
        saver(world, tmp_path, interval=0.0)
