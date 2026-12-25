"""The playtest recorder (#292), against a world really served over HTTP."""

import json
import math
import threading

import pytest

import api
from api import FenceRequest, wire
from clients.record import main, record, sim_time, summarise, write
from scheduler import Anchor, Stage, Timeline, WakeSchedule
from service import Service


@pytest.fixture(scope="module")
def url():
    """A scenario world with one fence built and one refused, 60 ticks in and then left still."""
    session = api.create("demo", seed=3, founders=60, scenario="first-split")
    session.request(FenceRequest(10.0, 10.0, 40.0, 40.0))
    session.request(FenceRequest(10.0, 10.0, 10.0, 10.0))
    session.advance(60)
    service = Service(
        session,
        Timeline(Anchor(0.0, 60, 1.0)),
        WakeSchedule(watched_interval=1.0, absent=(Stage(math.inf, 3_600.0),)),
        lambda: 0.0,
        10,
        fastest_ticks_per_second=4.0,
        keep=lambda timeline: None,
    )
    server = service.http_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def recorded(url):
    return record(api.connect(url))


def test_what_is_written_reads_back_as_what_the_world_said(recorded, tmp_path):
    path = write(recorded, tmp_path / "ann")

    assert path.name == "record-0000060.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert {name: wire.decode(value) for name, value in stored.items()} == recorded


def test_a_recording_is_never_replaced(recorded, tmp_path):
    """An earlier one may hold history the world has since dropped."""
    write(recorded, tmp_path)

    with pytest.raises(FileExistsError):
        write(recorded, tmp_path)


def test_the_summary_gives_every_intervention_with_its_price_or_refusal(recorded):
    built, refused = recorded["ledger"].records
    assert built.refusal is None and refused.refusal is not None

    summary = summarise(recorded)

    assert f"| fence | cost {built.cost:.0f} |" in summary
    assert f"| fence | refused: {refused.refusal} |" in summary


def test_the_summary_says_which_ticks_the_series_covers(recorded):
    """The window slides, so a gap between two recordings has to be visible (CLAUDE.md §4)."""
    history = recorded["history"]

    assert f"ticks {history[0].tick} to {history[-1].tick}" in summarise(recorded)


def test_the_summary_names_the_goal_and_each_species(recorded):
    summary = summarise(recorded)

    assert "- Goal: open" in summary
    assert "| Species 1 |  | founding |" in summary


def test_sim_time_reads_as_the_game_clock_does():
    assert sim_time(0) == "Day 1, 00:00"
    assert sim_time(12_480) == "Day 9, 16:00"


def test_the_command_writes_the_file_and_prints_the_summary(url, tmp_path, capsys):
    main([url, "--out", str(tmp_path)])

    assert (tmp_path / "record-0000060.json").exists()
    assert "seed 3" in capsys.readouterr().out
