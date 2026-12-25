"""Keep what a served world recorded, as evidence for a playtest (#292).

`python -m clients.record http://127.0.0.1:8765 --out saves/playtest-ann`

It writes everything the service can say about the world to `record-<tick>.json`, and prints a
summary to paste into #292 beside the observer's notes. It can run at any time. Only an open event
stream wakes the world, and this opens none, so a recording taken while nobody watches does not
spend the catch-up a returning player is there to meet. It holds the world as of its last wake.

A world's metric history is a sliding window and cannot be recomputed (CLAUDE.md §2.2, §4), so a
recording also says which ticks its series covers. Two recordings whose series overlap have the
whole wait between them, and two that do not have lost the part in between.

The frame and the barriers are kept because "did the pen survive?" is a question about who is
inside it, and nothing else recorded says where an animal was.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import api
from api import wire

# One tick is one sim-minute (§2.1).
_MINUTES_PER_DAY = 24 * 60


def sim_time(tick: int) -> str:
    """`tick` as the game client's clock shows it, so a summary matches what the player saw."""
    day, minute = divmod(tick, _MINUTES_PER_DAY)
    return f"Day {day + 1}, {minute // 60:02}:{minute % 60:02}"


def record(session: api.RemoteSession) -> dict[str, Any]:
    """Every read an observer needs, by name. They are separate calls and a tick may land between
    two of them, so `status` is read first and names the tick the recording is filed under."""
    return {
        "status": session.status(),
        "world": session.describe(),
        "scenario": session.scenario(),
        "species": session.species(),
        "ledger": session.ledger(),
        "pace": session.pace(),
        "history": session.history(),
        "frame": session.frame(),
        "barriers": session.barriers(),
    }


def write(recorded: dict[str, Any], directory: Path) -> Path:
    """Write `recorded` under `directory` and return the path. Raises FileExistsError rather than
    replace a recording: an earlier one may hold a stretch of history the world has since dropped."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"record-{recorded['status'].tick:07}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump({name: wire.encode(value) for name, value in recorded.items()}, handle)
    return path


def summarise(recorded: dict[str, Any]) -> str:
    """The recording as Markdown, for a comment on #292."""
    status, world, ledger = recorded["status"], recorded["world"], recorded["ledger"]
    lines = [
        f"**{world.name}, seed {world.seed}, {sim_time(status.tick)} (tick {status.tick})**",
        "",
        f"- Living: {status.living}. Splits: {status.splits}."
        + (" The world has collapsed." if status.collapsed else "")
        + (f" The world stopped: {status.failure}." if status.failure is not None else ""),
        f"- Goal: {_goal(recorded['scenario'])}",
        f"- Balance: {ledger.balance:.0f}, with {ledger.earned:.0f} earned so far and "
        f"{ledger.income_per_tick * _MINUTES_PER_DAY:.0f} a day coming in.",
        f"- Series: {_coverage(recorded['history'])}",
        "",
        "| species | parent | split | founders | living |",
        "|---|---|---|---|---|",
    ]
    names = {report.id: report.name or f"Species {report.id + 1}" for report in recorded["species"]}
    for report in recorded["species"]:
        split = "founding" if report.split_tick is None else sim_time(report.split_tick)
        if report.introduced:
            split += " (hunters bred by the player)"
        parent = "" if report.parent is None else names[report.parent]
        founders = "" if report.founders is None else report.founders
        living = report.living or "extinct"
        lines.append(f"| {names[report.id]} | {parent} | {split} | {founders} | {living} |")
    lines += ["", "| when | intervention | outcome |", "|---|---|---|"]
    for entry in ledger.records:
        outcome = f"cost {entry.cost:.0f}" if entry.refusal is None else f"refused: {entry.refusal}"
        lines.append(f"| {sim_time(entry.tick)} | {entry.name} | {outcome} |")
    return "\n".join(lines)


def _goal(scenario: Optional[api.ScenarioReport]) -> str:
    if scenario is None:
        return "none, a sandbox."
    if scenario.resolved_tick is not None:
        why = "" if scenario.reason is None else f" ({scenario.reason})"
        return f"{scenario.outcome} at {sim_time(scenario.resolved_tick)}{why}."
    if scenario.progress is None:
        return f"{scenario.outcome}, not measured yet."
    return f"{scenario.outcome}, reading {scenario.progress:.0%}."


def _coverage(history: Sequence[api.Sample]) -> str:
    if not history:
        return "nothing recorded yet."
    living = [sample.living for sample in history]
    return (
        f"ticks {history[0].tick} to {history[-1].tick}, "
        f"with {min(living)} to {max(living)} animals alive."
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Record a served world for a playtest")
    parser.add_argument("url", help="the address the service printed")
    parser.add_argument("--out", type=Path, required=True, help="directory to write the record in")
    args = parser.parse_args(argv)
    recorded = record(api.connect(args.url))
    path = write(recorded, args.out)
    print(summarise(recorded))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
