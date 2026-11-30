"""How fast a settled demo world computes, which is the most a player may fast-forward it (#307).

Throwaway spike code (CLAUDE.md §8.3). Run from a repository root with `PYTHONPATH=.`:

    python docs/spikes/pace_ceiling.py SEED SOIL_DIFFUSIVITY OUT.jsonl [FIRST] [LAST]

Builds the demo world (200 founders, unfenced), composed as the service composes it, metrics recorder
included. Advances it untimed to tick FIRST (default 3,000), then times every 250-tick window up to
LAST (default 15,000), recording ticks a second and the living count. `Pacing.fastest_ticks_per_second`
is set under the slowest window, since a rate the median sustains still falls behind in slow stretches.

Passing a soil diffusivity of 0 rebuilds the world from before #327. Running it beside the current
rate, under the same load, shows how much of any difference is the rule and how much the machine.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

from api.session import Session
from worlds.demo import _compose, demo_world_config

FOUNDERS = 200
WINDOW = 250


def main(seed: int, diffusivity: float, out: Path, first: int, last: int) -> None:
    config = demo_world_config(FOUNDERS, seed)
    config = dataclasses.replace(
        config, plants=dataclasses.replace(config.plants, soil_diffusivity=diffusivity)
    )
    session = Session(_compose(config, seed), "demo", seed)
    session.advance(first)
    done = first
    with out.open("w") as f:
        while done < last:
            start = time.perf_counter()
            status = session.advance(WINDOW)
            elapsed = time.perf_counter() - start
            done += WINDOW
            f.write(
                json.dumps(
                    {
                        "tick": done,
                        "living": status.living,
                        "ticks_per_second": WINDOW / elapsed,
                    }
                )
                + "\n"
            )
            f.flush()
            if status.collapsed:
                break


if __name__ == "__main__":
    args = sys.argv[1:]
    main(
        int(args[0]),
        float(args[1]),
        Path(args[2]),
        int(args[3]) if len(args) > 3 else 3_000,
        int(args[4]) if len(args) > 4 else 15_000,
    )
