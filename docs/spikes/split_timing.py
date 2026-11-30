"""How long the first-split scenario takes when a tester plays it as #292's pilot did.

Throwaway spike code (CLAUDE.md §8.3), behind section 3 of `scenario-progress.md`. Run from a
repository root with `PYTHONPATH=.`:

    python docs/spikes/split_timing.py SEED SOIL_DIFFUSIVITY OUT.jsonl [CAP]

The demo world, 200 founders, the first-split scenario. At tick 28, as early as the pilot, a pen
the pilot's size (35 by 30 world units) goes up over the densest such rectangle of born animals,
as a tester drawing around the herd would. The pilot's fixed corners held 36 animals on seed 7 but
5 on seed 1. Advances one speciation check at a time until the goal is met or lost, or CAP ticks
(default 40,028, about 11 hours live). Each line records the tick, the living, the pen's born
animals, the species, and the goal's outcome and progress; the last line is the result.
"""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

import api
from api.session import Session
from worlds.demo import _compose, demo_world_config
from worlds.scenarios import scenario_named

seed, diffusivity, out = int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 40_028
PEN_W, PEN_H = 35, 30


def densest(x, y, extent):
    counts, _, _ = np.histogram2d(y, x, bins=extent, range=[[0, extent], [0, extent]])
    s = np.zeros((extent + 1, extent + 1))
    s[1:, 1:] = counts.cumsum(0).cumsum(1)
    win = s[PEN_H:, PEN_W:] - s[:-PEN_H, PEN_W:] - s[PEN_H:, :-PEN_W] + s[:-PEN_H, :-PEN_W]
    r, c = np.unravel_index(np.argmax(win), win.shape)
    return float(c), float(r), float(c + PEN_W), float(r + PEN_H)


config = demo_world_config(200, seed)
config = dataclasses.replace(
    config, plants=dataclasses.replace(config.plants, soil_diffusivity=diffusivity)
)
session = Session(
    _compose(config, seed), "demo", seed, "first-split", scenario_named("first-split")
)
world = session._world
store = world.store
every = world.config.speciation.every_n_ticks

session.advance(28)
born0 = store.alive & (store.age >= 0)
PEN = densest(store.x[born0], store.y[born0], int(world.terrain.world_width))
session.request(api.FenceRequest(first_x=PEN[0], first_y=PEN[1], second_x=PEN[2], second_y=PEN[3]))
done = 28
pen_at_fence = None
with out.open("w") as f:
    while done < cap:
        status = session.advance(every)
        done += every
        born = store.alive & (store.age >= 0)
        inside = (
            born
            & (store.x >= PEN[0])
            & (store.x < PEN[2])
            & (store.y >= PEN[1])
            & (store.y < PEN[3])
        )
        if pen_at_fence is None:
            pen_at_fence = int(inside.sum())
        goal = session.scenario()
        f.write(
            json.dumps(
                {
                    "tick": done,
                    "living": status.living,
                    "pen": int(inside.sum()),
                    "species": int(world.species.n_species),
                    "outcome": goal.outcome,
                    "progress": goal.progress,
                }
            )
            + "\n"
        )
        f.flush()
        if goal.outcome != "open" or status.collapsed:
            break
    goal = session.scenario()
    f.write(
        json.dumps(
            {
                "result": goal.outcome,
                "split_tick": goal.split_tick,
                "resolved_tick": goal.resolved_tick,
                "reason": goal.reason,
                "daughter": goal.daughter,
                "parent": goal.parent,
                "pen": PEN,
                "pen_after_first_check": pen_at_fence,
                "last_tick": done,
            }
        )
        + "\n"
    )
