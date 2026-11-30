"""What letting soil nutrients spread (#327) does to the demo world, and proof the plumbing is neutral.

Throwaway spike code (CLAUDE.md §8.3). Run from a repository root with `PYTHONPATH=.`:

    python docs/spikes/soil_diffusion.py hash SEED [TICKS]
    python docs/spikes/soil_diffusion.py run SEED DIFFUSIVITY OUT.jsonl [TICKS] [--no-fence]

`hash` builds the demo world with no spreading and fingerprints its state after TICKS (default
2,000). It runs **unchanged on master and on the branch**: on master `PlantsConfig` has no
`soil_diffusivity`, so there is nothing to zero. Equal fingerprints say the new step changes nothing
until the rate is above zero (§2.8 tier 1).

`run` advances the demo world, founded as #292's pilot was (200 founders, the pilot's fence at tick
28 unless `--no-fence`), to TICKS (default 30,028). Every 1,000 ticks it records the living, the
splits, and the field's actual growth against its potential: growth is `min(potential, soil)` per
cell, so their ratio is the share of what light, warmth and water offer that the soil can still pay
for. That ratio is what fell as #327's world declined.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import api
from api.session import Session
from worlds.demo import _compose, demo_world_config

FOUNDERS = 200
# The pilot's fence (#292), raised where and when the pilot raised it.
FENCE = api.FenceRequest(first_x=32.0, first_y=45.0, second_x=67.0, second_y=75.0)
FENCE_TICK = 28


def _config(seed, diffusivity):
    config = demo_world_config(FOUNDERS, seed)
    if "soil_diffusivity" in {f.name for f in dataclasses.fields(config.plants)}:
        config = dataclasses.replace(
            config, plants=dataclasses.replace(config.plants, soil_diffusivity=diffusivity)
        )
    elif diffusivity != 0.0:
        raise SystemExit("this tree has no soil diffusivity to set")
    return config


def fingerprint(seed, ticks):
    world = _compose(_config(seed, 0.0), seed)
    world.loop.advance(ticks)
    digest = hashlib.sha256()
    for name in sorted(vars(world.store)):
        value = getattr(world.store, name)
        if isinstance(value, np.ndarray):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(value).tobytes())
    for grid in (world.plants.biomass, world.plants.soil_nutrients, world.carrion.mass):
        digest.update(np.ascontiguousarray(grid).tobytes())
    print(
        f"seed={seed} ticks={ticks} living={int(world.store.alive.sum())} "
        f"sha256={digest.hexdigest()[:16]}"
    )


def run(seed, diffusivity, out, ticks, fence):
    session = Session(_compose(_config(seed, diffusivity), seed), "demo", seed)
    plants = session._world.plants
    session.advance(FENCE_TICK)
    if fence:
        session.request(FENCE)
    done = FENCE_TICK
    with Path(out).open("w") as f:
        while done < ticks:
            status = session.advance(1_000)
            done += 1_000
            potential = plants.potential_growth
            growth = np.minimum(
                potential, plants.soil_nutrients / plants.config.nutrient_per_biomass
            )
            f.write(
                json.dumps(
                    {
                        "tick": done,
                        "living": status.living,
                        "splits": status.splits,
                        "growth": float(growth.sum()),
                        "potential": float(potential.sum()),
                    }
                )
                + "\n"
            )
            f.flush()
            if status.collapsed:
                break


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args[0] == "hash":
        fingerprint(int(args[1]), int(args[2]) if len(args) > 2 else 2_000)
    elif args[0] == "run":
        run(
            int(args[1]),
            float(args[2]),
            args[3],
            int(args[4]) if len(args) > 4 else 30_028,
            "--no-fence" not in sys.argv,
        )
    else:
        raise SystemExit(__doc__)
