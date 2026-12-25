"""Do hunters bred by the player last (#164)? See introduced-hunters.md.

    python docs/spikes/introduced_hunters.py grow --seed 1 --ticks 4000 --folder <dir>
    python docs/spikes/introduced_hunters.py run --seed 1 --ticks 4000 --count 200 --folder <dir>

`grow` saves a world once, and every `run` opens that save, so runs that differ only in `--count`
start from the same animals. `run` uses the player's own action, through the intervention queue.
"""

import argparse
from pathlib import Path

import numpy as np

from core.world.interventions import Interventions
from core.world.introduce import Introduce
from persistence import load, save
from worlds.demo import build_demo_world

SAMPLE = 250


def born(world, species=None):
    store = world.store
    rows = store.alive & (store.age >= 0)
    return np.flatnonzero(rows if species is None else rows & (store.species_id == species))


def meat(world, rows):
    column = np.array([world.feeding.diet.animal_derived_index])
    return world.genetics.heritable_columns_at(rows, column)[:, 0]


def introduce(world, count):
    world.loop.interventions = Interventions(balance=1e9)
    world.loop.interventions.request(
        Introduce(
            world.genetics,
            world.speciation,
            world.feeding.diet,
            world.movement,
            world.store,
            world.config.cull,
            world.config.breeding,
            0,
            count,
            lambda: world.loop.tick_count,
            world.rng,
        )
    )
    world.loop.advance(1)
    record = world.loop.interventions.history[-1]
    if record.refusal is not None:
        raise SystemExit(f"refused: {record.refusal}")
    return world.species.n_species - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("grow", "run"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=4000, help="how long the world is grown first")
    parser.add_argument("--after", type=int, default=5000, help="how long it is watched after")
    parser.add_argument("--count", type=int, default=200, help="0 introduces nobody")
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    path = args.folder / f"grown_{args.seed}_{args.ticks}.npz"
    world = build_demo_world(seed=args.seed, n_entities=200)
    # The recorder and the player's ledger are not needed, and a save must match on both (§3.2).
    world.loop.metrics = world.loop.interventions = None
    if args.command == "grow":
        world.loop.advance(args.ticks)
        save(world, path, names={})
        print(f"seed {args.seed} tick {args.ticks}: {len(born(world))} animals", flush=True)
        return
    load(world, path)
    crowd = len(born(world))
    hunters = introduce(world, args.count) if args.count else None
    readings = []
    for _ in range(args.after // SAMPLE):
        world.loop.advance(SAMPLE)
        rows = born(world)
        if hunters is None:
            readings.append(f"{len(rows)}")
            continue
        pack = born(world, hunters)
        readings.append(f"{len(pack)}/{len(rows)}")
        if not len(pack) or len(pack) == len(rows):
            break
    share = f", meat {meat(world, pack).mean():.2f}" if hunters is not None and len(pack) else ""
    print(
        f"seed {args.seed} grown {args.ticks} crowd {crowd} hunters {args.count}: "
        f"{' '.join(readings)}{share}",
        flush=True,
    )


if __name__ == "__main__":
    main()
