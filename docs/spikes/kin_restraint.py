"""What does sparing kin do to a world, and can hunters live in one? (#179)

Throwaway spike code (CLAUDE.md §8.3), not part of `core/`. It produces the numbers in
`docs/spikes/kin-restraint.md`. Run from a repository root with `PYTHONPATH=.`:

    python docs/spikes/kin_restraint.py fresh --seed 1 [--off]
    python docs/spikes/kin_restraint.py hunters --seed 1 [--off] [--same-smell]
    python docs/spikes/kin_restraint.py cost

`--off` is the world before the rule: nobody is spared. `hunters` grows a fresh world for
`--grow` ticks, then makes 200 of its animals a species of their own that eats meat, by writing
their diet gene and moving their scent, so no energy is created. `--same-smell` leaves the scent.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from core.genetics.speciation import Speciation
from core.selection import Selection
from worlds.demo import build_demo_world

SAMPLE = 250


def born(world):
    return np.flatnonzero(world.store.alive & (world.store.age >= 0))


def meat_share(world, rows):
    column = np.array([world.feeding.diet.animal_derived_index])
    return world.genetics.heritable_columns_at(rows, column)[:, 0]


def make_hunters(world, rng, n, same_smell):
    store = world.store
    rows = rng.choice(born(world), n, replace=False)
    species = world.species.derive(0)
    world.genetics.speciate(Selection.from_indices(rows, store.capacity), species)
    store.genes[rows, world.feeding.diet.animal_derived_index] = rng.normal(3.0, 0.3, n)
    if not same_smell:
        # Up in half the channels and down in the rest: a different smell of the same strength.
        # Hunters follow the summed smell of animals, so a louder one would have them chase each
        # other. 1.4 apart, which is past the distance at which nobody is spared.
        columns = world.speciation.columns
        store.genes[np.ix_(rows, columns)] += np.where(np.arange(len(columns)) % 2, 0.5, -0.5)
    return species


def cost():
    """One `strike` over a crowd, with the rule and without."""
    for n in (1_000, 10_000, 100_000):
        world = build_demo_world(seed=1, n_entities=n)
        rng = np.random.default_rng(0)
        living = Selection.from_mask(world.store.alive)
        taken = {}
        real = Speciation.kinship
        for name, rule in (("on", real), ("off", spare_nobody)):
            Speciation.kinship = rule
            samples = []
            for _ in range(15):
                start = time.perf_counter()
                world.predation.strike(living, rng)
                samples.append(time.perf_counter() - start)
            taken[name] = 1000.0 * float(np.median(samples))
        Speciation.kinship = real
        print(f"{n:>7} animals: strike {taken['on']:.2f} ms with the rule, {taken['off']:.2f} without")


def spare_nobody(self, a, b, population):
    return np.zeros(len(a), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fresh", "hunters", "cost"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--off", action="store_true")
    parser.add_argument("--same-smell", action="store_true")
    parser.add_argument("--grow", type=int, default=3000)
    parser.add_argument("--ticks", type=int, default=5000)
    parser.add_argument("--budget", type=float, default=600.0, help="seconds, then stop")
    args = parser.parse_args()
    if args.command == "cost":
        return cost()
    if args.off:
        Speciation.kinship = spare_nobody
    world = build_demo_world(seed=args.seed, n_entities=200)
    start = time.time()
    hunters = None
    if args.command == "hunters":
        world.loop.advance(args.grow)
        hunters = make_hunters(world, np.random.default_rng(args.seed), 200, args.same_smell)
    readings = []
    began = world.loop.tick_count
    while world.loop.tick_count - began < args.ticks and time.time() - start < args.budget:
        world.loop.advance(SAMPLE)
        rows = born(world)
        if not len(rows):
            readings.append("extinct")
            break
        if hunters is None:
            readings.append(f"{len(rows)}({meat_share(world, rows).mean():.2f})")
        else:
            # The meat share too: a species of hunters can last by going back to grass.
            pack = rows[world.store.species_id[rows] == hunters]
            share = f"({meat_share(world, pack).mean():.2f})" if len(pack) else ""
            readings.append(f"{len(pack)}{share}/{len(rows)}")
    label = f"{args.command} seed {args.seed} {'off' if args.off else 'on'}"
    label += " same-smell" if args.same_smell else ""
    print(f"{label} to tick {world.loop.tick_count}: {' '.join(readings)}", flush=True)


if __name__ == "__main__":
    main()
