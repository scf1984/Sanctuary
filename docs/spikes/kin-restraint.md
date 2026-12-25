# What does sparing kin do to a world?

Measured for #179 (gate 1, option A): a strike is held back by how alike the attacker finds the
victim's scent, on the scale fertility reads. [`kin_restraint.py`](kin_restraint.py) runs the demo
world with 200 founders, with the rule and without it (`--off`, where nobody is spared). Code at
`646a2a5` plus the rule. Runs shared the 16-thread development machine with each other, which
changes how far a fresh run got in its time budget, not what it did.

## Fresh worlds start far stronger

Born animals, and the mean share of the diet that is meat:

| tick | seed 1 on | seed 1 off | seed 2 on | seed 2 off | seed 3 on | seed 3 off |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 289 | 90 | 306 | 95 | 260 | 74 |
| 1,000 | 1,434 | 95 | 1,346 | 88 | 1,283 | 35 |
| 2,500 | 3,163 | 1,764 | 5,366 | 2,349 | 4,846 | 114 |
| 3,750 | 4,820 (0.09) | 4,438 (0.07) | 6,444 (0.03) | 3,805 (0.12) | 6,324 (0.03) | 495 (0.27) |

Founders are half allocated to meat, so without the rule they wound each other from the first tick.
Seed 3 fell to 30 animals that way.

**The rule does not make a founding herd evolve hunters.** One interbreeding population smells
alike, so nobody in it can hunt, and the meat share falls towards zero.

## Hunters put into a grown world last, and hold the herd down

At tick 4,000, 200 animals become a species that eats meat, smelling equally strong but
differently. 5,000 more ticks, sampled every 250:

| seed | rule | hunters, lowest to highest | hunters at the end | mean of all animals |
|---|---|---|---:|---:|
| 1 | on | 41-291 | 41 | 2,984 |
| 1 | off | 71-121 | 100 | 5,001 |
| 2 | on | 42-410 | 110 | 3,318 |
| 2 | off | 70-131 | 131 | 4,628 |
| 3 | on | 75-231 | 149 | 3,937 |
| 3 | off | gone within 500 | 0 | |

Their diet stayed 95-96% meat in every run, so what lasted is hunters and not grazers of another
species.

- **Survival is not what the rule clearly changes.** Hunters lasted in three of three worlds with
  it and two of three without. The third held 677 animals when they arrived, too few to say much.
- **What it changes is what they do.** Without it they sit near 100 and the herd stays about where
  it was. With it their numbers swing three- to tenfold, and seeds 1 and 2 hold 40% and 28% fewer
  animals in all.
- Seed 1 ended at its lowest, 41. Five thousand ticks cannot say whether hunters last for good.

**The smell has to differ in kind, not strength.** A first version raised every scent channel by 1,
so hunters smelled about three times as strong as prey. Hunger follows summed animal scent, so they
were drawn to each other, and died out in two of three worlds.

## Cost

One `Predation.strike` over everybody, median of 15, before any other run was started:

| animals | with | without |
|---:|---:|---:|
| 1,000 | 0.69 ms | 0.36 ms |
| 10,000 | 3.89 ms | 1.90 ms |
| 100,000 | 84 ms | 34 ms |
