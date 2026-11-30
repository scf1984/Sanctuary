# Soil diffusion: what stops the demo world declining (#327)

**Question.** Every demo world founded as #292's pilot was peaks within about 5,000 ticks and
then declines for as long as it runs. #327 traced the decline to soil nutrients. Nothing leaves the
loop, but nutrients collect where nothing grows them back out. The owner chose option A: soil
nutrients diffuse between neighbouring cells at a per-world rate. This spike sets the demo world's
rate and checks that the step changes nothing at zero.

Code: [`soil_diffusion.py`](soil_diffusion.py). Measured on `feat/327-soil-diffusion`, off master at
`d26a149`.

## 1. The cause, briefly

The full diagnosis is on #327. In short:

- Respiration returns nutrients through `Ecology.spend` to the cell the animal stands on.
  Respiration is upkeep and movement, most of the nutrient flow.
- Animals spread their time about evenly over ground of every potential. Each fifth of the dry
  cells, ranked by potential, gets 16–20% of animal-ticks.
- Growth takes nutrients up in proportion to a cell's potential. Nothing moves soil sideways.

So two sinks fill:

- **Low-potential dry ground** receives more than it can grow out. By tick 12,000 the two
  lowest-potential fifths held 55–73% of all soil.
- **Drowned lake beds** (#144) grow nothing and keep everything they receive. They held 12–26% of
  all soil by tick 12,000.

Production fell with the circulating share: potential growth stayed near 14,000 a tick, while
actual growth fell to 1,900 by tick 30,000. Each animal's own costs did not rise.

## 2. The rule

```
soil ← soil + exchange × Σ_neighbours (soil_neighbour − soil)     exchange = soil_diffusivity / cell_size²
```

- It is an explicit four-neighbour exchange in `Plants.grow`, run before senescence.
- Each edge moves `exchange` of the difference across it, in both directions, so it conserves
  exactly.
- It reflects at the world's edge.
- With `exchange < 0.25` no cell can go below zero, and anything faster is refused when the world
  is built.
- It ignores fences.

## 3. Neutral at zero (§2.8 tier 1)

`python docs/spikes/soil_diffusion.py hash 1 1500` fingerprints the store, biomass, soil and
carrion grids after 1,500 ticks. On master and on the branch at `soil_diffusivity = 0`, both read
`c2c092ffb1838535`, with 443 living. On master the script has no field to set, so it runs the
world unchanged.

## 4. Replicates

Each run is the demo world with 200 founders, advanced to tick 30,028 and sampled every 1,000
ticks. In the fenced runs the pilot's fence goes up at tick 28. There are three seeds, fenced and
unfenced, at six rates: 36 runs.

**Production as a share of potential** at the last sample. The figure in brackets is the trend
over the last 10,000 ticks, as a change in share per 10,000 ticks. A negative trend means a sink is
still filling.

| rate | fenced 1 | fenced 4 | fenced 7 | unfenced 1 | unfenced 4 | unfenced 7 |
|---|---|---|---|---|---|---|
| 0 | 0.29 (-0.07) | 0.31 (-0.11) | 0.17 (-0.07) | 0.13 (-0.04) | 0.22 (-0.09) | 0.16 (-0.04) |
| 0.005 | 0.60 (-0.01) | 0.45 (-0.10) | 0.59 (-0.06) | 0.44 (-0.02) | 0.69 (-0.04) | 0.47 (-0.03) |
| 0.01 | 0.73 (-0.01) | 0.69 (-0.03) | 0.60 (-0.05) | 0.76 (+0.00) | 0.82 (-0.04) | 0.75 (+0.04) |
| 0.02 | 0.86 (+0.03) | 0.76 (-0.06) | 0.86 (+0.06) | 0.65 (-0.07) | 0.86 (-0.03) | 0.86 (+0.07) |
| 0.05 | 0.95 (-0.01) | 0.98 (+0.01) | 1.00 (+0.03) | 0.92 (-0.02) | 1.00 (+0.02) | 1.00 (-0.00) |
| 0.1 | 1.00 (-0.00) | 1.00 (-0.00) | 1.00 (-0.00) | 1.00 (-0.00) | 1.00 (-0.00) | 1.00 (-0.00) |

**Population**: the mean over ticks 20,000–30,000. The figure in brackets is that mean divided by
the mean over ticks 10,000–20,000.

| rate | fenced 1 | fenced 4 | fenced 7 | unfenced 1 | unfenced 4 | unfenced 7 |
|---|---|---|---|---|---|---|
| 0 | 1,776 (0.76) | 1,739 (0.72) | 1,364 (0.64) | 923 (0.67) | 1,898 (0.72) | 1,266 (0.81) |
| 0.005 | 1,557 (1.04) | 1,601 (0.65) | 5,901 (1.02) | 2,550 (1.05) | 7,459 (0.97) | 1,721 (1.07) |
| 0.01 | 1,898 (1.00) | 2,533 (1.38) | 2,578 (0.71) | 7,969 (1.01) | 9,050 (1.06) | 2,680 (0.87) |
| 0.02 | 2,082 (1.03) | 1,813 (0.91) | 3,480 (1.14) | 3,212 (0.89) | 2,757 (1.07) | 4,354 (1.63) |
| 0.05 | 5,026 (0.70) | 2,619 (1.18) | 3,099 (1.07) | 4,296 (0.99) | 2,515 (0.73) | 3,034 (1.06) |
| 0.1 | 5,042 (0.61) | 2,358 (1.07) | 5,448 (1.52) | 5,265 (1.18) | 2,607 (0.95) | 3,361 (1.12) |

**Splits** by the last sample.

| rate | fenced 1 | fenced 4 | fenced 7 | unfenced 1 | unfenced 4 | unfenced 7 |
|---|---|---|---|---|---|---|
| 0 | 0 | 1 | 1 | 7 | 0 | 0 |
| 0.005 | 9 | 5 | 38 | 18 | 50 | 9 |
| 0.01 | 5 | 8 | 17 | 74 | 18 | 30 |
| 0.02 | 4 | 6 | 14 | 0 | 12 | 17 |
| 0.05 | 31 | 12 | 12 | 11 | 6 | 6 |
| 0.1 | 67 | 5 | 21 | 16 | 7 | 14 |

## 5. Reading it

- **Without spreading, production falls in every run.** It ends at 0.13–0.31 of potential and is
  still falling, and the population falls with it.
- **0.005–0.02 slow the sink without stopping it.** Production settles at 0.44–0.86 and most runs
  still trend downward. The population no longer falls on average, but it lives on part of what
  the ground offers.
- **0.05 holds production at 0.92–1.00**, but fenced 1 and unfenced 1 end below potential and still drift downward.
- **0.1 holds production at 0.99–1.00 in every run**, with no trend.

**The demo world takes 0.1**: the smallest rate tested at which no replicate's soil falls short of
what growth asks for.

The population does not settle to a constant at any rate. With production at potential it cycles,
because grazing, breeding and predation do. Fenced 1 at 0.1 boomed to 9,300 and came back to
5,000, which is why its late/mid ratio reads 0.61. Production, not the population, is what
measures the sink. Splits rise with spreading because more animals live, but they are noisy
(unfenced 1 split 74 times at 0.01).

## 6. Cost

`Plants._spread_soil` is one stencil pass:

- 0.05 ms a tick on the demo world's 80×80 grid.
- 1.1 ms a tick on 256×256, against roughly 1,100 ms for a whole tick at 100,000 animals (#162).

## 7. What it forecloses, and what is left open

- **Fine fertility patches.** Exchange 0.1 smooths a difference across a few cells within a
  season, so a carcass site or a wallow fades into its neighbourhood.
- **Soil crosses fences.** A pen shares the fertility of the ground around it. That softens a
  pen's starvation as a cost, though a pen still holds only the ground and water inside it.
- **#144.** If lakes come to produce, the lake-bed sink empties by itself. Whether a world could
  then run on a lower rate is #144's to measure.
