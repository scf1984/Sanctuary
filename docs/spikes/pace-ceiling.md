# The fastest a watching player may run the demo world, re-measured (#330)

`Pacing.fastest_ticks_per_second` is the most a watching player may fast-forward a world (§2.4,
#307). It is set under the slowest stretch a settled world computes, because past that a
fast-forward only builds a debt of ticks the world pays after the player has gone. #307 set it at
**4**. Over seeds 0–2, ticks 3,000–6,000, worlds of 2,800–4,000 animals ran 4.6–13.3 ticks a second
per 250-tick window.

#327's soil spreading (PR #329) made settled worlds larger, and a larger world ticks more slowly.
This re-measures the ceiling.

## Method

[`pace_ceiling.py`](pace_ceiling.py). The demo world is built with 200 founders, unfenced, and
composed as the service composes it, metrics recorder included. Each run:

- advances untimed to tick 3,000;
- then times every 250-tick window to tick 15,000.

The window runs to 15,000, not #307's 6,000, because with spreading the population is still
climbing at 6,000.

Six runs: seeds 0–2, each with spreading at the demo world's 0.1 and with it off (0, the world
before #329). All six ran at once on the 16-thread development machine, so every figure is under
that load. A served world runs alone and is faster. Running the arm without spreading beside the
one with it shows what the machine did and what the rule did.

`master` at `cdd580a`.

## Result

Ticks a second per 250-tick window, ticks 3,000–15,000:

| soil diffusivity | seed | living | slowest | median | fastest | slowest window at |
|---|---|---|---:|---:|---:|---|
| 0.1 | 0 | 2,716–7,817 | 5.1 | 12.7 | 26.7 | 7,817 living, tick 6,500 |
| 0.1 | 1 | 3,618–6,218 | 8.0 | 10.8 | 18.9 | 5,764 living, tick 5,750 |
| 0.1 | 2 | 3,072–7,015 | 5.9 | 12.0 | 24.9 | 6,468 living, tick 8,000 |
| 0 | 0 | 1,380–3,989 | 9.7 | 15.1 | 35.4 | 3,581 living, tick 8,000 |
| 0 | 1 | 1,272–3,375 | 13.6 | 18.2 | 28.4 | 1,911 living, tick 9,500 |
| 0 | 2 | 1,655–3,955 | 12.5 | 16.4 | 29.7 | 2,434 living, tick 9,000 |

Over ticks 3,000–6,000, the stretch #307 measured, the arm without spreading ran 13.8–19.1 (median
16.5) at 2,800–4,000 animals. #307 measured 4.6–13.3 at the same sizes. So the code, the machine
or both now compute that world faster than when the ceiling was set, even under six-fold load.

## Reading it

- **The slowest window with spreading is 5.1 ticks a second**, at the population peak of seed 0
  (7,817 animals). So 4 still sits under every window measured.
- **The ceiling stays at 4.** Rounding 5.1 down would give 5. The client offers the own rate
  doubling up to the ceiling and then the ceiling itself (`clients/web/src/world/pace.ts`), so 5
  would only add a 5× beside 4×. The margin under the slowest window is about what #307 had: 4
  against 5.1, where #307 had 4 against 4.6.
- **What would move it:** a world that settles above about 8,000 animals, or a slower machine. A
  hosted service (#37) re-measures on its own hardware.

## Re-measured 2026-12-26, for #179: 4 still clears

Once animals spare their kin, worlds grow larger. Same script, seeds 0-2, spreading 0.1, ticks
3,000-10,000. Other measurements shared the machine, up to 17 processes at once, so these figures are
under a heavier load than the ones above.

| seed | living | slowest | median | fastest | slowest window at |
|---|---|---:|---:|---:|---|
| 0 | 6,928-10,519 | 4.8 | 5.8 | 9.6 | 8,668 living, tick 5,000 |
| 1 | 3,843-7,506 | 5.7 | 7.3 | 15.4 | 7,485 living, tick 6,250 |
| 2 | 4,712-7,527 | 5.4 | 8.1 | 14.1 | 7,527 living, tick 4,250 |

The ceiling stays at 4, with less room than before.
