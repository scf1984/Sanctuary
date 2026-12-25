# Do hunters bred by the player last?

Measured for #164 on the demo world, with [`introduced_hunters.py`](introduced_hunters.py). Each
world was grown from 200 founders and saved, and every run opened the same save, so runs of one
seed differ only in how many hunters were released. The release is the player's own action, through
the intervention queue. Code at `6727e5f` plus #164. Counts are born animals, sampled every 250
ticks for 3,000 ticks, about 25 generations.

## It is the crowd that decides, not the size of the group

| grown for | animals | hunters released | hunters, lowest to highest (at the end), seeds 1 / 2 / 3 |
|---:|---:|---:|---|
| 1,500 ticks | 2,612 / 2,666 / 3,006 | 20 | gone / gone / 5-448 (349) |
| | | 60 | gone / gone / 25-363 (221) |
| | | 200 | gone / 10-296 (136) / 2-28 (2) |
| 4,000 ticks | 5,241 / 6,810 / 6,692 | 20 | 26-408 (140) / 31-583 (148) / 72-478 (72) |
| | | 60 | 125-449 (250) / 85-729 (89) / 16-460 (17) |
| | | 200 | 108-556 (108) / 139-787 (139) / 86-652 (101) |

- **With more than 5,000 animals, hunters took hold in nine runs of nine**, and 20 did as well as 200.
- **With about 3,000 or fewer they took hold in three of nine.** Five groups were gone within 500
  ticks, and one was down to a pair.
- **They stay hunters**: 95-99% of the diet was still meat at the end of every run that lasted.
- **Lasting is not settled.** Numbers swing widely, and one group ended at 17.

Growing longer changes more than the crowd (the herd also gets fatter or leaner, and evolves), so
the table shows where hunters last on this map, not a proven threshold.

## They hold the herd down

Mean of all animals over the 3,000 ticks, in the crowded worlds:

| seed | none | 20 | 60 | 200 |
|---:|---:|---:|---:|---:|
| 1 | 6,640 | 3,302 | 2,956 | 2,133 |
| 2 | 6,381 | 3,643 | 3,047 | 2,986 |
| 3 | 8,189 | 5,214 | 3,805 | 3,442 |

That is 36-68% fewer. Income is paid on the fewest animals alive (#308), so hunters cost the player
income as well as the price.

## Breeding is not what limits them

Hunters with genes set by hand (`kin_restraint.py`) were released into the same two thin worlds,
200 at a time. After 400 ticks there were 6 and 12 of them left, against 0 and 9 of the bred ones.

## What a breeder has to be told

Choosing only for meat and an unfamiliar smell failed twice. Each row is what was added after:

| breeding for | what came out |
|---|---|
| meat, and a smell past the threshold in the line's own mutation steps | mutability ran away, since the most mutable young reach any goal first; genes overflowed |
| plus mutability no higher than the herd's | mutability collapsed instead, which shrinks the ruler until any smell counts as far; 7 of 9 lines were 0-4% fertile among themselves |
| plus smelling like each other, and mutability within a factor of two of the herd's | 20 of 20 lines, from four worlds, met every goal and were 88-100% fertile |

The final rule needed 10 to 171 generations for lines of 20 to 200 animals, under a second each.
