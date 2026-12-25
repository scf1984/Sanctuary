"""The demo and temperate worlds: real assembled worlds, small enough to watch.

**Content, not client code** (#35). These worlds were written for the diagnostic viewer and
lived beside it until `api/` became the only thing a client may import. Every line here is
`core/` config, which a client is no longer allowed to touch, so a client now asks for a world *by
name* and `api.create` builds it from here. Snapshots and evolved starting states are content in
the same sense (§2.5, #101), and that is why the home is a package of its own rather than `api/`:
the boundary holds the contract, and this holds the ecology.

This module is **config and nothing else**. `core.world.assembly.build_world` (#115) does the
wiring, so nothing here can drift into a second assembly that disagrees with the settled tick
order, which is what §7.2 exists to prevent.

**These numbers are one world, not defaults.** Nothing else should import them. A world tuned for
watching — small enough to fill a window, warm enough that plants grow, populated enough that
something is always happening — is not the world a competition (#41) or a shipped starting state
(#101) would want, and dressing it up as a shared default is how a viewing preference becomes an
ecological constant (§2.1: coefficients are per world, never constants in `core/`).

**One exception, by decision: the temperate world (#261)** is this world with another climate, and
is derived from it here rather than written beside it. Every measurement so far runs on the demo
world, so it stays exactly as it is; seasonal behaviour needs a map whose range straddles neutral,
which this one does not. Deriving the second from the first is what keeps the two from drifting
apart in anything but the sky (§2.1).
"""

from __future__ import annotations

import dataclasses
import math

from core.behaviour.drives import (
    FatigueConfig,
    FearConfig,
    HungerConfig,
    LustConfig,
    ThermalConfig,
    ThirstConfig,
)
from core.behaviour.exertion import ExertionConfig
from core.behaviour.service import BehaviourConfig
from core.behaviour.movement import MovementConfig
from core.ecology.conception import ConceptionConfig
from core.genetics.breeding import BreedingConfig
from core.genetics.speciation import SpeciationConfig
from core.entities.growth import GrowthConfig
from core.ecology.cues import CueFieldConfig, ScentGenes
from core.ecology.diet import DietConfig
from core.ecology.feeding import FeedingConfig
from core.ecology.hydration import HydrationConfig
from core.ecology.metabolism import MetabolismConfig
from core.ecology.plants import PlantsConfig
from core.ecology.carrion import CarrionConfig
from core.ecology.predation import PredationConfig
from core.genetics.expression import GeneticsConfig
from core.genetics.senescence import SenescenceConfig
from core.genetics.registry import ExpressionMode, GeneSpec, Unit
from core.world.diffusion import DiffusionConfig
from core.world.assembly import World, WorldConfig, build_world
from core.world.climate import ClimateConfig, SeasonsConfig
from core.world.cull import CullConfig
from core.world.terrain import TerrainConfig
from core.world.interventions import Interventions
from metrics import Income, IncomeConfig, MetricHistory, MetricsConfig
from scheduler.schedule import Pacing, Stage, WakeSchedule

_GRID = 80
_CELL_SIZE = 1.0
_WORLD_EXTENT = _GRID * _CELL_SIZE

# Ticks. Founders' age at first breeding and term, drawn so founders differ from generation one.
_FOUNDER_MATURITY = (40.0, 120.0)
_FOUNDER_GESTATION = (20.0, 60.0)
# A founding generation: mean maturity plus mean term. The world's calendar is read off this rather
# than set beside it, so retuning how fast animals breed moves the year with it (§2.1's table).
_GENERATION_TICKS = sum(_FOUNDER_MATURITY) / 2.0 + sum(_FOUNDER_GESTATION) / 2.0
# §2.1: a year is a lifespan, about six generations, so ~1.5 generations live through each season.
_GENERATIONS_PER_YEAR = 6
_YEAR_LENGTH = round(_GENERATIONS_PER_YEAR * _GENERATION_TICKS)
# The same generation, in whole ticks, for what reads it from outside: the first scenario's goal
# asks a daughter to survive one (#317), and it must be this world's generation and not a second
# number beside it.
GENERATION_TICKS = round(_GENERATION_TICKS)
# The fewest animals a split may found a species with. Named because the first scenario's briefing
# tells the player how many to fence in (#317), and that must be the number the check uses.
SPLIT_FOUNDERS = 20


# The thermal drive's two numbers (#249), measured on this world's founders across a year
# (docs/spikes/thermal-drive.md), not chosen. Both are energy units per tick.
#
# Saturation: a founder's upkeep *outside* thermoregulation is ~0.155 (0.22 total, of which the
# climate takes ~0.065). Saturating at that says the weather may cost as much as everything else the
# body does before escaping it outranks every other drive. Lower, and a typical hot afternoon would
# already be an emergency; higher, and no weather this world produces ever is.
_THERMAL_SATURATION = 0.15
# Threshold: the best saving a founder can reach in one look-ahead has a median of ~0.005 and a 10th
# percentile of ~0.001. At 0.002 an animal of acuity 1 perceives most gradients it stands in, one of
# acuity 0.5 about half, one of 1.5 nearly all, so the charged sense buys something across the
# founding band rather than everyone or no one noticing.
_THERMAL_THRESHOLD = 0.002

# Cue space is eight-dimensional, per CLAUDE.md §2.5's settled floor. The signature genes and the
# two aversion directions are that reserved block, named here because the vocabulary is per world.
_SIGNATURE_GENES = tuple(f"signature_{channel}" for channel in range(8))

# Mutation steps (dimensionless), #16. A couple is fully fertile up to an ordinary within-species
# distance and infertile at twice it. The ordinary distance is derived, not tuned: at mutation-drift
# balance a gene's spread is about 1.8 mutation steps (docs/spikes/speciation-drift.md), so two
# animals sit 1.8 x sqrt(2 x 8 signature genes) = 7.2 steps apart. Measured on this world, the
# median pair sits 5.7-10 steps apart (docs/spikes/speciation-signature.md). "Twice" is the owner's
# choice on #16: it puts a split at centroids sqrt(3) x 7.2 = 12.5 steps apart, which pens of 20, 40
# and 100 reached by drift in a median of 60, 100 and 200 generations.
ORDINARY_PAIR_STEPS = 1.8 * (2 * len(_SIGNATURE_GENES)) ** 0.5
SPECIATION_THRESHOLD = 2.0 * ORDINARY_PAIR_STEPS
_AVERSION_GENES = (
    tuple(f"aversion0_{channel}" for channel in range(8)),
    tuple(f"aversion1_{channel}" for channel in range(8)),
)
def _cue_gene(name: str, meaning: str) -> GeneSpec:
    """A cue-space gene: signed, free, and dimensionless.

    Signed because cue space is a space — a signature is a position in it and an aversion a
    direction through it, and the sign is what doubles its discriminating power (§2.5, #104). Free
    because a cost on a signed gene subtracts from upkeep wherever the value is negative, which is
    a discount selection would chase rather than a charge (#136) — and because §2.5 wants exactly
    this block drifting neutrally, as the molecular clock that makes two isolated populations
    recognisably different.
    """
    return GeneSpec(
        name=name,
        cost=0.0,
        expression_mode=ExpressionMode.SIGNED,
        unit=Unit.DIMENSIONLESS,
        description=meaning,
    )


_GENES = (
    GeneSpec(
        name="size",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description="Body scale. Multiplies every locomotion cost, and is never a mass (§2.6).",
    ),
    GeneSpec(
        name="speed",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.LENGTH,
        description="Top speed, in world units per tick — a length, since the tick is unitless.",
    ),
    GeneSpec(
        name="agility",
        # Costed like speed, and it must be costed at all: turning faster is pure benefit, so a
        # free agility gene runs away in every world (§2.5's rule for the tolerances). `Movement`
        # refuses to build without a positive figure here.
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.LENGTH,
        description=(
            "How fast velocity may change, in world units per tick per tick — a length, since the "
            "tick is unitless. Divided by size, so a big body corners badly and speed trades "
            "against nimbleness (#204)."
        ),
    ),
    GeneSpec(
        name="haste",
        cost=0.0,
        expression_mode=ExpressionMode.EXPONENTIAL,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How readily a reason to move becomes speed: the scale on which a utility advantage "
            "over resting is read as a pace. Exponential because it is a scale and must stay "
            "strictly positive — a negative one would make a better option slower. Free, because "
            "hurrying already pays `exertion_premium` on every world unit (#203)."
        ),
    ),
    GeneSpec(
        name="heat_tolerance",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Damps the upkeep of being hotter than neutral, with diminishing returns, and does "
            "nothing on the cold side (#176). Must charge a positive cost: a gene that only "
            "reduces upkeep and charges nothing is unbounded free benefit."
        ),
    ),
    GeneSpec(
        name="cold_tolerance",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Damps the upkeep of being colder than neutral, with diminishing returns, and does "
            "nothing on the hot side (#176). Costed for the same reason as heat tolerance."
        ),
    ),
    GeneSpec(
        name="sight",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description="Visual acuity: scales what is sampled from the forage field, not a radius.",
    ),
    GeneSpec(
        name="scent_emission",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Broadcast strength on the scent modality. Free, as §2.5 requires: low emission is "
            "already a survival benefit, so any upkeep would make silence both cheaper and safer "
            "and drive emission to zero. Its counterweight is being findable by mates (#20)."
        ),
    ),
    GeneSpec(
        name="scent_acuity",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description="Scent sensitivity, which for a diffused plume is also detection range.",
    ),
    *(_cue_gene(name, "Position in cue space: what this creature smells like.")
      for name in _SIGNATURE_GENES),
    *(_cue_gene(name, "First aversion direction: one region of cue space that frightens it.")
      for name in _AVERSION_GENES[0]),
    *(_cue_gene(name, "Second aversion direction, so two unrelated threats need not be averaged.")
      for name in _AVERSION_GENES[1]),
    GeneSpec(
        name="choice_temperature",
        cost=0.0,
        expression_mode=ExpressionMode.EXPONENTIAL,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Boltzmann temperature for option sampling: low commits to the best heading, high "
            "explores. Read through `exp` so it can never reach zero however far it drifts. Free, "
            "because exploring badly is its own price."
        ),
    ),
    GeneSpec(
        name="commitment",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How doggedly a bearing is held across ticks: the bonus a candidate earns for "
            "continuing last tick's heading, and so half the width of the band a competing drive "
            "must clear to turn the animal. Read as a magnitude, because a negative bonus would "
            "reward reversing. Free: dithering and tunnel vision are each their own price (#100)."
        ),
    ),
    GeneSpec(
        name="diet_animal_derived",
        cost=0.0,
        expression_mode=ExpressionMode.UNIT_INTERVAL,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How a gut is split between plant and animal food: 0 is a pure herbivore, 1 a pure "
            "carnivore, and what is given to one side is taken from the other. An allocation "
            "rather than a pair of capacities, because two capacities can both rise and this "
            "cannot (#102, #146). Free: being allocated for food this world does not hold is its "
            "own price, immediately."
        ),
    ),
    GeneSpec(
        name="maturity_age",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Ticks an animal must live before it seeks a mate at all. A gene rather than a "
            "constant, because age at first reproduction is among the most strongly selected "
            "life-history traits there is and a world that fixes it decides by hand what the "
            "environment should decide (§2.5, #20). Free: late maturity is already paid for in "
            "generations forgone."
        ),
    ),
    GeneSpec(
        name="gestation_length",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Ticks between conception and birth, carried as a negative starting age until the "
            "young is born (#20). A gene because life-history theory puts it under exactly the "
            "selection this world applies: a short gestation returns a parent to breeding sooner. "
            "Read as a magnitude, so a lineage drifting below zero is born at once rather than "
            "never. Free: a hurried young is its own price."
        ),
    ),
    GeneSpec(
        name="hunger_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily hunger counts in the drive contest. A gene rather than a constant, so "
            "temperament evolves rather than being designed (§2.5, #23) — an animal that weights "
            "hunger badly for its world is outcompeted by one that does not. Read as a magnitude, "
            "because a negative weight would invert the drive. Free: mis-weighting is its own "
            "price, immediately."
        ),
    ),
    GeneSpec(
        name="thirst_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily thirst counts in the drive contest. A gene rather than a constant, so "
            "temperament evolves rather than being designed (§2.5, #23) — an animal that weights "
            "thirst badly for its world is outcompeted by one that does not. Read as a magnitude, "
            "because a negative weight would invert the drive. Free: mis-weighting is its own "
            "price, immediately."
        ),
    ),
    GeneSpec(
        name="fear_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily fear counts in the drive contest. A gene rather than a constant, so "
            "temperament evolves rather than being designed (§2.5, #23) — an animal that weights "
            "fear badly for its world is outcompeted by one that does not. Read as a magnitude, "
            "because a negative weight would invert the drive. Free: mis-weighting is its own "
            "price, immediately."
        ),
    ),
    GeneSpec(
        name="lust_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily lust counts in the drive contest. A gene rather than a constant, so "
            "temperament evolves rather than being designed (§2.5, #23) — an animal that weights "
            "lust badly for its world is outcompeted by one that does not. Read as a magnitude, "
            "because a negative weight would invert the drive. Free: mis-weighting is its own "
            "price, immediately."
        ),
    ),
    GeneSpec(
        name="fatigue_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily fatigue counts in the drive contest. A gene rather than a constant, so "
            "temperament evolves rather than being designed (§2.5, #23) — an animal that weights "
            "fatigue badly for its world is outcompeted by one that does not. Read as a magnitude, "
            "because a negative weight would invert the drive. Free: mis-weighting is its own "
            "price, immediately."
        ),
    ),
    GeneSpec(
        name="thermal_weight",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "How heavily the thermal drive counts in the drive contest (#249). A gene rather than a "
            "constant, so temperament evolves rather than being designed (§2.5, #23). Read as a "
            "magnitude, because a negative weight would invert the drive. Free: mis-weighting is "
            "its own price, immediately."
        ),
    ),
    GeneSpec(
        name="thermal_acuity",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Thermal sense: scales the upkeep saving an animal perceives toward each heading, so a "
            "sharper sense notices a fainter gradient (#249). Charged like sight and scent acuity, "
            "because it only ever helps (§2.5)."
        ),
    ),
    GeneSpec(
        name="mutability",
        cost=0.0,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Floors the spread of an offspring's inherited draw, so a lineage evolves its own "
            "evolvability. Free: an unfit brood is its own price (#104)."
        ),
    ),
    GeneSpec(
        name="senescence_resistance",
        cost=0.01,
        expression_mode=ExpressionMode.MAGNITUDE,
        unit=Unit.DIMENSIONLESS,
        description=(
            "Damps how fast speed, sight and scent acuity degrade with age, with diminishing "
            "returns (§2.5, #239). Must charge a positive cost: it only ever reduces degradation, "
            "so a free one runs every lineage toward immortality. Maintenance and repair are "
            "metabolically expensive in real bodies too."
        ),
    ),
)
_GENE_NAMES = tuple(gene.name for gene in _GENES)


def demo_world_config(n_entities: int, seed: int) -> WorldConfig:
    """One world's coefficients: warm, green, and small enough to watch."""
    return WorldConfig(
        terrain=TerrainConfig(
            width=_GRID,
            height=_GRID,
            # Relief a tenth of extent, the ratio `TerrainConfig` asks callers to choose (#112).
            # Elevation shares x and y's unit, so this is directly a statement about how steep the
            # world looks — and about what crossing a ridge costs, since `climb_cost` below is
            # denominated in that same unit as `transport_cost`.
            min_elevation=0.0,
            max_elevation=_WORLD_EXTENT / 10.0,
            cell_size=_CELL_SIZE,
            seed=seed,
        ),
        # 30 at the equator against a neutral of 20 (below): every cell on this map sits on the hot
        # side, which is what `thermoregulation_rate`'s re-derivation reads off. In temperature
        # units, so 30 means only "ten above neutral" (#238).
        climate=ClimateConfig(
            equator_y=_WORLD_EXTENT / 2.0,
            equator_temperature=30.0,
            seasons=SeasonsConfig(
                year_length=_YEAR_LENGTH,
                # Half the latitude gradient: a summer pole climbs halfway to the equator's warmth
                # and a winter pole falls as far again below its mean. Safely short of the 1.0 at
                # which summer would invert the map (#159). See docs/spikes/thermal-divergence.md
                # for what it does to selection here.
                amplitude_fraction=0.5,
                # A spell's swing about the size of the map's whole latitude span, so weather is
                # felt on top of the season rather than lost under it.
                weather_amplitude=1.0,
                # About five weather systems across the map, each lasting ~a month (a 24th of the
                # year): long enough that an animal lives through a spell rather than a flicker.
                weather_scale=_WORLD_EXTENT / 5.0,
                weather_timescale=max(1, _YEAR_LENGTH // 24),
            ),
        ),
        plants=PlantsConfig(
            solar_constant=8.0,
            latitude_tilt=0.0,
            min_growth_temperature=0.0,
            optimal_growth_temperature=22.0,
            max_growth_temperature=45.0,
            nutrient_per_biomass=1.0,
            initial_soil_nutrients=400.0,
            senescence_rate=0.02,
            # The smallest rate measured that keeps soil paying for everything light, warmth and
            # water offer, so nutrients cannot pile up where nothing grows (#327). At 0.05 that
            # share still drifted below potential in two of six 30,000-tick replicates; at 0.1 it
            # held at 0.99-1.00 in every one (docs/spikes/soil-diffusion.md).
            soil_diffusivity=0.1,
            saturation_accumulation=20.0,
            max_rooting_depth=0.5,
            forage_diffusion=DiffusionConfig(range=4.0, climb_penalty=0.5),
        ),
        growth=GrowthConfig(
            # Grow when free rows fall below a tenth of the rows in use. Measured in
            # docs/spikes/conception-and-capacity.md: at the steepest growth a world managed about
            # 0.43% of occupancy allocated per tick, so a tenth is roughly twenty ticks of runway
            # — and since `grow` doubles, it is reached rarely.
            reserve_fraction=0.1,
        ),
        speciation=SpeciationConfig(
            distance_genes=_SIGNATURE_GENES,
            ordinary=ORDINARY_PAIR_STEPS,
            threshold=SPECIATION_THRESHOLD,
            # A placeholder for what #99's `selfing_rate` should decide (see SpeciationConfig):
            # enough animals that a daughter is a breeding population and not a stray family.
            min_founders=SPLIT_FOUNDERS,
            # About one founding generation (120 ticks). Isolation takes hundreds of them to
            # reach a split, so a check once a generation cannot be meaningfully late.
            every_n_ticks=round(_GENERATION_TICKS),
        ),
        conception=ConceptionConfig(
            # World units. A contact distance, not a search radius: finding each other is the lust
            # drive's business (#188), and by the time two animals are this close they have walked.
            contact_range=2.0,
            # Energy units, moved out of the parents rather than charged and burned. Under a
            # founder's 180 so a healthy adult can breed more than once before feeding back up —
            # the breeding interval is emergent from that rather than being a constant.
            offspring_energy=60.0,
            maturity_gene="maturity_age",
            gestation_gene="gestation_length",
        ),
        diet=DietConfig(
            animal_derived_gene="diet_animal_derived",
            # Above 1 so a generalist is strictly worse than a specialist at that specialist's own
            # food (#146). At 2 an even split converts a quarter as well as a pure herbivore,
            # which in a world holding only plants is a strong pull toward herbivory — and that
            # pull is the point: nothing here declares these creatures herbivores.
            frontier_exponent=2.0,
        ),
        predation=PredationConfig(
            # Half the mating range: reaching a mate is a meeting and reaching prey is a catch.
            strike_range=1.0,
            # Energy units taken out of an equally-sized victim at full flesh allocation. Set
            # against a founder's 180 and a settled adult's ~50, so a committed carnivore kills a
            # healthy grazer in one or two strikes rather than gnawing it for a dozen ticks — the
            # force limit, deliberately an order of magnitude above `intake_rate`'s gut limit.
            strike_power=60.0,
        ),
        hydration=HydrationConfig(
            # A fraction of its reserve an animal loses per tick in neutral air. At 0.004 a full
            # animal is dry in ~250 ticks of never drinking, against a ~1,000-tick lifespan — so
            # water is a regular errand rather than a background hum or an emergency.
            loss_rate=0.004,
            # Per temperature unit above neutral. At 20 over, loss doubles: a hot valley is a place
            # you must leave to drink, which is what makes climate shape where a herd lives.
            heat_scaling=0.05,
            neutral_temperature=20.0,
            # Twenty-five times the neutral loss rate, so a drink takes ~10 ticks from bone dry.
            # Long enough that the water's edge is a place a predator can find you (#179), short
            # enough that drinking is not most of a life. Tuned against `loss_rate` as one pair.
            drink_rate=0.1,
            # Water advertises itself further than grass does: a lake is a landmark, and a herd
            # that cannot find one from outside it dies of thirst beside it.
            reachability=DiffusionConfig(range=12.0, climb_penalty=0.5),
        ),
        carrion=CarrionConfig(
            # A carcass loses a twentieth of itself per tick, so half of it is gone in ~14 ticks.
            # Long enough that a predator eating at `intake_rate` can finish a kill it stays with,
            # short enough that the ground does not fill with meat nobody claims — the two halves
            # of "is a kill worth defending", tuned as one against `intake_rate` (§2.1).
            decay_rate=0.05,
        ),
        # Twenty born animals: the fewest a cull may leave and still have the species regrow to
        # the founding 200 within ten generations, in 120 of 120 runs (#28, decision 1; re-measured
        # for #179 in docs/spikes/viable-population.md). Sixteen recover 116 times in 120 and six 35
        # times in 40. A pair recovers 11 times in 40, so a guard of two would often allow a cull
        # that looks like the extinction it promised to prevent. Re-measured when a MAJOR lands.
        cull=CullConfig(survivors=20),
        # How the player's hunters are bred (#164). The share is what the runs that showed hunters
        # last were at. Litters of ten reached every goal in 10 to 171 generations from lines of 20
        # to 200 animals over four grown worlds, so 500 is a stop and not a limit anything meets
        # (docs/spikes/introduced-hunters.md).
        breeding=BreedingConfig(meat_share=0.95, litter=10, max_generations=500),
        feeding=FeedingConfig(
            # Chosen so a *naive* founder population is viable, which is a stricter and temporary
            # requirement than it looks: nothing dies (#21) and nothing breeds (#20), so selection
            # cannot move the diet distribution and the rate has to carry animals that were badly
            # allocated by chance. Measured in docs/spikes/grazing-equilibrium.md over 3 seeds and
            # 2,500 ticks: 10% of founders viable at 2.5, 47% at 6.0, 66% here. Revisit once #20
            # and #21 let selection do this work instead — it should look generous by then.
            intake_rate=9.0,
            # No gut extracts everything: the remainder is faeces, and it is what fertilises the
            # ground a herd grazes over.
            assimilation_max=0.5,
            size_gene="size",
        ),
        # The plume's e-folding distance (#262), so a nose three times keener smells a mate about
        # 11 units further off. Chosen at 10 under #251's box blur, as the narrowest range whose
        # plume reached two founders 30 apart, and kept when the kernel became exponential: the
        # threshold below now sets the reach, and range 7, the box's spread, read the same in
        # every bench (docs/spikes/scent-range.md). The field is shared, so fear reads this too.
        cue_field=CueFieldConfig(diffusion_range=10.0),
        metabolism=MetabolismConfig(
            basal_rate=0.05,
            # Per squared temperature unit (#176), re-derived from the linear 0.01 per unit rather
            # than carried over: divided by the 8.0 units this map's mean cell sits from neutral
            # (26.2-29.4 against 20), so the typical animal's bill is what it was and only the
            # curve's shape moved. Re-derive it, not keep it, if the climate or neutral changes.
            thermoregulation_rate=0.00125,
            # A bone-dry animal pays six times its ordinary upkeep, so it burns a full pool in a
            # few dozen ticks rather than surviving indefinitely on fat. This is the whole of how
            # thirst kills (#156) — tuned against `HydrationConfig.loss_rate` as one pair.
            dehydration_penalty=5.0,
            neutral_temperature=20.0,
            heat_tolerance_gene="heat_tolerance",
            cold_tolerance_gene="cold_tolerance",
        ),
        genetics=GeneticsConfig(
            mutability_gene="mutability",
            drift_margin=2.0,
            senescence=SenescenceConfig(
                resistance_gene="senescence_resistance",
                # Per tick lived, tuned toward §2.1's lifespan row (~680 ticks here) as an outcome
                # rather than set as one (docs/spikes/senescence.md). Retuned from 0.002 when the
                # gut began to age too (#244): decay now also cuts what each mouthful yields, so the
                # same rate kills far earlier. Over 5 seeds x 4,000 ticks, 0.001 puts the 90th
                # percentile of age at death at ~570 and keeps every seed above 3,100 animals;
                # 0.002 cut it to ~430 and dropped two seeds to ~2,490, and 0.0005 was within noise
                # of 0.001 but dropped one seed to 2,292.
                base_decay=0.001,
                # The performance traits §2.5 names. Agility and haste are left out on the
                # narrowest reading of "speed, sight and scent acuity" (#239).
                decaying_genes=("speed", "sight", "scent_acuity"),
            ),
        ),
        movement=MovementConfig(
            speed_gene="speed",
            size_gene="size",
            agility_gene="agility",
            haste_gene="haste",
            transport_cost=0.5,
            exertion_premium=2.0,
            climb_cost=1.0,
            # The pace an animal uses when moving buys it nothing over standing still. Everything
            # above this is bought with `haste` against a real utility advantage, and the gap to 1
            # is what the premium finally has to multiply (#203).
            walking_pace=0.4,
            # Per world unit of depth (#143): the deepest water on this map (1.76) hauls at 4.5x the
            # dry rate, a typical lake (median depth 0.13-0.37) at 1.3-1.7x, and a drinking margin
            # under 0.1 deep at under 1.2x. Measured, not chosen: over 3 maps x 8 runs x 900 ticks,
            # 2 is the largest of 0/1/2/4/8/16 whose population and dehydration are
            # indistinguishable from 0, and it cuts crossings through deep water by about 15%. At 4
            # the minimum population and dehydration start to move; at 8 the final population
            # falls by a third (docs/spikes/water-drag.md).
            drag=2.0,
        ),
        exertion=ExertionConfig(recovery_rate=0.2),
        hunger=HungerConfig(
            weight_gene="hunger_weight", satiation_energy=200.0, detection_threshold=0.5, sight_gene="sight"
        ),
        thirst=ThirstConfig(
            weight_gene="thirst_weight",
            # The reachable-water reading below which no water has been found. Set against a
            # diffusion range of 12, so a herd notices a lake from well outside it but not from
            # across the map — the acuity gate hunger and fear both already use (#93).
            detection_threshold=0.02,
        ),
        fear=FearConfig(
            weight_gene="fear_weight",
            scent_acuity_gene="scent_acuity",
            aversion_genes=_AVERSION_GENES,
            detection_threshold=0.05,
            saturation=1.0,
        ),
        lust=LustConfig(
            weight_gene="lust_weight",
            maturity_gene="maturity_age",
            scent_acuity_gene="scent_acuity",
            # Set against a *single* mate's plume, not a crowd's (#251): one typical animal
            # (emission ~1, signature dot ~2) reads 0.005 next to it at range 10, falling by e
            # every 10 units. At 1e-4 that mate is perceived out to 32, 39 and 43 units at acuity
            # 0.5, 1 and 1.5, so even the dullest founder notices one 30 units off. Re-derived for
            # #262's exponential kernel: two founders 30 apart breed 23/32 here, 24/32 at 5e-5 and
            # 17/32 at 3e-4, which held #251's 27-unit reach (and matched the box blur's 18/32).
            # 1e-4 is the stricter of the two that do equally well, the rule #251 chose by. Fear
            # and hunger keep their own thresholds; this is lust's alone
            # (docs/spikes/scent-range.md).
            detection_threshold=1e-4,
            breeding_energy=120.0,
            abundant_energy=250.0,
        ),
        fatigue=FatigueConfig(
            weight_gene="fatigue_weight",
            exertion_saturation=20.0,
            # Measured, not chosen (§8.5, docs/spikes/who-steers.md). At the 1.0 this replaces,
            # fatigue's spread across options was 0.93 against hunger's 0.20 — it decided every
            # direction in the world while hunger, which ranks the food correctly 0.998 of the
            # time, decided none (#207). At 0.25 that spread is 0.34, comparable to the
            # commitment band's 0.29, and population and condition are unchanged: this is a
            # latent pathology removed rather than an equilibrium moved.
            travel_effort=0.25,
            # World units of ascent. Roughly twice the *largest* rise measured between an animal
            # and one of its candidates (p50 0.33, p99 1.46, max 1.87 over a settled world), so
            # the discount is gentle and graded across the whole observed range rather than
            # saturating on ordinary ground. At 1.0 — comparable to the biggest rises — fatigue
            # steered downhill hard enough to cost condition (energy 57.0 against 60.4) while
            # leaving its spread at 0.55, still the loudest voice in the contest.
            climb_tolerance=4.0,
        ),
        thermal=ThermalConfig(
            weight_gene="thermal_weight",
            acuity_gene="thermal_acuity",
            detection_threshold=_THERMAL_THRESHOLD,
            saturation_upkeep=_THERMAL_SATURATION,
        ),
        behaviour=BehaviourConfig(
            # Eight headings is enough that a forager can follow a gradient without the walk
            # visibly staircasing, and the per-entity jitter makes the effective resolution
            # continuous across the population.
            n_candidates=8,
            # One diffusion range: the distance over which the forage field carries information,
            # so it is the furthest a candidate reading can vouch for.
            look_ahead=4.0,
            commitment_gene="commitment",
            choice_temperature_gene="choice_temperature",
        ),
        scent_genes=ScentGenes(emission_gene="scent_emission", signature_genes=_SIGNATURE_GENES),
        genes=_GENES,
        # Naive founders (§2.5, #101): a uniform draw over the whole cue space rather than a chosen
        # point, so nothing here writes down what a lineage smells like or what frightens it.
        founder_gene_ranges={
            "size": (0.8, 1.2),
            "speed": (1.0, 3.0),
            # World units per tick per tick, against top speeds of 1–3 and sizes around 1, so a
            # founder needs roughly two to five ticks to reach its own top speed from rest and as
            # long again to reverse. Wide enough that founders differ in nimbleness from the first
            # generation, which is what selection needs to build a predator and its prey out of.
            "agility": (0.3, 0.9),
            "heat_tolerance": (0.0, 0.5),
            "cold_tolerance": (0.0, 0.5),
            "sight": (2.0, 6.0),
            "scent_emission": (0.5, 1.5),
            "scent_acuity": (0.5, 1.5),
            # One point in cue space, not all of it (#16, the owner's decision). Founders spread
            # over (0, 1) are a dozen overlapping pools rather than one population: the first fence
            # pens a small sample of that spread, its mean lands far from everyone else's at once,
            # and yet its members overlap the outside as mates (docs/spikes/
            # speciation-signature.md). A band of 0.1 starts one interbreeding population, so any
            # later split is drift and isolation. 0.5 is the middle of the old range, so the
            # aversion directions founded over (-1, 1) meet the same air on average.
            **{name: (0.45, 0.55) for name in _SIGNATURE_GENES},
            **{name: (-1.0, 1.0) for name in _AVERSION_GENES[0] + _AVERSION_GENES[1]},
            # Around the 0.02 the drift spike measured as a working mutation-drift balance, drawn
            # rather than fixed so founders vary in evolvability like anything else
            # (docs/spikes/speciation-drift.md).
            "mutability": (0.01, 0.03),
            # Around the thermal tolerances' founding band: a magnitude damping a rate through `1 +`,
            # so the same 0-0.5 spans "no repair" to a third slower decline.
            "senescence_resistance": (0.0, 0.5),
            # Around the 0.15 this was as a constant, which is a band of 0.3 against drive
            # utilities that reach 1 — enough to hold a bearing through indifferent ground and not
            # enough to hold one against an appetite. Drawn rather than fixed, so founders differ
            # in doggedness and selection has something to act on from the first generation.
            "commitment": (0.05, 0.25),
            # Drive weights, drawn around 1 so founders differ in temperament from the first
            # generation and selection has something to act on (§2.5, #23).
            "hunger_weight": (0.6, 1.4),
            # Founded like every other drive since #156. It sat at (0.1, 0.3) — an order of
            # magnitude quieter — purely because thirst had no mechanic behind it, and a drive
            # that wants what it cannot have is a drive that must be silenced. Now that water can
            # be lost, found and drunk, the damping is not a tuning choice to keep but a
            # workaround to delete.
            "thirst_weight": (0.6, 1.4),
            "fear_weight": (0.6, 1.4),
            "lust_weight": (0.6, 1.4),
            "fatigue_weight": (0.6, 1.4),
            "thermal_weight": (0.6, 1.4),
            # Around 1, the same band as scent acuity, so founders differ in how finely they read a
            # gradient and selection has something to act on (#249).
            "thermal_acuity": (0.5, 1.5),
            # Around zero, so `exp` puts founding temperatures around 1 — the scale at which a
            # utility difference of one is a decisive preference rather than a faint one.
            "choice_temperature": (-0.3, 0.3),
            # Read through `exp`, so this founds haste between 1 and about 4. Chosen against a
            # measurement rather than by feel (§8.5): over 400 founders at tick 60 the drive
            # advantage of the best option over resting has a median of ~0 and a 99th percentile
            # of ~0.2, so haste 1 leaves even a strongly-motivated animal ambling at 0.44 while
            # haste 4 puts it at 0.73 — the band across which the gene visibly does something.
            # Founders therefore differ from "barely hurries" to "hurries readily", which is what
            # selection needs to act on. See docs/spikes/pace-and-momentum.md.
            "haste": (0.0, 1.4),
            # Spread across zero, which the logistic squash reads as allocations either side of an
            # even split. Founders are therefore *undecided* about what they eat rather than
            # declared herbivores — this world holds only plants, so selection settles it within a
            # few generations, and that is the point (§2.5, #101: founders are naive).
            "diet_animal_derived": (-1.0, 1.0),
            # Ticks. Wide, and low relative to a lifetime, so founders differ in how soon they
            # breed and selection has something to act on from the first generation.
            # Named constants because the calendar is derived from them (`_YEAR_LENGTH`).
            "maturity_age": _FOUNDER_MATURITY,
            # Ticks. Short against a lifetime, and drawn so founders differ from generation one.
            "gestation_length": _FOUNDER_GESTATION,
        },
        n_founders=n_entities,
        founder_energy=180.0,
    )


# The temperate world's climate (#261), fitted over seeds 1-8 in docs/spikes/thermal-drive.md §5
# against two conditions rather than chosen by feel.
#
# Both gradients ten times the demo world's, scaled together so a peak stays about as cold as a pole
# (#112's pair). The demo map spans ~2 temperature units pole to equator, which is why a whole
# season cannot carry it across neutral; ten times that puts ~20 between them and swings a winter
# pole ~10 below its mean, while `amplitude_fraction` is left at the demo's 0.5 (#159's guard).
_TEMPERATE_GRADIENT_SCALE = 10.0
# With those gradients, the equator temperature that puts about half the map's ground-and-year on
# each side of neutral (0.48 measured) — the comfortable band then sits mid-map on average and
# sweeps poleward in summer (78% of ground above neutral) and back in winter (28%). It also lands
# the mean squared deviation from neutral at 68.6 against the demo world's 66.1, so the shared
# `thermoregulation_rate`, derived from exactly that quantity (#176), needs no re-derivation: the
# climate moves *where* the bill falls, not how large it typically is.
_TEMPERATE_EQUATOR_ABOVE_NEUTRAL = 18.0


def temperate_world_config(n_entities: int, seed: int) -> WorldConfig:
    """The demo world under a climate that straddles neutral, so seasons can move the comfortable
    ground (#261). Everything but the climate is the demo world's, by construction."""
    demo = demo_world_config(n_entities, seed)
    climate = dataclasses.replace(
        demo.climate,
        equator_temperature=(
            demo.metabolism.neutral_temperature + _TEMPERATE_EQUATOR_ABOVE_NEUTRAL
        ),
        latitude_gradient=_TEMPERATE_GRADIENT_SCALE * demo.climate.latitude_gradient,
        lapse_rate=_TEMPERATE_GRADIENT_SCALE * demo.climate.lapse_rate,
    )
    return dataclasses.replace(demo, climate=climate)


# Every 20 ticks, keeping 2,000 samples — the last 40,000 ticks, which at §2.1's rates is about
# four sim-months, or two generations. Long enough that a trait mean visibly moves across the
# window, and fine enough that a population crash does not fall between two samples.
DEMO_METRICS = MetricsConfig(every_n_ticks=20, history_limit=2_000)

# What the player starts with. A round number and openly arbitrary. Culling costs one per animal
# (#26) and a fence two per world unit of perimeter (#27), so this is a few pens or a few hundred
# animals' worth of stewardship before income (below) has had time to matter.
DEMO_BUDGET = 500.0

# Income (#308): ecosystem value, paid on the fewest animals alive over the last generation. The
# window is the world's own generation time, as the seasonal year is (§2.1), so retuning the
# founders' breeding ranges moves it with them.
#
# The two rates are starting points for playtests (#292 phase 5), set against the prices above. A
# world holding 1,000 animals earns 0.1 a tick, 144 a sim-day (24 real minutes at the live rate):
# about one 70-unit pen a day. The floor is a tenth of that, 14.4 a sim-day, so a world that has
# crashed can still buy a small cull or a short fence within a few days.
DEMO_INCOME = IncomeConfig(per_animal=1e-4, floor=0.01, window=round(_GENERATION_TICKS))


def build_demo_world(seed: int, n_entities: int) -> World:
    """The assembled world the viewer runs, reproducible from `seed`.

    Generation is a pure function of `seed` (§2.2): the simulation itself is non-deterministic, but
    a world the viewer cannot rebuild is one whose crash cannot be replayed.
    """
    return _compose(demo_world_config(n_entities, seed), seed)


def build_temperate_world(seed: int, n_entities: int) -> World:
    """The temperate world (#261), composed exactly as the demo world is (#268)."""
    return _compose(temperate_world_config(n_entities, seed), seed)


def _compose(config: WorldConfig, seed: int) -> World:
    """Assemble a viewer world and attach what the viewer reads. Shared by both builders so they
    can differ only in config: a temperate world built without a recorder would be one whose
    migration nobody could chart."""
    world = build_world(config, seed=seed)
    # Attached rather than assembled, because a recorder reads a finished world and `core/` must
    # stay importable without `metrics/` (§4). This is the composition root doing composition.
    history = MetricHistory(
        world.store,
        world.genetics,
        world.plants,
        world.speciation,
        world.genes.vocabulary,
        DEMO_METRICS,
    )
    ledger = Interventions(balance=DEMO_BUDGET)
    world.loop.metrics = history
    world.loop.interventions = ledger
    Income(DEMO_INCOME, history, ledger)
    return world


# The worlds the viewer can open, by the name a person types (#268). Two entries, so a mapping and
# not a framework; #101's evolved starting states may replace it.
WORLDS = {"demo": build_demo_world, "temperate": build_temperate_world}
# Every measurement so far runs on the demo world, so it is what opens when nothing is asked for.
DEFAULT_WORLD = "demo"

# How a served demo world keeps time (#32, #36). One tick per real second is §2.1's live rate.
# While watched it wakes every second, so a viewer sees each tick as it happens. Away, it wakes
# hourly for as long as the absence lasts (#321). A wake pays the whole debt, so the interval is
# the most a returning player can owe: decaying to daily, as §2.4's example does, left a return a
# day in owing up to 86,400 ticks, 60-72 minutes of catch-up at the 20-24 ticks a second the
# #292 pilot measured, for no saving in total compute. The temperate world differs from the demo
# only in its sky (#261), so it keeps time the same way.
DEMO_PACING = Pacing(
    ticks_per_second=1.0,
    schedule=WakeSchedule(watched_interval=1.0, absent=(Stage(until=math.inf, interval=3_600.0),)),
    # Under the slowest stretch of a settled world (#307, §8.5). A rate the median sustains would
    # still fall behind in the slow windows, and a fast-forward that falls behind leaves a debt paid
    # after the player leaves. Re-measured for #330 once soil spreading (#327) made settled worlds
    # larger: over seeds 0-2 and ticks 3,000-15,000 (2,700-7,800 animals), 250-tick windows ran
    # 5.1-26.7 ticks a second, median 11.8, with six worlds timed at once
    # (docs/spikes/pace-ceiling.md). #307 had measured 4.6-13.3.
    fastest_ticks_per_second=4.0,
)
PACING = {"demo": DEMO_PACING, "temperate": DEMO_PACING}


def build_named_world(name: str, seed: int, n_entities: int) -> World:
    """Build the world called `name`, refusing loudly rather than falling back to the demo world
    (§8.7): a typo that silently opened the wrong climate would be read as a result."""
    try:
        build = WORLDS[name]
    except KeyError:
        raise ValueError(
            f"unknown world {name!r}; choose one of: {', '.join(WORLDS)}"
        ) from None
    return build(seed, n_entities)


def pacing_for(name: str) -> Pacing:
    """How the world called `name` keeps time when it is served. Refuses an unknown name, as
    `build_named_world` does."""
    try:
        return PACING[name]
    except KeyError:
        raise ValueError(f"unknown world {name!r}; choose one of: {', '.join(PACING)}") from None
