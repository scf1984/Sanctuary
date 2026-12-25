"""Introducing a hunter species, bred from animals the world already has (#164, #179).

The player takes some of a species as breeding stock, and what comes back is a new species of
meat-eaters raised from them (`core.genetics.breeding`). Two rules shape it:

- **No genome is authored** (§2.5). The hunters are bred, by the inheritance every birth uses, so
  they carry whatever their stock carried, and a different herd gives different hunters.
- **No energy arrives with them** (§2.5's closed loop). Each hunter stands where one of the stock
  stood and holds exactly the energy that animal held. There is no grace period after that: hunters
  put into a world with too little to eat starve, and that is the world's answer.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from core.behaviour.movement import Movement
from core.ecology.diet import Diet
from core.entities.store import EntityStore
from core.genetics.breeding import BreedingConfig, breed_hunters
from core.genetics.service import Genetics
from core.genetics.speciation import Speciation, Split
from core.selection import Selection
from core.world.cull import CullConfig


class Introduce:
    """Take `count` born animals of a species, at random, and put the hunters bred from them in
    their places, as a species of their own.

    cull: the world's guard. Taking stock removes animals from a species exactly as a cull does, so
        it must leave the species able to regrow (§2.7).
    speciation: its distance genes and threshold are what "smells unlike the herd" means here, and
        its `min_founders` the fewest animals that make a species. Its lineage records the arrival.
    movement: puts each new animal on the ground under it.
    now: the tick the world has reached, read when this is applied, for the lineage to record.
    rng: the world's own generator, as a cull's is (#31).
    """

    name = "hunters"

    def __init__(
        self,
        genetics: Genetics,
        speciation: Speciation,
        diet: Diet,
        movement: Movement,
        store: EntityStore,
        cull: CullConfig,
        config: BreedingConfig,
        species_id: int,
        count: int,
        now: Callable[[], int],
        rng: np.random.Generator,
    ) -> None:
        if count < 1:
            raise ValueError(f"an introduction needs at least one animal, got {count}")
        self.genetics = genetics
        self.speciation = speciation
        self.diet = diet
        self.movement = movement
        self.store = store
        self.cull = cull
        self.config = config
        self.species_id = species_id
        self.count = count
        self.now = now
        self.rng = rng

    def cost(self) -> float:
        """Two units an animal, twice a cull's price, since breeding a hunter also spends the animal
        it came from. A placeholder like the fence's and the cull's: all three are tuned together in
        the playtest (#292 phase 5)."""
        return 2.0 * self.count

    def refusal(self) -> Optional[str]:
        """Checked at the boundary, as every intervention is: the herd may have shrunk since."""
        alive = len(self._living())
        if alive == 0:
            return f"species {self.species_id} has no living members"
        fewest = self.speciation.config.min_founders
        if self.count < fewest:
            return f"a new species needs at least {fewest} animals, and {self.count} were asked for"
        left = alive - self.count
        if left < self.cull.survivors:
            return (
                f"taking {self.count} would leave {max(left, 0)} of species {self.species_id}; "
                f"this world keeps at least {self.cull.survivors} so a species can always regrow "
                "(§2.7 forbids eradicating a species by a single action)"
            )
        return None

    def apply(self, store: EntityStore) -> None:
        """Breed the line, then swap it in for the stock, one for one."""
        rows = self.rng.choice(self._living().to_indices(), size=self.count, replace=False)
        hunters, _ = breed_hunters(
            self.genetics,
            store.genes[rows],
            self.diet.animal_derived_index,
            self.speciation.columns,
            self.speciation.config.threshold,
            self.config,
            self.rng,
        )
        # Read before `release`. Released and allocated afresh rather than rewritten in place,
        # because an id means one animal for good (§2.3): a player following one of the stock must
        # not find it has become a hunter. The energy moves over at the pool's own float64 (#240),
        # so nothing the export ledger is owed goes missing (#214).
        x, y, energy = store.x[rows], store.y[rows], store.energy[rows]
        species = self.genetics.species.derive(self.species_id)
        store.release(store.row_ids()[rows])
        ids = store.allocate(
            self.count,
            x=x,
            y=y,
            energy=energy,
            health=np.ones(self.count, dtype=np.float32),
            species_id=np.full(self.count, species, dtype=np.int32),
            genes=hunters,
            # No direction is favoured, as for a founder (#175).
            choice_heading=self.rng.uniform(0.0, 2.0 * np.pi, self.count).astype(np.float32),
        )
        self.movement.settle(Selection.from_mask(np.isin(store.row_ids(), ids)))
        self.speciation.lineage.record_split(
            Split(
                species_id=species,
                parent_species_id=self.species_id,
                tick=self.now(),
                founders=self.count,
                introduced=True,
            )
        )

    def _living(self) -> Selection:
        """The species' born, living members. A gestating young is neither stock nor counted, for
        the reasons `Cull._living` gives."""
        return Selection.from_mask(
            self.store.alive & (self.store.age >= 0) & (self.store.species_id == self.species_id)
        )
