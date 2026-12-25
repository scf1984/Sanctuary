// What each gene means to a player. The registry's own descriptions are written for whoever changes
// the physics, so they stay on the core side. A gene without an entry shows its own name rather than
// nothing, so a widened vocabulary (CLAUDE.md §2.3) is still drawn.

const MEANING: Readonly<Record<string, readonly [string, string]>> = {
  size: ["Size", "Bigger animals eat more and hit harder, and cost more to run and move"],
  speed: ["Speed", "Top speed, in world units a tick"],
  agility: ["Agility", "How sharply it can turn and stop"],
  haste: ["Haste", "How readily it hurries when it wants something"],
  heat_tolerance: ["Heat tolerance", "Makes hot ground cheaper to live on"],
  cold_tolerance: ["Cold tolerance", "Makes cold ground cheaper to live on"],
  sight: ["Sight", "How faint a sign of food it notices"],
  scent_emission: ["Scent strength", "How strongly it smells to others: easier to find, for mates and enemies"],
  scent_acuity: ["Sense of smell", "How far away it can smell others"],
  choice_temperature: ["Curiosity", "High explores; low takes the best option it sees"],
  commitment: ["Commitment", "How stubbornly it keeps its heading"],
  diet_animal_derived: ["Meat in diet", "0 eats only plants, 1 only meat. It also decides how hard it attacks"],
  maturity_age: ["Age at maturity", "Ticks before it looks for a mate"],
  gestation_length: ["Gestation", "Ticks from conception to birth"],
  hunger_weight: ["Hunger", "How much food matters when it decides"],
  thirst_weight: ["Thirst", "How much water matters when it decides"],
  fear_weight: ["Fear", "How much danger matters when it decides"],
  lust_weight: ["Mating urge", "How much finding a mate matters when it decides"],
  fatigue_weight: ["Tiredness", "How much rest matters when it decides"],
  thermal_weight: ["Comfort", "How much temperature matters when it decides"],
  thermal_acuity: ["Temperature sense", "How small a temperature difference it notices"],
  mutability: ["Mutability", "How different its young can be from it"],
  senescence_resistance: ["Slow ageing", "How well it keeps its speed and senses with age"],
};

export interface Meaning {
  readonly label: string;
  readonly help: string;
}

export function meaning(gene: string): Meaning {
  const known = MEANING[gene];
  if (known !== undefined) return { label: known[0], help: known[1] };
  const label = gene.replaceAll("_", " ");
  return { label: label.charAt(0).toUpperCase() + label.slice(1), help: gene };
}

/** The numbered genes: positions and directions in scent space, which mean nothing one at a time.
 * The Species map is where they are read together. */
export function isScentGene(gene: string): boolean {
  return /_\d+$/.test(gene);
}

/** A trait's value, with as many digits as its size calls for. */
export function traitNumber(value: number): string {
  const size = Math.abs(value);
  return value.toFixed(size >= 20 ? 0 : size >= 1 ? 2 : 3);
}
