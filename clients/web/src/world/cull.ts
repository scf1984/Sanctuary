// What a cull may ask for (#28). The world refuses anything else at the boundary; this only keeps
// the control from offering a cull that is bound to be refused. The guard is the world's own
// number (WorldInfo.cull_survivors), never one the client chooses. Breeding hunters (#164) takes its
// stock out of a species exactly as a cull does, so it answers to the same guard and the same counts.

import type { Request } from "../api/values";

/** The two interventions that take a count of one species, at random. */
export type Taking = "cull" | "hunters";

/** What `taking` asks the world for. */
export function takingRequest(taking: Taking, species: number, count: number): Request {
  return taking === "cull"
    ? { $type: "CullRequest", species_id: species, count }
    : { $type: "IntroduceRequest", species_id: species, count };
}

/** The most a cull may take from a species with `living` born animals: everything above the guard. */
export function cullable(living: number, guard: number): number {
  return Math.max(living - guard, 0);
}

/** What the count field should hold after the player typed `typed`: a whole number from `fewest` to
 * the most that may be taken, or 0 when that is not enough. A cull may take one animal; hunters need
 * as many as found a species (WorldInfo.species_minimum). */
export function clampCount(typed: number, living: number, guard: number, fewest = 1): number {
  const most = cullable(living, guard);
  if (most < fewest) return 0;
  if (!Number.isFinite(typed)) return fewest;
  return Math.min(Math.max(Math.round(typed), fewest), most);
}

/** A first suggestion: a tenth of what may be taken, so the first click is a thinning, not a purge. */
export function suggestedCount(living: number, guard: number, fewest = 1): number {
  return clampCount(Math.ceil(cullable(living, guard) / 10), living, guard, fewest);
}
