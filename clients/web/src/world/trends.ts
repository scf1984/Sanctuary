// The recorded history as chart series (#369). The numbers were reduced by the world (§4); this only
// pools neighbouring samples so a line has about as many points as it has pixels to draw them in,
// and turns counts per sample into a rate, which is what lets two stretches be compared.

import type { Sample } from "../api/values";

const TICKS_PER_HOUR = 60;

export interface Point {
  readonly tick: number;
  readonly living: number;
  /** Per sim-hour. */
  readonly conceived: number;
  readonly died: number;
  readonly grass: number;
  readonly energy: number;
}

/** At most `limit` points, oldest first, each the average of the samples it covers. The first
 * sample is only a starting line: it has no earlier reading for births and deaths to count from. */
export function trend(samples: readonly Sample[], limit: number): Point[] {
  const per = Math.max(1, Math.ceil((samples.length - 1) / limit));
  const points: Point[] = [];
  for (let start = 1; start < samples.length; start += per) {
    const pool = samples.slice(start, start + per);
    const last = pool[pool.length - 1] as Sample;
    const hours = (last.tick - (samples[start - 1] as Sample).tick) / TICKS_PER_HOUR;
    const mean = (read: (sample: Sample) => number) => pool.reduce((sum, s) => sum + read(s), 0) / pool.length;
    const rate = (read: (sample: Sample) => number) => pool.reduce((sum, s) => sum + read(s), 0) / hours;
    points.push({
      tick: last.tick,
      living: mean((s) => s.living),
      conceived: rate((s) => s.conceptions),
      died: rate((s) => s.deaths),
      grass: mean((s) => s.standing_biomass),
      energy: mean((s) => s.median_energy),
    });
  }
  return points;
}

/** What was conceived and what died over the last `ticks` recorded, and the ticks that covers. */
export function recent(samples: readonly Sample[], ticks: number): { conceived: number; died: number; ticks: number } | null {
  const last = samples[samples.length - 1];
  if (last === undefined) return null;
  const from = samples.findIndex((sample) => sample.tick >= last.tick - ticks);
  const counted = samples.slice(from + 1);
  if (counted.length === 0) return null;
  return {
    conceived: counted.reduce((sum, s) => sum + s.conceptions, 0),
    died: counted.reduce((sum, s) => sum + s.deaths, 0),
    ticks: last.tick - (samples[from] as Sample).tick,
  };
}
