import { describe, expect, it } from "vitest";

import type { FieldView, Sample } from "../api/values";
import { LAYERS, LAYER_GROUPS, gradient, layerPixels, tint } from "../map/layers";
import { died, type Positions } from "./frames";
import { isScentGene, meaning } from "./traits";
import { recent, trend } from "./trends";

function sample(tick: number, living: number, conceptions: number, deaths: number): Sample {
  return {
    $type: "Sample", tick, living, conceptions, deaths, gestating: 0, species_living: [living], species_divergence: [0],
    median_energy: 50, standing_biomass: 1000, soil_nutrients: 0, exported_nutrients: 0,
    gene_names: [], expressed_mean: [], expressed_spread: [],
  };
}

function at(tick: number, ids: number[]): Positions {
  return {
    tick,
    ids: Float64Array.from(ids),
    x: Float32Array.from(ids, (id) => id * 10),
    y: Float32Array.from(ids, (id) => id * 10 + 1),
    species: new Int32Array(ids.length),
  };
}

describe("trend", () => {
  const samples = [sample(20, 100, 0, 0), sample(40, 110, 12, 2), sample(60, 130, 24, 4), sample(80, 120, 0, 10)];

  it("turns counts per sample into a rate per hour", () => {
    const points = trend(samples, 100);
    expect(points.map((p) => p.tick)).toEqual([40, 60, 80]);
    expect(points[0]?.conceived).toBeCloseTo(36);
    expect(points[0]?.died).toBeCloseTo(6);
  });

  it("pools samples without losing a birth or a death", () => {
    const [first, second] = trend(samples, 2);
    expect(first?.living).toBe(120);
    // 36 conceived over 40 ticks, then none over 20.
    expect(first?.conceived).toBeCloseTo(54);
    expect(second?.died).toBeCloseTo(30);
  });

  it("has nothing to draw before a second sample", () => {
    expect(trend([sample(20, 100, 0, 0)], 10)).toEqual([]);
    expect(recent([sample(20, 100, 0, 0)], 60)).toBeNull();
    expect(recent([], 60)).toBeNull();
  });

  it("totals the recent past, and says how much of it there is", () => {
    expect(recent(samples, 40)).toEqual({ conceived: 24, died: 14, ticks: 40 });
    expect(recent(samples, 9999)).toEqual({ conceived: 36, died: 16, ticks: 60 });
  });
});

describe("died", () => {
  it("is everyone in the earlier frame and not the later, where they were last seen", () => {
    expect(died(at(1, [1, 2, 3]), at(2, [2, 4]))).toEqual([[10, 11], [30, 31]]);
  });

  it("reads a world restored to an earlier tick as no deaths", () => {
    expect(died(at(9, [1, 2, 3]), at(2, [2]))).toEqual([]);
  });
});

describe("layerPixels", () => {
  it("tints against the world's reference, not the field's own maximum", () => {
    const bytes = new Uint8Array(Float32Array.from([0, 5, 10, 40]).buffer);
    const view: FieldView = {
      $type: "FieldView", layer: "biomass", low: 0, reference: 10,
      values: { $type: "Column", dtype: "<f4", shape: [2, 2], data: btoa(String.fromCharCode(...bytes)) },
    };
    const { rgba } = layerPixels(view, { ...LAYERS.biomass!, color: 0x010203 });
    expect([...rgba.slice(4, 7)]).toEqual([1, 2, 3]);
    expect([rgba[3], rgba[7], rgba[11], rgba[15]]).toEqual([0, 108, 217, 217]);
    // Measured from the scale's low end, which is not zero for a temperature.
    expect(layerPixels({ ...view, low: 5 }, LAYERS.biomass!).rgba[7]).toBe(0);
  });

  it("runs temperature from cold through clear to hot", () => {
    const layer = LAYERS.temperature!;
    expect(tint(layer, 0)).toEqual({ color: layer.cold, alpha: 0.85 });
    expect(tint(layer, 0.5).alpha).toBe(0);
    expect(tint(layer, 1)).toEqual({ color: layer.color, alpha: 0.85 });
  });

  it("lifts a trace of meat so it can be seen, and still orders it below more meat", () => {
    const meat = LAYERS.carrion!;
    expect(tint(meat, 0.02).alpha).toBeGreaterThan(0.1);
    expect(tint(meat, 0.02).alpha).toBeLessThan(tint(meat, 0.5).alpha);
    expect(tint(meat, 0).alpha).toBe(0);
  });

  it("draws the legend with the map's own tints, and puts every layer in the menu", () => {
    expect(gradient(LAYERS.biomass!)).toContain("rgb(120 225 40 / 0.85)");
    for (const layer of Object.values(LAYERS)) expect(LAYER_GROUPS).toContain(layer.group);
  });
});

describe("meaning", () => {
  it("shows a gene nobody has described by its own name", () => {
    expect(meaning("night_vision").label).toBe("Night vision");
    expect(meaning("speed").label).toBe("Speed");
  });

  it("knows the numbered scent genes", () => {
    expect(isScentGene("signature_3")).toBe(true);
    expect(isScentGene("scent_acuity")).toBe(false);
  });
});
