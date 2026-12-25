// The map tinted by one of the world's fields (#369): grass, meat, temperature, scent. The scale is
// the world's own (`FieldView.low` to `reference`), never the field's current range, so a world being
// grazed bare darkens instead of rescaling to look lush.

import type { FieldView } from "../api/values";
import { decodeColumn } from "../api/wire";

export type LayerGroup = "Ground" | "Climate and water" | "What animals sense";

export interface Layer {
  readonly label: string;
  readonly group: LayerGroup;
  readonly help: string;
  readonly color: number;
  /** Given for a two-ended scale: `cold` at the low end, `color` at the high one, clear between. */
  readonly cold?: number;
  /** A field whose readings are mostly a small share of its full mark. Its tint follows the square
   * root of the value, or a trace would be too faint to see. */
  readonly traces?: boolean;
}

export const LAYER_GROUPS: readonly LayerGroup[] = ["Ground", "Climate and water", "What animals sense"];

export const LAYERS: Readonly<Record<string, Layer>> = {
  biomass: { label: "Grass", group: "Ground", help: "standing food for grazers", color: 0x78e128 },
  carrion: { label: "Meat", group: "Ground", help: "bodies left by attacks and culls, until eaten or rotted", color: 0xe34948, traces: true },
  soil_nutrients: { label: "Soil", group: "Ground", help: "nutrients in the ground, waiting to grow back", color: 0xbe46c8 },
  potential_growth: { label: "Growth potential", group: "Ground", help: "how fast grass could grow here now", color: 0xf5b428 },
  elevation: { label: "Height", group: "Ground", help: "how high the ground is; climbing costs energy", color: 0xf0f0eb },
  temperature: { label: "Temperature", group: "Climate and water", help: "now, between the coolest and hottest this world gets in a year", color: 0xff5a28, cold: 0x4a9bff },
  moisture: { label: "Moisture", group: "Climate and water", help: "how wet the ground is", color: 0x28d2d2 },
  water_depth: { label: "Water depth", group: "Climate and water", help: "deep water is slow and costly to cross", color: 0x3c78ff },
  scent: { label: "Smell of animals", group: "What animals sense", help: "how thick the air is with animal scent; fences hold it in", color: 0xff78d2, traces: true },
  forage_reach: { label: "Pull of grass", group: "What animals sense", help: "how much grass is within reach; hungry grazers head for more", color: 0xbef082 },
  carrion_scent: { label: "Smell of meat", group: "What animals sense", help: "leads meat-eaters to a body", color: 0xf5968c, traces: true },
  water_reach: { label: "Pull of water", group: "What animals sense", help: "how much water is within reach; thirsty animals head for more", color: 0x82b4ff },
};

/** Strongest tint: short of opaque, so the relief stays readable underneath. */
const MAX_ALPHA = 0.85;

/** The colour and the opacity in [0, 1] of a reading `share` of the way from empty to full. */
export function tint(layer: Layer, share: number): { color: number; alpha: number } {
  const at = Math.min(1, Math.max(0, share));
  if (layer.cold !== undefined) return { color: at < 0.5 ? layer.cold : layer.color, alpha: Math.abs(at - 0.5) * 2 * MAX_ALPHA };
  return { color: layer.color, alpha: (layer.traces ? Math.sqrt(at) : at) * MAX_ALPHA };
}

/** RGBA, row-major, one pixel per cell, transparent where the field is empty. */
export function layerPixels(view: FieldView, layer: Layer): { rows: number; cols: number; rgba: Uint8ClampedArray } {
  const { shape, values } = decodeColumn(view.values);
  const [rows, cols] = shape as [number, number];
  const rgba = new Uint8ClampedArray(rows * cols * 4);
  for (let i = 0; i < rows * cols; i++) {
    const { color, alpha } = tint(layer, ((values[i] as number) - view.low) / (view.reference - view.low));
    rgba[i * 4] = (color >> 16) & 255;
    rgba[i * 4 + 1] = (color >> 8) & 255;
    rgba[i * 4 + 2] = color & 255;
    rgba[i * 4 + 3] = alpha * 255;
  }
  return { rows, cols, rgba };
}

/** The legend's bar: the same tints the map uses, left to right from empty to full. */
export function gradient(layer: Layer): string {
  const stops = Array.from({ length: 9 }, (_, i) => {
    const { color, alpha } = tint(layer, i / 8);
    return `rgb(${(color >> 16) & 255} ${(color >> 8) & 255} ${color & 255} / ${alpha.toFixed(2)})`;
  });
  return `linear-gradient(to right, ${stops.join(", ")})`;
}
