// The ground tinted by one of the world's fields (#369): grass, meat, soil. The scale is the
// world's own (`FieldView.reference`), never the field's current maximum, so a world being grazed
// bare darkens instead of rescaling to look lush. Colours are the diagnostic viewer's.

import type { FieldView } from "../api/values";
import { decodeColumn } from "../api/wire";

export interface Layer {
  readonly label: string;
  readonly help: string;
  readonly color: number;
}

export const LAYERS: Readonly<Record<string, Layer>> = {
  biomass: { label: "Grass", help: "standing food for grazers", color: 0x78e128 },
  carrion: { label: "Meat", help: "bodies left by attacks and culls, until eaten or rotted", color: 0xe34948 },
  soil_nutrients: { label: "Soil", help: "nutrients in the ground, waiting to grow back", color: 0xbe46c8 },
  moisture: { label: "Moisture", help: "how wet the ground is", color: 0x28d2d2 },
  potential_growth: { label: "Growth potential", help: "how fast grass could grow here now", color: 0xf5b428 },
};

/** Strongest tint: short of opaque, so the relief stays readable underneath. */
const MAX_ALPHA = 0.85;

/** RGBA, row-major, one pixel per cell, transparent where the field is empty. */
export function layerPixels(view: FieldView, color: number): { rows: number; cols: number; rgba: Uint8ClampedArray } {
  const { shape, values } = decodeColumn(view.values);
  const [rows, cols] = shape as [number, number];
  const rgba = new Uint8ClampedArray(rows * cols * 4);
  for (let i = 0; i < rows * cols; i++) {
    rgba[i * 4] = (color >> 16) & 255;
    rgba[i * 4 + 1] = (color >> 8) & 255;
    rgba[i * 4 + 2] = color & 255;
    rgba[i * 4 + 3] = Math.min(1, Math.max(0, (values[i] as number) / view.reference)) * MAX_ALPHA * 255;
  }
  return { rows, cols, rgba };
}
