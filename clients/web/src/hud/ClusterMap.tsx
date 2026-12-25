// The living in scent space, the space species split in (#369). Two directions of eight, so it is a
// shadow of the real spread: groups apart here are apart, and groups that overlap here may not be.
// Drawn on a canvas because it holds every animal.

import { useEffect, useMemo, useRef } from "react";

import type { ClusterView, SpeciesReport } from "../api/values";
import { decodeColumn } from "../api/wire";
import { DIMMED_FILL, hex, speciesColor } from "../map/palette";
import { speciesLabel } from "../world/lineage";

const WIDTH = 520;
const HEIGHT = 250;
const PAD = 14;
/** Pixels from a dot within which a click means that animal. */
const REACH = 12;

interface Props {
  view: ClusterView;
  species: readonly SpeciesReport[];
  selected: number | null;
  /** The last split check's reading per species, from the newest sample: 1 is a split. */
  divergence: readonly number[];
  onPick: (id: number) => void;
}

export function ClusterMap({ view, species, selected, divergence, onPick }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const placed = useMemo(() => place(view), [view]);

  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext("2d");
    if (element === null || !context) return;
    const ratio = window.devicePixelRatio || 1;
    element.width = WIDTH * ratio;
    element.height = HEIGHT * ratio;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, WIDTH, HEIGHT);
    const dot = (i: number, color: string) => {
      context.beginPath();
      context.arc(placed.x[i] as number, placed.y[i] as number, 2.5, 0, Math.PI * 2);
      if (placed.group[i]) {
        context.strokeStyle = color;
        context.stroke();
      } else {
        context.fillStyle = color;
        context.fill();
      }
    };
    // The dimmed first, so the selected species is never under them.
    context.globalAlpha = 0.75;
    for (let i = 0; i < placed.x.length; i++) if (selected !== null && placed.species[i] !== selected) dot(i, hex(DIMMED_FILL));
    for (let i = 0; i < placed.x.length; i++) {
      if (selected === null || placed.species[i] === selected) dot(i, hex(speciesColor(placed.species[i] as number)));
    }
    context.globalAlpha = 1;
    const ruler = view.split_gap * placed.scale;
    context.strokeStyle = "#ecebe6";
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(PAD, HEIGHT - PAD);
    context.lineTo(PAD + ruler, HEIGHT - PAD);
    context.stroke();
    context.lineWidth = 1;
  }, [placed, selected, view.split_gap]);

  const pick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * WIDTH;
    const py = ((event.clientY - box.top) / box.height) * HEIGHT;
    let best = -1;
    let nearest = REACH;
    for (let i = 0; i < placed.x.length; i++) {
      const away = Math.hypot((placed.x[i] as number) - px, (placed.y[i] as number) - py);
      if (away < nearest) [best, nearest] = [i, away];
    }
    if (best >= 0) onPick(placed.ids[best] as number);
  };

  const measured = species.filter((report) => report.living > 0 && (divergence[report.id] ?? 0) > 0);
  return (
    <div className="clusters">
      <canvas ref={canvas} style={{ aspectRatio: `${WIDTH} / ${HEIGHT}` }} onClick={pick} title="click a dot to follow that animal" />
      <div className="notes">
        <p>
          Every animal, placed by its inherited scent. Close together means closely related. This is what decides who can breed, and
          when a species splits.
        </p>
        <p>
          The white bar is how far apart the middles of two groups must be to split. Filled and hollow dots are the two groups the
          world compares: it always picks two, even when a species is one blob.
        </p>
        <ul>
          {measured.map((report) => (
            <li key={report.id}>
              <span className="dot" style={{ background: hex(speciesColor(report.id)) }} /> {speciesLabel(report)}:{" "}
              <strong>{Math.round((divergence[report.id] as number) * 100)}%</strong> of the way to a split at the last check
            </li>
          ))}
        </ul>
        <p className="help">
          This flat view keeps {Math.round(view.shown * 100)}% of the variety, so groups can look closer together than they are.
        </p>
      </div>
    </div>
  );
}

/** Every dot's place on the canvas, with one scale on both axes so a distance means the same in
 * every direction. The scale fits the split bar too, or the bar would run off a young world. */
function place(view: ClusterView) {
  const x = decodeColumn(view.x).values;
  const y = decodeColumn(view.y).values;
  let [left, right, top, bottom] = [Infinity, -Infinity, Infinity, -Infinity];
  for (let i = 0; i < x.length; i++) {
    left = Math.min(left, x[i] as number);
    right = Math.max(right, x[i] as number);
    top = Math.min(top, y[i] as number);
    bottom = Math.max(bottom, y[i] as number);
  }
  const [w, h] = [WIDTH - 2 * PAD, HEIGHT - 3 * PAD];
  const scale = Math.min(w / Math.max(right - left, view.split_gap), h / Math.max(bottom - top, 1e-6));
  return {
    scale,
    ids: decodeColumn(view.ids).values,
    species: decodeColumn(view.species).values,
    group: decodeColumn(view.group).values,
    x: Float32Array.from(x, (v) => WIDTH / 2 + (v - (left + right) / 2) * scale),
    y: Float32Array.from(y, (v) => PAD + h / 2 + (v - (top + bottom) / 2) * scale),
  };
}
