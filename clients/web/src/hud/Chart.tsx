// A line chart over the recorded history (#369): one axis from zero, so a population halving looks
// like halving, and a crosshair that reads every series at the hovered moment.

import { useState } from "react";

import { simTime } from "../world/clock";

const WIDTH = 300;
const HEIGHT = 92;

export interface Series {
  readonly label: string;
  readonly color: string;
  readonly values: readonly number[];
}

export const compact = (n: number) =>
  n.toLocaleString("en-US", { notation: n >= 10_000 ? "compact" : "standard", maximumFractionDigits: n >= 100 ? 0 : 1 });

export function Chart({ title, ticks, series }: { title: string; ticks: readonly number[]; series: readonly Series[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const peak = Math.max(1e-9, ...series.flatMap((s) => s.values));
  const step = ticks.length > 1 ? WIDTH / (ticks.length - 1) : 0;
  const at = hover === null ? ticks.length - 1 : Math.min(hover, ticks.length - 1);
  const y = (value: number) => HEIGHT - (value / peak) * (HEIGHT - 6);
  return (
    <figure className="chart">
      <figcaption>
        <span>{title}</span>
        <span className="when">{hover === null ? "now" : simTime(ticks[at] as number)}</span>
      </figcaption>
      <p className="readout">
        {series.map((s) => (
          <span key={s.label}>
            {series.length > 1 && <i style={{ background: s.color }} />}
            <strong>{compact(s.values[at] ?? 0)}</strong> {s.label}
          </span>
        ))}
      </p>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        preserveAspectRatio="none"
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          setHover(Math.max(0, Math.min(ticks.length - 1, Math.round(((event.clientX - box.left) / box.width) * (ticks.length - 1)))));
        }}
        onPointerLeave={() => setHover(null)}
        role="img"
        aria-label={`${title} over the recorded history, up to ${compact(peak)}`}
      >
        <line className="base" x1={0} x2={WIDTH} y1={HEIGHT - 0.5} y2={HEIGHT - 0.5} />
        {series.map((s) => (
          <polyline key={s.label} stroke={s.color} points={s.values.map((v, i) => `${(i * step).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} />
        ))}
        {hover !== null && <line className="cross" x1={at * step} x2={at * step} y1={0} y2={HEIGHT} />}
      </svg>
      <div className="ends">
        <span>{simTime(ticks[0] as number)}</span>
        <span>highest {compact(peak)}</span>
      </div>
    </figure>
  );
}
