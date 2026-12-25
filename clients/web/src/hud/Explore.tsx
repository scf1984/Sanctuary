// The Explore panel (#369): what the world knows about itself, drawn. Looking is free (#151). It
// draws what it is handed and computes nothing about the world (§4).

import type { ClusterView, EntityReport, Sample, SpeciesReport, TraitDistribution, TraitsReport } from "../api/values";
import { hex, SPECIES_PALETTE, speciesColor } from "../map/palette";
import { speciesLabel } from "../world/lineage";
import { isScentGene, meaning, traitNumber } from "../world/traits";
import { recent, trend } from "../world/trends";
import { Chart } from "./Chart";
import { ClusterMap } from "./ClusterMap";

export type Tab = "population" | "traits" | "clusters" | "animal";
export const TABS: readonly (readonly [Tab, string])[] = [
  ["population", "Population"],
  ["traits", "Traits"],
  ["clusters", "Species map"],
  ["animal", "Animal"],
];

/** The animal being followed: null until its first report, "dead" once it has died. */
export type Followed = { readonly id: number; readonly report: EntityReport | null | "dead" };

interface Props {
  tab: Tab;
  onTab: (tab: Tab) => void;
  onClose: () => void;
  samples: readonly Sample[];
  traits: TraitsReport | null;
  clusters: ClusterView | null;
  followed: Followed | null;
  onFollow: (id: number) => void;
  onCentre: () => void;
  species: readonly SpeciesReport[];
  selected: number | null;
}

const TICKS_PER_DAY = 24 * 60;
const CHART_POINTS = 120;
const [BLUE, ORANGE, GREEN] = SPECIES_PALETTE.map(hex) as [string, string, string];
const MUTED = "#5b5e55";
const number = (n: number) => n.toLocaleString("en-US", { maximumFractionDigits: 0 });

export function Explore(props: Props) {
  return (
    <section className="explore" aria-label="Explore the world">
      <nav>
        {TABS.map(([tab, label]) => (
          <button key={tab} className={props.tab === tab ? "active" : ""} aria-pressed={props.tab === tab} onClick={() => props.onTab(tab)}>
            {label}
          </button>
        ))}
        <button className="close" onClick={props.onClose} aria-label="close the Explore panel">
          ✕
        </button>
      </nav>
      <div className="body">
        {props.tab === "population" && <Population samples={props.samples} />}
        {props.tab === "traits" && <Traits {...props} />}
        {props.tab === "clusters" &&
          (props.clusters === null ? (
            <p className="help">Reading the animals…</p>
          ) : (
            <ClusterMap
              view={props.clusters}
              species={props.species}
              selected={props.selected}
              divergence={props.samples[props.samples.length - 1]?.species_divergence ?? []}
              onPick={props.onFollow}
            />
          ))}
        {props.tab === "animal" && <Animal {...props} />}
      </div>
    </section>
  );
}

function Population({ samples }: { samples: readonly Sample[] }) {
  const points = trend(samples, CHART_POINTS);
  const past = recent(samples, TICKS_PER_DAY);
  if (points.length < 2 || past === null) return <p className="help">Nothing recorded yet. The first readings land within a minute.</p>;
  const ticks = points.map((p) => p.tick);
  const change = past.conceived - past.died;
  return (
    <>
      <p className="summary">
        Over the last {past.ticks >= TICKS_PER_DAY ? "day" : `${(past.ticks / 60).toFixed(0)} hours`}:{" "}
        <strong>{number(past.conceived)}</strong> conceived, <strong>{number(past.died)}</strong> died, so{" "}
        {change === 0 ? "no change" : `${number(Math.abs(change))} ${change > 0 ? "more" : "fewer"} animals`}, counting the unborn.
      </p>
      <div className="charts">
        <Chart title="Animals" ticks={ticks} series={[{ label: "alive", color: BLUE, values: points.map((p) => p.living) }]} />
        <Chart
          title="Births against deaths"
          ticks={ticks}
          series={[
            { label: "conceived an hour", color: BLUE, values: points.map((p) => p.conceived) },
            { label: "died an hour", color: ORANGE, values: points.map((p) => p.died) },
          ]}
        />
        <Chart title="Grass standing" ticks={ticks} series={[{ label: "food for grazers", color: GREEN, values: points.map((p) => p.grass) }]} />
        <Chart title="Typical energy" ticks={ticks} series={[{ label: "in the middle animal's reserve", color: BLUE, values: points.map((p) => p.energy) }]} />
      </div>
      <p className="help">
        Nothing caps the numbers but the world itself. A boom eats the grass down, animals run out of energy, and deaths catch up with
        births. An animal that starves leaves no body. One that is attacked leaves meat: choose Meat under Show to see it.
      </p>
    </>
  );
}

function Traits({ traits, samples, species, selected }: Props) {
  if (traits === null) return <p className="help">Reading the animals…</p>;
  const first = samples[0];
  const card = (trait: TraitDistribution) => {
    const column = first?.gene_names.indexOf(trait.name) ?? -1;
    return (
      <Histogram key={trait.name} trait={trait} ids={traits.species} selected={selected} before={column < 0 ? null : (first?.expressed_mean[column] ?? null)} />
    );
  };
  return (
    <>
      <p className="summary">
        How many animals carry each value{selected === null ? "" : ", with your selected species picked out"}. The solid line is the average now
        and the dashed line the average at the start of the record. When they part, the population is evolving.
        {traits.species.length > 1 && (
          <span className="keys">
            {traits.species.map((id) => {
              const report = species.find((s) => s.id === id);
              return (
                <span key={id}>
                  <i style={{ background: hex(speciesColor(id)) }} /> {report === undefined ? `Species ${id + 1}` : speciesLabel(report)}
                </span>
              );
            })}
          </span>
        )}
      </p>
      <div className="traits">{traits.traits.filter((t) => !isScentGene(t.name)).map(card)}</div>
      <details>
        <summary>Scent genes ({traits.traits.filter((t) => isScentGene(t.name)).length})</summary>
        <p className="help">What each animal smells like, and which smells frighten it. The Species map shows the smells together.</p>
        <div className="traits">{traits.traits.filter((t) => isScentGene(t.name)).map(card)}</div>
      </details>
    </>
  );
}

const HIST_W = 160;
const HIST_H = 46;

function Histogram(props: { trait: TraitDistribution; ids: readonly number[]; selected: number | null; before: number | null }) {
  const { trait, ids, selected, before } = props;
  const { label, help } = meaning(trait.name);
  const bins = trait.counts[0]?.length ?? 0;
  const totals = Array.from({ length: bins }, (_, b) => trait.counts.reduce((sum, row) => sum + (row[b] as number), 0));
  const peak = Math.max(1, ...totals);
  const width = HIST_W / bins;
  const span = trait.high - trait.low;
  const x = (value: number) => (span > 0 ? ((value - trait.low) / span) * HIST_W : HIST_W / 2);
  // The selected species at the foot of each bar, where its shape can be read off the baseline.
  const order = ids.map((_, i) => i).sort((a, b) => Number(ids[b] === selected) - Number(ids[a] === selected));
  return (
    <figure className="trait" title={help}>
      <figcaption>
        <span>{label}</span>
        <strong>{traitNumber(trait.mean)}</strong>
      </figcaption>
      <svg viewBox={`0 0 ${HIST_W} ${HIST_H}`} preserveAspectRatio="none" role="img" aria-label={`${label}: average ${traitNumber(trait.mean)}`}>
        {totals.map((total, b) => {
          let foot = HIST_H;
          const from = trait.low + (span * b) / bins;
          return (
            <g key={b}>
              {order.map((i) => {
                const height = (((trait.counts[i] as readonly number[])[b] as number) / peak) * (HIST_H - 4);
                foot -= height;
                const id = ids[i] as number;
                return (
                  <rect key={id} x={b * width + 0.5} width={width - 1} y={foot} height={height} fill={selected !== null && id !== selected ? MUTED : hex(speciesColor(id))} />
                );
              })}
              <rect className="hit" x={b * width} width={width} y={0} height={HIST_H}>
                <title>{`${number(total)} animals from ${traitNumber(from)} to ${traitNumber(from + span / bins)}. ${help}`}</title>
              </rect>
            </g>
          );
        })}
        {before !== null && before >= trait.low && before <= trait.high && <line className="before" x1={x(before)} x2={x(before)} y1={0} y2={HIST_H} />}
        <line className="mean" x1={x(trait.mean)} x2={x(trait.mean)} y1={0} y2={HIST_H} />
      </svg>
      <div className="ends">
        <span>{traitNumber(trait.low)}</span>
        {before !== null && <span>was {traitNumber(before)}</span>}
        <span>{traitNumber(trait.high)}</span>
      </div>
    </figure>
  );
}

function Animal({ followed, onCentre, species, samples }: Props) {
  if (followed === null) return <p className="help">Click any animal on the map to follow it.</p>;
  const { id, report } = followed;
  if (report === null) return <p className="help">Reading animal {id}…</p>;
  if (report === "dead") return <p className="help">Animal {id} has died. Click another to follow it.</p>;
  const kind = species.find((s) => s.id === report.species);
  const last = samples[samples.length - 1];
  const strongest = Math.max(1e-9, ...report.drives.map((d) => Math.abs(d.contribution)));
  return (
    <div className="animal">
      <div>
        <h3>
          <span className="dot" style={{ background: hex(speciesColor(report.species)) }} /> {kind === undefined ? "" : speciesLabel(kind)} #{id}
          <button onClick={onCentre}>Show on map</button>
        </h3>
        <dl>
          <dt>Age</dt>
          <dd>{(report.age / 60).toFixed(1)} hours</dd>
          <dt>Energy</dt>
          <dd>
            {report.energy.toFixed(0)}, burning {(report.upkeep * 60).toFixed(0)} an hour at rest
          </dd>
          <dt>Speed</dt>
          <dd>
            {report.speed.toFixed(2)} of {report.top_speed.toFixed(2)}
          </dd>
          <dt>Tiredness</dt>
          <dd>{report.exertion.toFixed(2)}</dd>
        </dl>
        <h4>What drove its last move</h4>
        <ul className="drives">
          {report.drives.map((drive) => (
            <li key={drive.name}>
              <span>{drive.name}</span>
              <span className="track">
                <i style={{ width: `${(Math.abs(drive.contribution) / strongest) * 100}%` }} />
              </span>
              <span>{drive.contribution.toFixed(2)}</span>
            </li>
          ))}
        </ul>
      </div>
      <div>
        <h4>Its traits, against everyone alive</h4>
        <ul className="genes">
          {report.genes
            .filter((gene) => !isScentGene(gene.name))
            .map((gene) => {
              const column = last?.gene_names.indexOf(gene.name) ?? -1;
              const mean = last?.expressed_mean[column];
              const spread = last?.expressed_spread[column];
              // How many spreads from the average, held to the strip's ends at three.
              const off = mean === undefined || spread === undefined || spread <= 0 ? null : (gene.expressed - mean) / spread;
              const { label, help } = meaning(gene.name);
              return (
                <li key={gene.name} title={help}>
                  <span>{label}</span>
                  <span className="strip">{off !== null && <i style={{ left: `${50 + (Math.max(-3, Math.min(3, off)) / 3) * 50}%` }} />}</span>
                  <span>{traitNumber(gene.expressed)}</span>
                </li>
              );
            })}
        </ul>
        <p className="help">The middle of each strip is the average animal. Speed and senses fade with age.</p>
      </div>
    </div>
  );
}
