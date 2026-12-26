// Everything a person reads over the map: where the world stands, what the colours mean, and the
// fence tool's price. It draws what it is handed and computes nothing about the world (§4).

import type { ReactNode } from "react";

import type { FenceRequest, Pace, Progress, Quote, RazeRequest, ScenarioReport, SpeciesReport, Status, WorldInfo } from "../api/values";
import type { Tool } from "../Game";
import type { HintId } from "../world/onboarding";
import { compact } from "./Chart";
import { GoalPanel, Hint, HINT_TEXT } from "./Goal";
import { SPECIES_MODE } from "../map/colours";
import { LAYERS, LAYER_GROUPS, gradient } from "../map/layers";
import { CONDITION_RAMP, FENCE, hex } from "../map/palette";
import { simTime } from "../world/clock";
import { paceLabel } from "../world/pace";

export interface Notice {
  readonly id: number;
  readonly tone: "ok" | "refused" | "info";
  readonly text: string;
}

const CONDITION_HELP: { readonly [mode: string]: string } = {
  hunger: "how short of energy each animal is",
  thirst: "how much water each animal has lost",
  age: "how far through its life each animal is",
};

interface Props {
  world: WorldInfo;
  status: Status | null;
  progress: Progress | null;
  connected: boolean;
  /** The world's rate, or null until it has been read. */
  pace: Pace | null;
  /** The rates offered, in ticks a second (`speeds`). */
  speeds: readonly number[];
  onPace: (ticksPerSecond: number) => void;
  onTogglePause: () => void;
  mode: string;
  onMode: (mode: string) => void;
  tool: Tool;
  onTool: (tool: Tool) => void;
  onFit: () => void;
  exploring: boolean;
  onExplore: () => void;
  /** The field the ground is tinted by, or null for bare terrain. */
  layer: string | null;
  /** The ends of the shown layer's scale, once it has been read. */
  layerScale: { low: number; high: number } | null;
  onLayer: (layer: string | null) => void;
  showAnimals: boolean;
  onShowAnimals: (shown: boolean) => void;
  showDeaths: boolean;
  onShowDeaths: (show: boolean) => void;
  draft: FenceRequest | null;
  pending: FenceRequest | RazeRequest | null;
  quote: Quote | null;
  balance: number | null;
  /** Currency units a tick, at the last metrics sample (#308). */
  incomePerTick: number | null;
  onConfirm: () => void;
  onCancel: () => void;
  notices: readonly Notice[];
  failure: string | null;
  /** The scenario being played, or null for a sandbox (#317). */
  scenario: ScenarioReport | null;
  species: readonly SpeciesReport[];
  onBriefing: () => void;
  /** The onboarding hint to show now, if it is one anchored here. */
  hint: HintId | null;
  onDismissHint: (hint: HintId) => void;
}

/** One tick is one sim-minute (CLAUDE.md §2.1). */
const TICKS_PER_DAY = 24 * 60;

const number = (n: number) => n.toLocaleString("en-US", { maximumFractionDigits: 0 });

export function Hud(props: Props) {
  const { world, status, progress, connected } = props;
  const removing = props.pending?.$type === "RazeRequest";
  const catchingUp = progress !== null && progress.done < progress.owed;
  return (
    <>
      <header className="bar">
        <span className="title wide">{world.name}</span>
        {status !== null && (
          <>
            <span title={`tick ${number(status.tick)}: one tick is one sim-minute`}>{simTime(status.tick)}</span>
            {props.pace !== null && (
              <span className="anchor">
                <PaceControls {...props} pace={props.pace} />
                {props.hint === "pace" && bubble(props, "pace", "below")}
              </span>
            )}
            <span>
              <strong>{number(status.living)}</strong> alive
            </span>
          </>
        )}
        {props.balance !== null && (
          <span title="what you have to spend on interventions">
            <strong>{number(props.balance)}</strong> to spend
            {props.incomePerTick !== null && props.incomePerTick > 0 && (
              <span
                className="income"
                title="income: paid on the fewest animals alive over the last generation, so a boom pays once it has held and a crash cuts it at once"
              >
                {" "}
                +{number(props.incomePerTick * TICKS_PER_DAY)} a day
              </span>
            )}
          </span>
        )}
        {catchingUp && (
          <span className="catching-up">
            catching up: {number(progress.done)} of {number(progress.owed)} ticks
          </span>
        )}
        <span className={`link ${connected ? "on" : "off"}`} title={connected ? "watching: the world shows each tick as it happens" : "reconnecting to the world"}>
          {connected ? "live" : "reconnecting"}
        </span>
      </header>

      {status?.collapsed && <div className="banner">This world has ended: nothing in it is alive, and nothing can be born.</div>}
      {status !== null && status.failure !== null && (
        <div className="banner failure">
          This world stopped at {simTime(status.tick)}: the simulation failed ({status.failure}). Restart the service to go on from
          its last save.
        </div>
      )}
      {props.failure !== null && <div className="banner failure">{props.failure}.</div>}

      <aside className="tools">
        {props.scenario !== null && <GoalPanel scenario={props.scenario} species={props.species} onBriefing={props.onBriefing} />}
        <div className="group">
          <button className={props.tool === "look" ? "active" : ""} onClick={() => props.onTool("look")} title="drag to pan, scroll to zoom, click an animal to follow it">
            Look
          </button>
          <button className={props.tool === "fence" ? "active" : ""} onClick={() => props.onTool("fence")} title="drag a box to fence it in (F)">
            Fence
          </button>
          <button className={props.tool === "remove" ? "active" : ""} onClick={() => props.onTool("remove")} title="click inside a pen to take its fence down">
            Remove
          </button>
          <button onClick={props.onFit} title="show the whole world">
            Fit
          </button>
          <button className={`explore-open ${props.exploring ? "active" : ""}`} onClick={props.onExplore} title="population, traits, species map and one animal">
            Explore
          </button>
        </div>
        {props.hint === "fence" && bubble(props, "fence")}
        {props.tool === "fence" && props.pending === null && (
          <p className="hint">
            Drag a box to fence it in. Whoever is inside stays inside. <span className="by-mouse">Right-drag pans.</span>
            <span className="by-touch">Two fingers pan and zoom.</span>
          </p>
        )}
        {props.tool === "remove" && props.pending === null && (
          <p className="hint">Choose a place inside a pen to take its fence down. Whoever is inside can then walk out. Drag pans.</p>
        )}
        {(props.draft !== null || props.pending !== null) && (
          <Price quote={props.quote} balance={props.balance} after={removing ? "" : " Taking it down later costs again."} />
        )}
        {props.pending !== null && (
          <div className="group confirm">
            <button className="primary" disabled={props.quote === null || props.quote.refusal !== null} onClick={props.onConfirm}>
              {removing ? "Take fence down" : "Build fence"}{props.quote !== null && props.quote.refusal === null ? ` for ${number(props.quote.cost)}` : ""}
            </button>
            <button onClick={props.onCancel}>Cancel</button>
          </div>
        )}
      </aside>

      <footer className="legend">
        <div className="modes">
          {[...world.conditions, SPECIES_MODE].map((mode) => (
            <button key={mode} className={props.mode === mode ? "active" : ""} onClick={() => props.onMode(mode)}>
              {mode}
            </button>
          ))}
        </div>
        {props.mode === SPECIES_MODE ? (
          <p className="help">Colour shows each animal&apos;s species, as in the species list. Pick one there to single it out.</p>
        ) : (
          <>
            <div className="ramp" aria-label={`colour shows ${CONDITION_HELP[props.mode] ?? props.mode}`}>
              {CONDITION_RAMP.map((color) => (
                <span key={color} style={{ background: hex(color) }} />
              ))}
            </div>
            <div className="ramp-labels">
              <span>wanting nothing</span>
              <span>at the edge</span>
            </div>
            <p className="help">Colour shows {CONDITION_HELP[props.mode] ?? props.mode}.</p>
          </>
        )}
        <label className="ground">
          Show
          <select value={props.layer ?? ""} onChange={(event) => props.onLayer(event.target.value === "" ? null : event.target.value)}>
            <option value="">Terrain</option>
            {LAYER_GROUPS.map((group) => (
              <optgroup key={group} label={group}>
                {world.field_layers
                  .filter((layer) => LAYERS[layer]?.group === group)
                  .map((layer) => (
                    <option key={layer} value={layer}>
                      {LAYERS[layer]!.label}
                    </option>
                  ))}
              </optgroup>
            ))}
          </select>
        </label>
        {props.layer !== null && LAYERS[props.layer] !== undefined && (
          <>
            <div className="layer-scale" style={{ backgroundImage: gradient(LAYERS[props.layer]!) }} />
            <div className="ramp-labels">
              <span>{props.layerScale === null ? "" : compact(props.layerScale.low)}</span>
              <span>{props.layerScale === null ? "" : compact(props.layerScale.high)}</span>
            </div>
            <p className="help">{LAYERS[props.layer]!.help}</p>
          </>
        )}
        <label className="ground">
          <input type="checkbox" checked={props.showAnimals} onChange={(event) => props.onShowAnimals(event.target.checked)} />
          <span>animals</span>
        </label>
        <label className="ground">
          <input type="checkbox" checked={props.showDeaths} onChange={(event) => props.onShowDeaths(event.target.checked)} />
          <span>
            <span className="cross-mark">✕</span> an animal just died here
          </span>
        </label>
        <p className="help">
          <span className="swatch" style={{ background: hex(FENCE) }} /> fence
        </p>
      </footer>

      <ul className="notices">
        {props.notices.map((notice) => (
          <li key={notice.id} className={notice.tone}>
            {notice.text}
          </li>
        ))}
      </ul>
    </>
  );
}

function bubble(props: Props, hint: HintId, className?: string): ReactNode {
  return <Hint text={HINT_TEXT[hint]} onDismiss={() => props.onDismissHint(hint)} className={className} />;
}

function PaceControls({ pace, speeds, connected, onPace, onTogglePause }: Props & { pace: Pace }) {
  const paused = pace.ticks_per_second === 0;
  // Only a watching page may change the pace (§2.4), and while the stream is down this one is not.
  const why = connected ? undefined : "reconnecting: the pace can be changed only while watching";
  return (
    <span className={`pace ${paused ? "paused" : ""}`}>
      <button
        className="pause"
        disabled={!connected}
        onClick={onTogglePause}
        title={why ?? (paused ? "resume (space)" : "pause (space). Leaving the page resumes the world: it keeps running while you are away")}
        aria-label={paused ? "resume" : "pause"}
      >
        {paused ? "▶" : "❚❚"}
      </button>
      {speeds.map((rate) => (
        <button
          key={rate}
          disabled={!connected}
          className={pace.ticks_per_second === rate ? "active" : ""}
          onClick={() => onPace(rate)}
          title={why ?? `${rate} ${rate === 1 ? "tick" : "ticks"} a second`}
        >
          {paceLabel({ ...pace, ticks_per_second: rate })}
        </button>
      ))}
      {paused && <span className="paused-label">paused</span>}
    </span>
  );
}

function Price({ quote, balance, after }: { quote: Quote | null; balance: number | null; after: string }) {
  if (quote === null) return <p className="price">Pricing…</p>;
  if (quote.refusal !== null) return <p className="price refused">Not possible: {quote.refusal}</p>;
  return (
    <p className="price">
      Costs <strong>{number(quote.cost)}</strong>
      {balance !== null && <> of {number(balance)}</>}.{after}
    </p>
  );
}
