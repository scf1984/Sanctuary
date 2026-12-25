// The lineage list (#314, decision 5): every species the world has held, each under the one it split
// from, with its colour, its name, how many are alive and how that has gone. It draws what it is
// handed (§4): the counts come from the service, the tree and the scaling from pure modules.
//
// It is also where a cull is asked for (#28): a cull thins one species, chosen at random, so the
// species' own row is the control. Like a fence, it shows its price before it commits. Hunters are bred
// from a species the same way (#164): some of its animals are taken, and hunters stand in their places.

import { useEffect, useState, type ReactNode } from "react";

import type { Quote, SpeciesReport } from "../api/values";
import { hex, speciesColor } from "../map/palette";
import { simTime } from "../world/clock";
import { clampCount, cullable, suggestedCount, type Taking } from "../world/cull";
import { lineageRows, sparkline, speciesLabel } from "../world/lineage";

/** The longest name the service accepts (api.session.NAME_LIMIT). */
const NAME_LIMIT = 40;
const SPARK_WIDTH = 64;
const SPARK_HEIGHT = 16;
/** Milliseconds a typed count must rest before it is priced, as a fence drag must (Game.tsx). */
const QUOTE_DELAY = 150;

interface Props {
  species: readonly SpeciesReport[];
  /** Each species' living count at every recorded sample, by species id. */
  series: ReadonlyMap<number, readonly number[]>;
  selected: number | null;
  onSelect: (species: number | null) => void;
  onRename: (species: number, name: string) => void;
  /** The fewest born animals a cull may leave of a species: the world's guard (#28). */
  guard: number;
  /** The fewest animals that can found a species, so the fewest hunters to breed (#164). */
  fewestHunters: number;
  balance: number | null;
  onQuote: (taking: Taking, species: number, count: number) => Promise<Quote>;
  onTake: (taking: Taking, species: number, count: number) => Promise<void>;
  /** An onboarding hint anchored to this list (#317), or nothing. */
  hint?: ReactNode;
}

const number = (n: number) => n.toLocaleString("en-US", { maximumFractionDigits: 0 });

export function SpeciesPanel({ species, series, selected, onSelect, onRename, guard, fewestHunters, balance, onQuote, onTake, hint }: Props) {
  const rows = lineageRows(species);
  const byId = new Map(species.map((report) => [report.id, report]));
  return (
    <aside className="species">
      <h2>Species</h2>
      {hint}
      {species.length === 1 && (
        <p className="help">
          One species so far. Fence a group off and wait: isolated long enough, it drifts apart and splits into a new one.
        </p>
      )}
      <ul>
        {rows.map(({ species: report, depth }) => (
          <SpeciesRow
            key={report.id}
            report={report}
            depth={depth}
            parent={report.parent === null ? null : (byId.get(report.parent) ?? null)}
            series={series.get(report.id) ?? []}
            selected={selected === report.id}
            onSelect={() => onSelect(selected === report.id ? null : report.id)}
            onRename={(name) => onRename(report.id, name)}
            guard={guard}
            fewestHunters={fewestHunters}
            balance={balance}
            onQuote={(taking, count) => onQuote(taking, report.id, count)}
            onTake={(taking, count) => onTake(taking, report.id, count)}
          />
        ))}
      </ul>
      {selected !== null && (
        <button className="clear" onClick={() => onSelect(null)}>
          Show every species
        </button>
      )}
    </aside>
  );
}

function SpeciesRow(props: {
  report: SpeciesReport;
  depth: number;
  parent: SpeciesReport | null;
  series: readonly number[];
  selected: boolean;
  onSelect: () => void;
  onRename: (name: string) => void;
  guard: number;
  fewestHunters: number;
  balance: number | null;
  onQuote: (taking: Taking, count: number) => Promise<Quote>;
  onTake: (taking: Taking, count: number) => Promise<void>;
}) {
  const { report, parent } = props;
  const [editing, setEditing] = useState<string | null>(null);
  const [taking, setTaking] = useState<Taking | null>(null);
  const most = cullable(report.living, props.guard);
  const extinct = report.living === 0;
  const fewest = { cull: 1, hunters: props.fewestHunters };
  const unnamed = report.name === null && parent !== null;

  const commit = () => {
    if (editing !== null && editing.trim() !== "" && editing.trim() !== report.name) props.onRename(editing);
    setEditing(null);
  };

  return (
    <li
      className={`${props.selected ? "selected" : ""} ${extinct ? "extinct" : ""}`}
      style={{ paddingLeft: `${8 + props.depth * 14}px` }}
    >
      <div className="line">
        <button
          className="pick"
          onClick={props.onSelect}
          title={props.selected ? "show every species" : "pick out this species on the map"}
          aria-pressed={props.selected}
        >
          <span className="dot" style={{ background: hex(speciesColor(report.id)) }} />
        </button>
        {editing === null ? (
          // The name is the tooltip because a deep row leaves it a few dozen pixels, and the ellipsis
          // would otherwise hide it everywhere but the rename field (#325).
          <button
            className="name"
            onClick={() => setEditing(report.name ?? "")}
            title={`${speciesLabel(report)}, click to rename`}
          >
            {speciesLabel(report)}
          </button>
        ) : (
          <input
            autoFocus
            maxLength={NAME_LIMIT}
            value={editing}
            placeholder={speciesLabel(report)}
            onChange={(event) => setEditing(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === "Enter") commit();
              if (event.key === "Escape") setEditing(null);
            }}
            aria-label={`name for ${speciesLabel(report)}`}
          />
        )}
        <span className="count" title={extinct ? "extinct: none alive, and none can be born" : "alive now"}>
          {extinct ? "extinct" : number(report.living)}
        </span>
        {props.series.length > 1 && (
          <svg className="spark" width={SPARK_WIDTH} height={SPARK_HEIGHT} aria-label="living over the recorded history">
            <polyline points={sparkline(props.series, SPARK_WIDTH, SPARK_HEIGHT)} stroke={hex(speciesColor(report.id))} />
          </svg>
        )}
      </div>
      {!extinct && (
        // A line of their own: beside the name they would leave it no room at all in a deep row.
        <div className="takings">
          {(["cull", "hunters"] as const).map((kind) => (
            <button
              key={kind}
              className={`cull-open ${taking === kind ? "active" : ""}`}
              disabled={most < fewest[kind] && taking !== kind}
              onClick={() => setTaking((open) => (open === kind ? null : kind))}
              title={
                most < fewest[kind]
                  ? `Too few: at least ${props.guard} must be left, so the species can regrow`
                  : TAKINGS[kind].tooltip
              }
            >
              {TAKINGS[kind].open}
            </button>
          ))}
        </div>
      )}
      {parent !== null && report.split_tick !== null && (
        <p className="origin">
          {report.introduced ? "Hunters bred from" : "Split from"} {speciesLabel(parent)} on {simTime(report.split_tick)}, {number(report.founders ?? 0)} founders
          {/* Here rather than in the name button, which clips whatever does not fit beside the
              count and the cull, and narrows with every level of the tree (#322). */}
          {unnamed && editing === null && (
            <button className="new" onClick={() => setEditing("")}>
              name it
            </button>
          )}
        </p>
      )}
      {taking !== null && !extinct && (
        <TakeForm
          // A form per action, so switching never carries one action's price over to the other.
          key={taking}
          taking={taking}
          report={report}
          guard={props.guard}
          fewest={fewest[taking]}
          balance={props.balance}
          onQuote={(count) => props.onQuote(taking, count)}
          onTake={async (count) => {
            await props.onTake(taking, count);
            setTaking(null);
          }}
          onClose={() => setTaking(null)}
        />
      )}
    </li>
  );
}

/** What each action that takes from a species calls itself. */
const TAKINGS: Readonly<Record<Taking, { open: string; tooltip: string; verb: string; help: string; warning: string; confirm: string }>> = {
  cull: {
    open: "cull",
    tooltip: "remove some of this species",
    verb: "Remove",
    help: "The bodies are left where they fall, for scavengers, and rot back into the soil.",
    warning: "The dead do not come back.",
    confirm: "Cull",
  },
  hunters: {
    open: "breed hunters",
    tooltip: "breed some of this species into a new species that hunts",
    verb: "Breed hunters from",
    help:
      "They are bred over many generations to eat meat and to smell unlike the herd, then stand where the animals you gave up stood. They live by hunting. In a thin world they soon starve; in a crowded one a small group is enough, and the herd shrinks.",
    warning: "They cannot be called back.",
    confirm: "Breed",
  },
};

/** How many to take, what it costs, and a confirm. Nothing is asked of the world until the confirm,
 * and the outcome is announced when it lands at the next tick, as a fence's is. */
function TakeForm(props: {
  taking: Taking;
  report: SpeciesReport;
  guard: number;
  fewest: number;
  balance: number | null;
  onQuote: (count: number) => Promise<Quote>;
  onTake: (count: number) => Promise<void>;
  onClose: () => void;
}) {
  const { report, guard, fewest, onQuote } = props;
  const words = TAKINGS[props.taking];
  const [count, setCount] = useState(() => suggestedCount(report.living, guard, fewest));
  const [quote, setQuote] = useState<Quote | null>(null);
  const [sending, setSending] = useState(false);
  const most = cullable(report.living, guard);
  // The species may shrink while the form is open; the count follows it down.
  const asked = clampCount(count, report.living, guard, fewest);

  useEffect(() => {
    setQuote(null);
    if (asked === 0) return;
    let current = true;
    const timer = setTimeout(() => {
      onQuote(asked).then(
        (answer) => current && setQuote(answer),
        (error: unknown) => current && setQuote({ $type: "Quote", cost: 0, refusal: String(error), wire: null }),
      );
    }, QUOTE_DELAY);
    return () => {
      current = false;
      clearTimeout(timer);
    };
    // Keyed on the count alone: `onQuote` is a fresh closure on every render of the panel, and
    // re-pricing on each would ask the service again every tick for the same answer.
  }, [asked]);

  if (asked === 0) {
    return (
      <div className="cull">
        <p className="help">
          Only {number(report.living)} left. At least {number(guard)} must stay, so the species can always regrow.
        </p>
        <button onClick={props.onClose}>Close</button>
      </div>
    );
  }

  const ready = quote !== null && quote.refusal === null && !sending;
  return (
    <form
      className="cull"
      onSubmit={(event) => {
        event.preventDefault();
        if (!ready) return;
        setSending(true);
        void props.onTake(asked).finally(() => setSending(false));
      }}
    >
      <label>
        {words.verb}
        <input
          type="number"
          min={fewest}
          max={most}
          step={1}
          value={count}
          onChange={(event) => setCount(event.target.valueAsNumber)}
          onBlur={() => setCount(asked)}
          aria-label={`how many of ${speciesLabel(report)} to take`}
        />
        of {number(report.living)}, chosen at random
      </label>
      <p className="help">
        {fewest > 1 && <>At least {number(fewest)}, to make a species. </>}
        At most {number(most)}: at least {number(guard)} are always left, so the species can regrow. {words.help}
      </p>
      {quote === null ? (
        <p className="price">Pricing…</p>
      ) : quote.refusal !== null ? (
        <p className="price refused">Not possible: {quote.refusal}</p>
      ) : (
        <p className="price">
          Costs <strong>{number(quote.cost)}</strong>
          {props.balance !== null && <> of {number(props.balance)}</>}. {words.warning}
        </p>
      )}
      <div className="actions">
        <button type="submit" className="primary" disabled={!ready}>
          {words.confirm} {number(asked)}
          {quote !== null && quote.refusal === null ? ` for ${number(quote.cost)}` : ""}
        </button>
        <button type="button" onClick={props.onClose}>
          Cancel
        </button>
      </div>
    </form>
  );
}
