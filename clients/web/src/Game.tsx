// One world on screen: the map, the clock, the fence tool and the species list. State that changes
// every tick (the animals) goes straight to the renderer; what a person reads (status, price,
// outcomes, species) is React's.

import { useCallback, useEffect, useRef, useState } from "react";

import * as client from "./api/client";
import type { ClusterView, FenceRequest, Ledger, Pace, Progress, Quote, RazeRequest, Sample, ScenarioReport, SpeciesReport, Status, TraitsReport, WorldInfo } from "./api/values";
import { decodeColumn } from "./api/wire";
import { Explore, type Followed, type Tab } from "./hud/Explore";
import { Briefing, Hint, HINT_TEXT } from "./hud/Goal";
import { Hud, type Notice } from "./hud/Hud";
import { SpeciesPanel } from "./hud/Species";
import { pan, pinch, toWorld, zoomAt } from "./map/camera";
import { dotTints, SPECIES_MODE } from "./map/colours";
import { builtFences, fenceEdits, fenceRequest } from "./map/fence";
import { MapRenderer } from "./map/renderer";
import { describeFailures, failed, NO_FAILURES, recovered, type Failures } from "./world/failures";
import { takingRequest, type Taking } from "./world/cull";
import { positions, type Positions } from "./world/frames";
import { hotkeyFor } from "./world/hotkeys";
import { newSplits, speciesLabel, speciesSeries } from "./world/lineage";
import { currentHint, markDone, readSeen, writeSeen, type HintId, type Seen } from "./world/onboarding";
import { speeds } from "./world/pace";

export type Tool = "look" | "fence" | "remove";

/** How far the map may zoom in, pixels per world unit. Out, it stops at a quarter of the fit. */
const MAX_SCALE = 64;
/** A press that moves less than this many pixels is a click, not a drag. */
const DRAG_THRESHOLD = 4;
/** The same for a finger, which rolls as it taps, and how near a dot a tap has to land. */
const TOUCH_THRESHOLD = 10;
const TOUCH_REACH = 26;
/** Milliseconds a drag must rest before it is priced, so a quote is not asked for every pixel. */
const QUOTE_DELAY = 120;
/** Milliseconds between re-reading the history for the species sparklines. A sample lands every
 * twenty ticks in the demo world, and the history is the largest read there is. */
const HISTORY_INTERVAL = 5000;
/** Milliseconds between re-reading what changes over generations or by the cell: histograms, the
 * species map and the ground's tint. Once a tick would only cost the world time. */
const EXPLORE_INTERVAL = 2000;

type Gesture =
  | { kind: "pan"; from: [number, number]; x: number; y: number; moved: boolean }
  | { kind: "fence"; from: [number, number]; x: number; y: number; moved: boolean };

type Panel = "tools" | "species" | "legend";

export function Game({ world }: { world: WorldInfo }) {
  const host = useRef<HTMLDivElement>(null);
  const renderer = useRef<MapRenderer | null>(null);
  const gesture = useRef<Gesture | null>(null);
  /** Every pointer down on the map, by id: two of them are a pinch, whatever the tool (#378). */
  const touches = useRef(new Map<number, readonly [number, number]>());
  /** The panel a phone shows, where they take turns. A wide window shows them all. */
  const [panel, setPanel] = useState<Panel | null>("tools");
  const [status, setStatus] = useState<Status | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [connected, setConnected] = useState(false);
  const [mode, setMode] = useState<string>(world.conditions[0] ?? "hunger");
  const [tool, setTool] = useState<Tool>("look");
  const [draft, setDraft] = useState<FenceRequest | null>(null);
  const [pending, setPending] = useState<FenceRequest | RazeRequest | null>(null);
  const [quote, setQuote] = useState<Quote | null>(null);
  const [ledger, setLedger] = useState<Ledger | null>(null);
  const [notices, setNotices] = useState<Notice[]>([]);
  const [failures, setFailures] = useState<Failures>(NO_FAILURES);
  const [pace, setPace] = useState<Pace | null>(null);
  /** The rate a resume returns to: the last one chosen, so pausing a fast-forward and resuming
   * keeps the fast-forward. */
  const resumeAt = useRef<number | null>(null);
  const [species, setSpecies] = useState<readonly SpeciesReport[]>([]);
  const [series, setSeries] = useState<ReadonlyMap<number, readonly number[]>>(new Map());
  const [selected, setSelected] = useState<number | null>(null);
  const [samples, setSamples] = useState<readonly Sample[]>([]);
  /** The Explore panel's open tab, or null while it is closed (#369). */
  const [tab, setTab] = useState<Tab | null>(null);
  const [traits, setTraits] = useState<TraitsReport | null>(null);
  const [clusters, setClusters] = useState<ClusterView | null>(null);
  const [followed, setFollowed] = useState<Followed | null>(null);
  const [layer, setLayer] = useState<string | null>(null);
  const [layerScale, setLayerScale] = useState<{ layer: string; low: number; high: number } | null>(null);
  const [showDeaths, setShowDeaths] = useState(true);
  const [showAnimals, setShowAnimals] = useState(true);
  /** Species ids this page has already shown, so a split is announced once. Null until the first
   * read, which announces nothing: those splits happened before the player arrived, and the list
   * shows them, each unnamed daughter marked to be named. */
  const knownSpecies = useRef<Set<number> | null>(null);
  const historyRead = useRef(0);
  const [scenario, setScenario] = useState<ScenarioReport | null>(null);
  /** What this browser has seen of the scenario's onboarding (#317), once the scenario is known. */
  const [seen, setSeen] = useState<Seen | null>(null);
  const [briefing, setBriefing] = useState(false);

  /** How many ledger records the player has been shown. */
  const known = useRef<number | null>(null);
  /** How many fence edits the barriers on the map include, or null before they are first read. */
  const drawnFences = useRef<number | null>(null);
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  /** The frame on screen and its deficits, kept so a new selection or mode repaints at once. */
  const shown = useRef<{ frame: Positions; deficits: Float32Array | null } | null>(null);

  const paint = useCallback(() => {
    const current = shown.current;
    if (current === null) return;
    const { frame, deficits } = current;
    const bySpecies = modeRef.current === SPECIES_MODE;
    const tints = dotTints(frame.ids.length, bySpecies, deficits, frame.species, selectedRef.current);
    renderer.current?.setFrame(frame, tints, performance.now());
  }, []);

  const notify = useCallback((notice: Omit<Notice, "id">) => {
    const id = Date.now() + Math.random();
    setNotices((all) => [...all.slice(-3), { ...notice, id }]);
    setTimeout(() => setNotices((all) => all.filter((n) => n.id !== id)), 8000);
  }, []);

  /** Run one refresh, reporting its failure until the same refresh next succeeds (#346). It never
   * rejects, so a caller may leave it unawaited. */
  const attempt = useCallback(async (what: string, read: () => Promise<void>) => {
    try {
      await read();
      setFailures((current) => recovered(current, what));
    } catch (error) {
      setFailures((current) => failed(current, what, error));
    }
  }, []);

  // -- frames ------------------------------------------------------------------------------------

  const fetching = useRef(false);
  const again = useRef(false);
  const refreshFrame = useCallback(async () => {
    if (fetching.current) {
      again.current = true;
      return;
    }
    fetching.current = true;
    await attempt("the animals", async () => {
      do {
        again.current = false;
        if (modeRef.current === SPECIES_MODE) {
          // Species ride the frame itself, so there is no second call to keep in step.
          shown.current = { frame: positions(await client.frame()), deficits: null };
        } else {
          // Frame and condition are two calls, so a tick can land between them. A condition is only
          // drawn against the frame of its own tick (api.values.ConditionView); otherwise ask again.
          let [frame, condition] = await Promise.all([client.frame(), client.condition(modeRef.current)]);
          if (condition.tick !== frame.tick) {
            [frame, condition] = await Promise.all([client.frame(), client.condition(modeRef.current)]);
          }
          const deficits = condition.tick === frame.tick ? decodeColumn(condition.values).values : null;
          shown.current = { frame: positions(frame), deficits: deficits instanceof Float32Array ? deficits : null };
        }
        paint();
      } while (again.current);
    });
    fetching.current = false;
  }, [paint, attempt]);

  // -- species -----------------------------------------------------------------------------------

  const refreshSpecies = useCallback(
    () =>
      attempt("the species", async () => {
        const next = await client.species();
        const known = knownSpecies.current;
        if (known === null) {
          // A world that has already split opens on species: that is what there is to see.
          if (next.length > 1) setMode(SPECIES_MODE);
        } else {
          const byId = new Map(next.map((report) => [report.id, report]));
          for (const split of newSplits(next, known)) {
            const parent = split.parent === null ? undefined : byId.get(split.parent);
            const from = parent === undefined ? "its parent" : speciesLabel(parent);
            notify({
              tone: "ok",
              text: split.introduced
                ? `${split.founders ?? 0} hunters bred from ${from} are loose in the world. Name them in the species list.`
                : `A new species has split off from ${from}, with ${split.founders ?? 0} founders. Name it in the species list.`,
            });
            setMode(SPECIES_MODE);
          }
        }
        knownSpecies.current = new Set(next.map((report) => report.id));
        setSpecies(next);
      }),
    [notify, attempt],
  );

  // -- the scenario (#317) ------------------------------------------------------------------------

  /** The outcome this page last showed, so the moment a goal is met or lost is announced once. Null
   * until the first read, which announces nothing: an outcome reached while the player was away is
   * on the goal panel when they arrive. */
  const shownOutcome = useRef<string | null>(null);
  const refreshScenario = useCallback(
    () =>
      attempt("the goal", async () => {
        const next = await client.scenario();
        if (next !== null && shownOutcome.current === "open" && next.outcome !== "open") {
          notify(
            next.outcome === "met"
              ? { tone: "ok", text: `Goal done: ${next.title}. The world keeps running as a sandbox.` }
              : { tone: "refused", text: `Goal lost: ${next.reason ?? "a species died out"}.` },
          );
        }
        shownOutcome.current = next?.outcome ?? null;
        setScenario(next);
      }),
    [notify, attempt],
  );

  const remember = useCallback(
    (change: (current: Seen) => Seen) => {
      setSeen((current) => {
        if (current === null || scenario === null) return current;
        const next = change(current);
        writeSeen(storage(), scenario.name, next);
        return next;
      });
    },
    [scenario],
  );

  const closeBriefing = useCallback(() => {
    setBriefing(false);
    remember((current) => ({ ...current, briefing: true }));
  }, [remember]);

  const dismissHint = useCallback((hint: HintId) => remember((current) => markDone(current, hint)), [remember]);

  const refreshHistory = useCallback(
    () =>
      attempt("the history", async () => {
        historyRead.current = performance.now();
        const samples = await client.history();
        setSamples(samples);
        const count = samples.reduce((widest, sample) => Math.max(widest, sample.species_living.length), 0);
        setSeries(new Map(Array.from({ length: count }, (_, id) => [id, speciesSeries(samples, id)])));
      }),
    [attempt],
  );

  const rename = useCallback(
    async (id: number, name: string) => {
      try {
        const named = await client.name(id, name);
        setSpecies((all) => all.map((report) => (report.id === named.id ? named : report)));
      } catch (error) {
        notify({ tone: "refused", text: `Could not rename: ${String(error)}` });
      }
    },
    [notify],
  );

  const refreshLedger = useCallback(
    () =>
      attempt("the ledger", async () => {
        const next = await client.ledger();
        if (known.current !== null) {
          for (const record of next.records.slice(known.current)) {
            notify(
              record.refusal === null
                ? { tone: "ok", text: `${label(record.name)} ${DONE[record.name] ?? "done"} for ${record.cost.toFixed(0)}.` }
                : { tone: "refused", text: `${label(record.name)} refused: ${record.refusal}` },
            );
          }
        }
        known.current = next.records.length;
        setLedger(next);
        // Read off the ledger rather than after this page's own requests, so a fence built from
        // another tab or the viewer is drawn too. The count moves only once the barriers are on the
        // map, so a failed read is tried again at the next refresh.
        const map = renderer.current;
        const edits = fenceEdits(next.records);
        if (map !== null && edits !== drawnFences.current) {
          const view = await client.barriers();
          if (renderer.current === map) {
            map.setBarriers(view);
            drawnFences.current = edits;
          }
        }
      }),
    [notify, attempt],
  );

  // -- pace --------------------------------------------------------------------------------------

  const showPace = useCallback((next: Pace) => {
    setPace(next);
    if (renderer.current !== null) renderer.current.ticksPerSecond = next.ticks_per_second;
  }, []);

  const refreshPace = useCallback(async () => {
    try {
      showPace(await client.pace());
    } catch (error) {
      notify({ tone: "refused", text: `Could not read the pace: ${String(error)}` });
    }
  }, [showPace, notify]);

  const choosePace = useCallback(
    async (ticksPerSecond: number) => {
      try {
        const next = await client.setPace(ticksPerSecond);
        showPace(next);
        if (ticksPerSecond > 0) resumeAt.current = ticksPerSecond;
        if (ticksPerSecond > next.own_ticks_per_second) dismissHint("pace");
      } catch (error) {
        notify({ tone: "refused", text: error instanceof client.Refused ? error.message : String(error) });
      }
    },
    [showPace, notify, dismissHint],
  );

  const togglePause = useCallback(() => {
    if (pace === null) return;
    if (pace.ticks_per_second > 0) void choosePace(0);
    else void choosePace(resumeAt.current ?? pace.own_ticks_per_second);
  }, [pace, choosePace]);

  // -- the world ---------------------------------------------------------------------------------

  useEffect(() => {
    let live = true;
    let stop = () => {};
    (async () => {
      const element = host.current;
      if (element === null) return;
      const map = await MapRenderer.create(element, world);
      if (!live) {
        map.destroy();
        return;
      }
      renderer.current = map;
      drawnFences.current = null;
      const [terrain, first] = await Promise.all([client.terrain(), client.status()]);
      map.setTerrain(terrain);
      setStatus(first);
      await Promise.all([refreshFrame(), refreshLedger(), refreshSpecies(), refreshHistory(), refreshScenario()]);
      const refresh = () => {
        void refreshFrame();
        // Every tick, not only after a request: income lands at each metrics sample (#308), so
        // the balance moves on its own, and other clients spend it.
        void refreshLedger();
        // Every tick too: the counts move, and a split rides `status.splits` (#314).
        void refreshSpecies();
        void refreshScenario();
        if (performance.now() - historyRead.current > HISTORY_INTERVAL) void refreshHistory();
      };
      stop = client.follow((event) => {
        setProgress(event);
        setStatus(event.status);
        refresh();
      }, (open) => {
        setConnected(open);
        if (!open) return;
        // The service returns the world to its own rate when the last stream closes (§2.4), so a
        // dropped and reopened stream may find a different pace than the one this page chose.
        void refreshPace();
        // The stream says nothing until the next tick, and a collapsed world has none, so what
        // failed while the service was away is read again here.
        refresh();
      });
    })().catch((error: unknown) => setFailures((current) => failed(current, "the world", error)));
    return () => {
      live = false;
      stop();
      renderer.current?.destroy();
      renderer.current = null;
    };
  }, [world, refreshFrame, refreshLedger, refreshPace, refreshSpecies, refreshHistory, refreshScenario]);

  // The briefing opens by itself once, the first time this browser meets the scenario.
  const scenarioName = scenario?.name ?? null;
  useEffect(() => {
    if (scenarioName === null) return;
    const read = readSeen(storage(), scenarioName);
    setSeen(read);
    if (!read.briefing) setBriefing(true);
  }, [scenarioName]);

  const fenced = ledger !== null && builtFences(ledger.records) > 0;
  const hint =
    scenario === null || seen === null || briefing
      ? null
      : currentHint(seen, {
          fenced,
          split: species.length > 1,
          named: species.some((report) => report.name !== null),
        });

  useEffect(() => {
    void refreshFrame();
  }, [mode, refreshFrame]);

  useEffect(() => {
    paint();
  }, [selected, paint]);

  // -- exploring (#369) ----------------------------------------------------------------------------

  const tick = status?.tick ?? null;
  /** When each paced read last ran, by what it read, so a new tab or layer is read at once. */
  const readAt = useRef<Record<string, number>>({});
  const paced = useCallback((what: string) => {
    const now = performance.now();
    if (now - (readAt.current[what] ?? -Infinity) < EXPLORE_INTERVAL) return false;
    readAt.current[what] = now;
    return true;
  }, []);

  useEffect(() => {
    if (tab === "traits" && paced("traits")) void attempt("the traits", async () => setTraits(await client.traits()));
    if (tab === "clusters" && paced("clusters")) void attempt("the species map", async () => setClusters(await client.clusters()));
  }, [tab, tick, paced, attempt]);

  const layerRef = useRef(layer);
  layerRef.current = layer;
  useEffect(() => {
    if (layer === null) {
      renderer.current?.setLayer(null);
      return;
    }
    if (!paced(`layer ${layer}`)) return;
    void attempt("the ground", async () => {
      const view = await client.field(layer);
      // The player may have chosen another layer while this one was on its way.
      if (layerRef.current !== layer) return;
      renderer.current?.setLayer(view);
      // Fixed for the session, so a repeat read keeps the same object and re-renders nothing.
      setLayerScale((was) => (was?.layer === layer ? was : { layer, low: view.low, high: view.reference }));
    });
  }, [layer, tick, paced, attempt]);

  useEffect(() => {
    if (renderer.current !== null) renderer.current.showDeaths = showDeaths;
  }, [showDeaths]);

  useEffect(() => renderer.current?.setAnimals(showAnimals), [showAnimals]);

  const follow = useCallback((id: number) => {
    setFollowed({ id, report: null });
    setTab("animal");
  }, []);

  const followedId = followed?.id ?? null;
  const following = followed !== null && followed.report !== "dead";
  useEffect(() => {
    renderer.current?.follow(following && tab !== null ? followedId : null);
  }, [followedId, following, tab]);

  useEffect(() => {
    if (tab !== "animal" || followedId === null || !following) return;
    void attempt("the animal", async () => {
      const report = await client.inspect(followedId);
      setFollowed((current) => (current?.id === followedId ? { id: followedId, report: report ?? "dead" } : current));
    });
  }, [tab, followedId, following, tick, attempt]);

  // -- pricing -----------------------------------------------------------------------------------

  const priced = pending ?? draft;
  useEffect(() => {
    setQuote(null);
    if (priced === null) return;
    let current = true;
    const timer = setTimeout(() => {
      client.quote(priced).then(
        (answer) => current && setQuote(answer),
        (error: unknown) => current && setQuote({ $type: "Quote", cost: 0, refusal: String(error), wire: null }),
      );
    }, QUOTE_DELAY);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [priced]);

  useEffect(() => {
    const map = renderer.current;
    map?.setDraft(priced?.$type === "FenceRequest" ? [priced.first_x, priced.first_y, priced.second_x, priced.second_y] : null);
  }, [priced]);

  useEffect(() => renderer.current?.setCondemned(quote?.wire ?? null), [quote]);

  const cancel = useCallback(() => {
    gesture.current = null;
    setDraft(null);
    setPending(null);
  }, []);

  /** Take up a tool, dropping whatever the last one had left unconfirmed. */
  const chooseTool = useCallback(
    (next: Tool) => {
      cancel();
      setTool(next);
    },
    [cancel],
  );

  const confirm = useCallback(async () => {
    if (pending === null) return;
    try {
      await client.request(pending);
      const removal = pending.$type === "RazeRequest";
      notify({ tone: "info", text: removal ? "Removal queued: the fence comes down at the next tick." : "Fence queued: it goes up at the next tick." });
    } catch (error) {
      notify({ tone: "refused", text: error instanceof client.Refused ? error.message : String(error) });
    }
    setPending(null);
    setDraft(null);
  }, [pending, notify]);

  // -- culling (#28) and breeding hunters (#164) ---------------------------------------------------

  const quoteTaking = useCallback(
    (taking: Taking, species: number, count: number) => client.quote(takingRequest(taking, species, count)),
    [],
  );

  const take = useCallback(
    async (taking: Taking, species: number, count: number) => {
      try {
        await client.request(takingRequest(taking, species, count));
        const what = taking === "cull" ? `Cull of ${count}` : `Breeding ${count} hunters`;
        notify({ tone: "info", text: `${what} queued: it happens at the next tick.` });
      } catch (error) {
        notify({ tone: "refused", text: error instanceof client.Refused ? error.message : String(error) });
      }
    },
    [notify],
  );

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target =
        event.target instanceof HTMLInputElement ? "input" : event.target instanceof HTMLButtonElement ? "button" : "other";
      const hotkey = hotkeyFor(event.key, target, briefing);
      if (hotkey === "cancel") cancel();
      if (hotkey === "fence") chooseTool(tool === "fence" ? "look" : "fence");
      if (hotkey === "pause") {
        event.preventDefault();
        togglePause();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cancel, chooseTool, tool, togglePause, briefing]);

  const showPanel = (next: Panel | null) => {
    setTab(null);
    setPanel(next);
  };

  // -- pointer -----------------------------------------------------------------------------------

  const local = (event: React.PointerEvent | React.WheelEvent): [number, number] => {
    const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    const map = renderer.current;
    if (map === null) return;
    const [x, y] = local(event);
    event.currentTarget.setPointerCapture(event.pointerId);
    touches.current.set(event.pointerId, [x, y]);
    if (touches.current.size > 1) {
      // The first finger's drag was the start of the pinch, never a fence.
      gesture.current = null;
      setDraft(null);
      return;
    }
    // A drawn fence waits where it is for its answer; choosing another pen to open does not.
    if (pending?.$type === "FenceRequest") return;
    gesture.current =
      tool === "fence" && event.button === 0
        ? { kind: "fence", from: toWorld(map.camera, x, y), x, y, moved: false }
        : { kind: "pan", from: [x, y], x, y, moved: false };
  };

  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const map = renderer.current;
    const current = gesture.current;
    if (map === null) return;
    const [x, y] = local(event);
    const was = touches.current.get(event.pointerId);
    if (was !== undefined && touches.current.size === 2) {
      const other = [...touches.current].find(([id]) => id !== event.pointerId)![1];
      map.setCamera(pinch(map.camera, [was, other], [[x, y], other], { min: map.fitScale() / 4, max: MAX_SCALE }));
    }
    if (was !== undefined) touches.current.set(event.pointerId, [x, y]);
    if (current === null) return;
    const threshold = event.pointerType === "touch" ? TOUCH_THRESHOLD : DRAG_THRESHOLD;
    if (current.kind === "pan") {
      if (!current.moved && Math.hypot(x - current.from[0], y - current.from[1]) < threshold) return;
      map.setCamera(pan(map.camera, x - current.x, y - current.y));
      gesture.current = { ...current, x, y, moved: true };
      return;
    }
    if (!current.moved && Math.hypot(x - current.x, y - current.y) < threshold) return;
    current.moved = true;
    setDraft(fenceRequest(current.from, toWorld(map.camera, x, y), world.width, world.height));
  };

  /** The browser took the pointer away: whatever it was drawing is off, and nothing else is. */
  const onPointerCancel = (event: React.PointerEvent<HTMLDivElement>) => {
    touches.current.delete(event.pointerId);
    gesture.current = null;
    setDraft(null);
  };

  const onPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    touches.current.delete(event.pointerId);
    const current = gesture.current;
    gesture.current = null;
    if (current?.kind === "pan" && !current.moved && event.button === 0) {
      const map = renderer.current;
      if (tool === "remove" && map !== null) {
        const [x, y] = toWorld(map.camera, ...current.from);
        setPending({ $type: "RazeRequest", x, y });
        return;
      }
      const id = map?.pick(...current.from, event.pointerType === "touch" ? TOUCH_REACH : undefined) ?? null;
      if (id !== null) follow(id);
    }
    if (current?.kind === "fence" && current.moved && draft !== null) {
      // A fence costs to build and again to take down (#376), so a release asks rather than builds.
      setPending(draft);
    } else if (current?.kind === "fence") {
      setDraft(null);
    }
  };

  const onWheel = (event: React.WheelEvent<HTMLDivElement>) => {
    const map = renderer.current;
    if (map === null) return;
    const [x, y] = local(event);
    map.setCamera(zoomAt(map.camera, Math.exp(-event.deltaY * 0.0015), x, y, { min: map.fitScale() / 4, max: MAX_SCALE }));
  };

  return (
    <div className={`game ${tab === null ? "" : "exploring"} showing-${tab === null ? (panel ?? "map") : "explore"}`}>
      <div
        ref={host}
        className={`map tool-${tool}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerCancel}
        onWheel={onWheel}
        onContextMenu={(event) => event.preventDefault()}
      />
      <Hud
        world={world}
        status={status}
        progress={progress}
        connected={connected}
        pace={pace}
        speeds={pace === null ? [] : speeds(pace)}
        onPace={(rate) => void choosePace(rate)}
        onTogglePause={togglePause}
        mode={mode}
        onMode={setMode}
        tool={tool}
        onTool={chooseTool}
        onFit={() => renderer.current?.fitView()}
        exploring={tab !== null}
        onExplore={() => setTab((open) => (open === null ? "population" : null))}
        layer={layer}
        layerScale={layerScale?.layer === layer ? layerScale : null}
        onLayer={setLayer}
        showAnimals={showAnimals}
        onShowAnimals={setShowAnimals}
        showDeaths={showDeaths}
        onShowDeaths={setShowDeaths}
        draft={draft}
        pending={pending}
        quote={quote}
        balance={ledger?.balance ?? null}
        incomePerTick={ledger?.income_per_tick ?? null}
        onConfirm={confirm}
        onCancel={cancel}
        notices={notices}
        failure={describeFailures(failures)}
        scenario={scenario}
        species={species}
        onBriefing={() => setBriefing(true)}
        hint={hint}
        onDismissHint={dismissHint}
      />
      {species.length > 0 && (
        <SpeciesPanel
          species={species}
          series={series}
          selected={selected}
          onSelect={setSelected}
          onRename={(id, name) => void rename(id, name)}
          guard={world.cull_survivors}
          fewestHunters={world.species_minimum}
          balance={ledger?.balance ?? null}
          onQuote={quoteTaking}
          onTake={take}
          hint={hint === "species" ? <Hint text={HINT_TEXT.species} onDismiss={() => dismissHint("species")} /> : undefined}
        />
      )}
      {tab !== null && (
        <Explore
          tab={tab}
          onTab={setTab}
          onClose={() => setTab(null)}
          samples={samples}
          traits={traits}
          clusters={clusters}
          followed={followed}
          onFollow={follow}
          onCentre={() => renderer.current?.centre()}
          species={species}
          selected={selected}
        />
      )}
      <nav className="tabs" aria-label="panels">
        {PANELS.map(([name, text]) => {
          const open = tab === null && panel === name;
          return (
            <button key={name} className={open ? "active" : ""} aria-pressed={open} onClick={() => showPanel(open ? null : name)}>
              {text}
              {name === "species" && hint === "species" && !open && <span className="unseen" aria-label="something new" />}
            </button>
          );
        })}
        <button className={tab === null ? "" : "active"} aria-pressed={tab !== null} onClick={() => setTab(tab === null ? "population" : null)}>
          Explore
        </button>
      </nav>
      {briefing && scenario !== null && <Briefing scenario={scenario} first={seen?.briefing === false} onClose={closeBriefing} />}
    </div>
  );
}

/** The panels a phone's tab bar switches between, beside Explore. */
const PANELS: readonly (readonly [Panel, string])[] = [
  ["tools", "Act"],
  ["species", "Species"],
  ["legend", "View"],
];

/** What a landed intervention did, by its recorded name: "Fence built", "Cull done". */
const DONE: Readonly<Record<string, string>> = { fence: "built", cull: "done", hunters: "released" };

/** This browser's storage, or nothing where reading it throws (a sandboxed frame). */
function storage(): Storage | undefined {
  try {
    return window.localStorage;
  } catch {
    return undefined;
  }
}

/** An intervention's recorded name for a person: "fence" reads as "Fence". */
function label(name: string): string {
  return name.charAt(0).toUpperCase() + name.slice(1);
}
