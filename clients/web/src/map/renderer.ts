// The map, drawn by PixiJS on WebGL (#292, decision 7). Imperative on purpose: a frame changes
// thousands of dots and React would re-render nothing useful for it, so React owns the panels and
// this owns the canvas. Everything it decides about geometry lives in pure modules beside it
// (camera, fence, terrain, palette, ../world/frames), which are tested without a GPU.

import { Application, Container, Graphics, Particle, ParticleContainer, Sprite, Texture } from "pixi.js";

import type { BarrierView, FieldView, TerrainView, WorldInfo } from "../api/values";
import { blendInto, died, pair, type Pairing, type Positions } from "../world/frames";
import { blendPeriod } from "../world/pace";
import { type Camera, fit, roomOn, toScreen } from "./camera";
import { type Tints, UNKNOWN } from "./colours";
import { fenceSegments, type Segment } from "./fence";
import { LAYERS, layerPixels } from "./layers";
import { CASING, FENCE } from "./palette";
import { terrainPixels } from "./terrain";

/** Pixels: a dot's fill radius, and the casing ring's width around it. */
/** Screen pixels drawn per CSS pixel. A phone packs two or three, and drawn at one the dots and
 * fences blur; past two the difference is not visible and the canvas costs more to fill. */
const DENSITY = Math.min(2, Math.ceil(window.devicePixelRatio));
const DOT_RADIUS = 2.5;
const CASING_WIDTH = 1;
/** Milliseconds a death stays marked, and half the mark's width in pixels. */
const MARK_MS = 6000;
const MARK_SIZE = 3.5;
/** Marks kept at most: a long catch-up arrives as a few frames with thousands dead between them. */
const MOST_MARKS = 1500;
/** Pixels from a dot within which a click means that animal. */
const PICK_REACH = 12;

/** A grid of one texel per cell, unsmeared, as a sprite in world units. */
function gridSprite(pixels: { rows: number; cols: number; rgba: Uint8ClampedArray }, cellSize: number): Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = pixels.cols;
  canvas.height = pixels.rows;
  const context = canvas.getContext("2d");
  if (context === null) throw new Error("no 2D context to draw the ground with");
  context.putImageData(new ImageData(new Uint8ClampedArray(pixels.rgba), pixels.cols, pixels.rows), 0, 0);
  const texture = Texture.from(canvas);
  texture.source.scaleMode = "nearest";
  const sprite = new Sprite(texture);
  sprite.scale.set(cellSize);
  return sprite;
}

function disc(radius: number): Texture {
  const size = (Math.ceil(radius * 2) + 2) * DENSITY;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d");
  if (context === null) throw new Error("no 2D context to draw a dot texture with");
  context.fillStyle = "#ffffff";
  context.beginPath();
  context.arc(size / 2, size / 2, radius * DENSITY, 0, Math.PI * 2);
  context.fill();
  return Texture.from({ resource: canvas, resolution: DENSITY });
}

export class MapRenderer {
  readonly app: Application;
  private readonly world: WorldInfo;
  private readonly ground = new Container();
  private readonly fences = new Graphics();
  private readonly draft = new Graphics();
  private readonly casing: ParticleContainer;
  private readonly fill: ParticleContainer;
  private readonly casingTexture = disc(DOT_RADIUS + CASING_WIDTH);
  private readonly fillTexture = disc(DOT_RADIUS);
  private segments: Segment[] = [];
  private condemned: readonly Segment[] = [];
  private draftRect: readonly [number, number, number, number] | null = null;
  private pairing: Pairing | null = null;
  /** Blended positions, reused across drawn frames rather than allocated per frame. */
  private x = new Float32Array(0);
  private y = new Float32Array(0);
  private arrived = 0;
  /** Milliseconds between the last two frames: how long a blend from one to the next takes. */
  private period = 1000;
  /** The world's rate, which bounds how long a blend may take (`blendPeriod`). */
  ticksPerSecond = 1;
  camera: Camera;
  /** Whether the camera is still the fitted one, not one the player moved. */
  private fitted = true;
  /** Whether a death is marked where it happened. */
  showDeaths = true;
  private layer: Sprite | null = null;
  private readonly marks = new Graphics();
  private readonly ring = new Graphics();
  /** Deaths by the frame that found them, oldest first, each batch fading together. */
  private deaths: { places: (readonly [number, number])[]; at: number }[] = [];
  private followed: number | null = null;
  private followedAt = -1;

  private constructor(app: Application, world: WorldInfo) {
    this.app = app;
    this.world = world;
    this.camera = fit(world, app.screen, roomOn(app.screen));
    // The ring's colour moves too: a selected species dims everyone else's ring with their fill.
    this.casing = new ParticleContainer({ dynamicProperties: { position: true, color: true } });
    this.fill = new ParticleContainer({ dynamicProperties: { position: true, color: true } });
    app.stage.addChild(this.ground, this.fences, this.casing, this.fill, this.marks, this.ring, this.draft);
    app.ticker.add(() => this.draw());
    // A phone turned on its side, or a resized window, keeps showing the whole world until the
    // player has chosen a view of their own.
    app.renderer.on("resize", () => {
      if (this.fitted) this.fitView();
    });
  }

  static async create(host: HTMLElement, world: WorldInfo): Promise<MapRenderer> {
    const app = new Application();
    await app.init({ resizeTo: host, background: 0x1d1f1c, antialias: true, preference: "webgl", resolution: DENSITY, autoDensity: true });
    host.appendChild(app.canvas);
    return new MapRenderer(app, world);
  }

  destroy(): void {
    this.app.destroy(true, { children: true, texture: true });
  }

  /** The whole world, centred, at the current size. */
  fitView(): void {
    this.setCamera(fit(this.world, this.app.screen, roomOn(this.app.screen)));
    this.fitted = true;
  }

  /** The scale at which the world fits, pixels per world unit: the zoom bounds are read off it. */
  fitScale(): number {
    return fit(this.world, this.app.screen, roomOn(this.app.screen)).scale;
  }

  setCamera(camera: Camera): void {
    this.fitted = false;
    this.camera = camera;
    this.ground.position.set(-camera.left * camera.scale, -camera.top * camera.scale);
    this.ground.scale.set(camera.scale);
    this.drawFences();
    this.drawDraft();
  }

  setTerrain(view: TerrainView): void {
    this.ground.removeChildren();
    this.ground.addChild(gridSprite(terrainPixels(view), this.world.cell_size));
    if (this.fitted) this.fitView();
    else this.setCamera(this.camera);
  }

  /** Tint the ground by one of the world's fields, or show it bare. */
  setLayer(view: FieldView | null): void {
    // Its texture goes with it: a layer is replaced every tick or two, so a kept one is a leak.
    this.layer?.destroy({ texture: true, textureSource: true });
    this.layer = null;
    if (view === null) return;
    const layer = LAYERS[view.layer];
    if (layer === undefined) throw new Error(`no tint for the field ${view.layer}`);
    this.layer = gridSprite(layerPixels(view, layer), this.world.cell_size);
    this.ground.addChild(this.layer);
  }

  /** Hide the animals, to see the ground under a crowd. A hidden animal cannot be clicked. */
  setAnimals(shown: boolean): void {
    this.casing.visible = shown;
    this.fill.visible = shown;
  }

  /** The animal drawn nearest a screen point, by id, or null if none is within `reach` pixels. */
  pick(px: number, py: number, reach = PICK_REACH): number | null {
    if (this.pairing === null || !this.fill.visible) return null;
    const { left, top, scale } = this.camera;
    const { ids } = this.pairing.next;
    let best: number | null = null;
    let nearest = reach;
    for (let i = 0; i < ids.length; i++) {
      const away = Math.hypot(((this.x[i] as number) - left) * scale - px, ((this.y[i] as number) - top) * scale - py);
      if (away < nearest) [best, nearest] = [ids[i] as number, away];
    }
    return best;
  }

  /** Ring one animal wherever it goes, or none. */
  follow(id: number | null): void {
    this.followed = id;
    this.followedAt = this.indexOfFollowed();
  }

  /** Bring the followed animal to the middle of the screen. */
  centre(): void {
    if (this.followedAt < 0) return;
    const { scale } = this.camera;
    this.setCamera({
      scale,
      left: (this.x[this.followedAt] as number) - (this.app.screen.width - roomOn(this.app.screen).right) / 2 / scale,
      // Above the middle, because the Explore panel covers the foot of the map.
      top: (this.y[this.followedAt] as number) - this.app.screen.height / 3 / scale,
    });
  }

  private indexOfFollowed(): number {
    return this.followed === null || this.pairing === null ? -1 : this.pairing.next.ids.indexOf(this.followed);
  }

  setBarriers(view: BarrierView): void {
    this.segments = fenceSegments(view, this.world.cell_size);
    this.drawFences();
  }

  /** The wire a removal would take down, picked out over the rest, or null (#376). */
  setCondemned(view: BarrierView | null): void {
    this.condemned = view === null ? [] : fenceSegments(view, this.world.cell_size);
    this.drawFences();
  }

  /** A new frame to blend toward, with each animal's colours (`dotTints`), or null while they
   * cannot be known. The same tick again only repaints, which is how a new selection is shown. */
  setFrame(frame: Positions, tints: Tints | null, now: number): void {
    const latest = this.pairing?.next ?? null;
    if (latest !== null && frame.tick === latest.tick) {
      if (tints !== null) this.colour(tints);
      return;
    }
    if (latest !== null) {
      this.period = blendPeriod(now - this.arrived, frame.tick - latest.tick, this.ticksPerSecond);
      this.deaths.push({ places: died(latest, frame).slice(0, MOST_MARKS), at: now });
    }
    this.pairing = pair(latest, frame);
    this.followedAt = this.indexOfFollowed();
    this.arrived = now;
    this.resize(frame.ids.length);
    if (this.x.length < frame.ids.length) {
      this.x = new Float32Array(frame.ids.length);
      this.y = new Float32Array(frame.ids.length);
    }
    // A new frame lists different animals in each slot, so last tick's colours would be someone
    // else's: without this tick's colours, every dot goes grey.
    this.colour(tints);
  }

  /** Colours change once a tick, so they are set when a frame arrives, not on every drawn frame. */
  private colour(tints: Tints | null): void {
    const fill = this.fill.particleChildren;
    const ring = this.casing.particleChildren;
    for (let i = 0; i < fill.length; i++) {
      (fill[i] as Particle).tint = tints === null ? UNKNOWN : (tints.fill[i] as number);
      (ring[i] as Particle).tint = tints === null ? CASING : (tints.ring[i] as number);
    }
  }

  /** The fence being dragged, in world units, or null. */
  setDraft(rect: readonly [number, number, number, number] | null): void {
    this.draftRect = rect;
    this.drawDraft();
  }

  private resize(count: number): void {
    for (const [container, texture] of [
      [this.casing, this.casingTexture],
      [this.fill, this.fillTexture],
    ] as const) {
      const particles = container.particleChildren;
      while (particles.length < count) {
        particles.push(new Particle({ texture, anchorX: 0.5, anchorY: 0.5, tint: container === this.casing ? CASING : UNKNOWN }));
      }
      particles.length = count;
      container.update();
    }
  }

  private draw(): void {
    if (this.pairing === null) return;
    const { x, y } = this;
    blendInto(this.pairing, (performance.now() - this.arrived) / this.period, x, y);
    const casing = this.casing.particleChildren;
    const fill = this.fill.particleChildren;
    const { left, top, scale } = this.camera;
    for (let i = 0; i < fill.length; i++) {
      // `toScreen`, inlined: this loop runs for every animal on every drawn frame.
      const px = ((x[i] as number) - left) * scale;
      const py = ((y[i] as number) - top) * scale;
      const ring = casing[i] as Particle;
      const dot = fill[i] as Particle;
      ring.x = dot.x = px;
      ring.y = dot.y = py;
    }
    this.drawMarks();
    this.ring.clear();
    if (this.followedAt >= 0) {
      const [px, py] = toScreen(this.camera, x[this.followedAt] as number, y[this.followedAt] as number);
      this.ring.circle(px, py, 10).stroke({ width: 4, color: 0x1d1f1c }).circle(px, py, 10).stroke({ width: 2, color: CASING });
    }
  }

  /** A cross where each animal died, fading. Light over dark, as every mark on this ground is cased. */
  private drawMarks(): void {
    const now = performance.now();
    this.deaths = this.deaths.filter((batch) => now - batch.at < MARK_MS);
    this.marks.clear();
    if (!this.showDeaths) return;
    for (const { places, at } of this.deaths) {
      if (places.length === 0) continue;
      const alpha = 1 - (now - at) / MARK_MS;
      for (const [width, color] of [
        [4, 0x1d1f1c],
        [2, CASING],
      ] as const) {
        for (const [wx, wy] of places) {
          const [px, py] = toScreen(this.camera, wx, wy);
          this.marks.moveTo(px - MARK_SIZE, py - MARK_SIZE).lineTo(px + MARK_SIZE, py + MARK_SIZE);
          this.marks.moveTo(px + MARK_SIZE, py - MARK_SIZE).lineTo(px - MARK_SIZE, py + MARK_SIZE);
        }
        this.marks.stroke({ width, color, alpha });
      }
    }
  }

  private drawFences(): void {
    this.fences.clear();
    // The condemned wire is cased in white under its own violet, so it reads as the same fence.
    for (const [segments, width, color] of [
      [this.condemned, 9, CASING],
      [this.segments, 3, FENCE],
    ] as const) {
      if (segments.length === 0) continue;
      for (const [x0, y0, x1, y1] of segments) {
        const [a, b] = toScreen(this.camera, x0, y0);
        const [c, d] = toScreen(this.camera, x1, y1);
        this.fences.moveTo(a, b).lineTo(c, d);
      }
      this.fences.stroke({ width, color, cap: "square" });
    }
  }

  private drawDraft(): void {
    this.draft.clear();
    if (this.draftRect === null) return;
    const [x0, y0, x1, y1] = this.draftRect;
    const [a, b] = toScreen(this.camera, Math.min(x0, x1), Math.min(y0, y1));
    const [c, d] = toScreen(this.camera, Math.max(x0, x1), Math.max(y0, y1));
    this.draft.rect(a, b, c - a, d - b).fill({ color: FENCE, alpha: 0.12 }).stroke({ width: 2, color: FENCE });
  }
}
