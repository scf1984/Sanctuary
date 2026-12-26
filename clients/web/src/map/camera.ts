// World units to screen pixels and back. The world is top-down with y growing downward, as the
// viewer draws it (clients/viewer/render.py), so row r is drawn above row r + 1.

export interface Camera {
  /** The world point at the screen's top-left corner, world units. */
  readonly left: number;
  readonly top: number;
  /** Pixels per world unit. */
  readonly scale: number;
}

export interface Extent {
  readonly width: number;
  readonly height: number;
}

/** The part of the screen a fitted world may use: pixels the panels keep on each side. */
export interface Room {
  readonly top: number;
  readonly right: number;
  readonly bottom: number;
  /** Where spare height goes: around the world, or all of it below, where a phone's panel opens. */
  readonly align: "middle" | "top";
}

const WHOLE: Room = { top: 0, right: 0, bottom: 0, align: "middle" };

/** Whether the panels take turns behind a tab bar instead of standing around the map (#378). The
 * stylesheet asks the same question in the same numbers, so the two must change together. */
export function isCompact(screen: Extent): boolean {
  return screen.width <= 900 || screen.height <= 480;
}

/** What the panels leave of a screen. Upright, a phone's panel opens over the foot of the map; on
 * its side there is no height to spare, so the tab bar and the panel stand at the right. */
export function roomOn(screen: Extent): Room {
  if (!isCompact(screen)) return { ...WHOLE, top: 56 };
  if (screen.width > screen.height) return { top: 46, right: 356, bottom: 0, align: "middle" };
  return { top: 84, right: 0, bottom: 60, align: "top" };
}

/** The whole world, as large as fits in `room`. */
export function fit(world: Extent, screen: Extent, room: Room = WHOLE): Camera {
  const width = Math.max(1, screen.width - room.right);
  const height = Math.max(1, screen.height - room.top - room.bottom);
  const scale = Math.min(width / world.width, height / world.height);
  const spare = room.align === "top" ? 0 : (height / scale - world.height) / 2;
  return { scale, left: (world.width - width / scale) / 2, top: -spare - room.top / scale };
}

export function toScreen(camera: Camera, x: number, y: number): [number, number] {
  return [(x - camera.left) * camera.scale, (y - camera.top) * camera.scale];
}

export function toWorld(camera: Camera, px: number, py: number): [number, number] {
  return [camera.left + px / camera.scale, camera.top + py / camera.scale];
}

/** Moved by a drag of (dx, dy) pixels: the ground follows the pointer. */
export function pan(camera: Camera, dx: number, dy: number): Camera {
  return { ...camera, left: camera.left - dx / camera.scale, top: camera.top - dy / camera.scale };
}

/** Zoomed by `factor` about a screen point, which stays over the same world point, with the scale
 * held inside `bounds` (pixels per world unit) so the map can neither vanish nor become one cell. */
export function zoomAt(
  camera: Camera,
  factor: number,
  px: number,
  py: number,
  bounds: { readonly min: number; readonly max: number },
): Camera {
  const scale = Math.min(bounds.max, Math.max(bounds.min, camera.scale * factor));
  const [wx, wy] = toWorld(camera, px, py);
  return { scale, left: wx - px / scale, top: wy - py / scale };
}

type Point = readonly [number, number];

/** Moved and zoomed by two fingers going from `before` to `after`: the ground stays under both. */
export function pinch(
  camera: Camera,
  before: readonly [Point, Point],
  after: readonly [Point, Point],
  bounds: { readonly min: number; readonly max: number },
): Camera {
  const middle = ([a, b]: readonly [Point, Point]): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  // Two fingers on one spot are no distance apart, and a ratio against nothing would leap.
  const apart = ([a, b]: readonly [Point, Point]) => Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]));
  const [from, to] = [middle(before), middle(after)];
  return zoomAt(pan(camera, to[0] - from[0], to[1] - from[1]), apart(after) / apart(before), to[0], to[1], bounds);
}
