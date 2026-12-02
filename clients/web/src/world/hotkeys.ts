// What a key press asks of the game. Kept apart from Game.tsx so the rule can be tested without a
// DOM, and so a dialog's silencing of the game is one condition rather than a check per key.

export type Hotkey = "cancel" | "fence" | "pause";

/** What has focus, as far as a hotkey cares: typing is never a command, and a focused button
 * presses itself on space. */
export type KeyTarget = "input" | "button" | "other";

/** The command a key stands for, or null. While a dialog is open nothing answers (#347): the dialog
 * is modal, and Escape is the dialog's own, which closes it. */
export function hotkeyFor(key: string, target: KeyTarget, dialogOpen: boolean): Hotkey | null {
  if (dialogOpen || target === "input") return null;
  if (key === "Escape") return "cancel";
  if (key === "f") return "fence";
  if (key === " " && target !== "button") return "pause";
  return null;
}
