import { describe, expect, it } from "vitest";

import { hotkeyFor } from "./hotkeys";

describe("hotkeyFor", () => {
  it("maps the game's three keys while nothing is open", () => {
    expect(hotkeyFor("Escape", "other", false)).toBe("cancel");
    expect(hotkeyFor("f", "other", false)).toBe("fence");
    expect(hotkeyFor(" ", "other", false)).toBe("pause");
    expect(hotkeyFor("g", "other", false)).toBeNull();
  });

  it("leaves typing alone, and lets a focused button take its own space", () => {
    expect(hotkeyFor("f", "input", false)).toBeNull();
    expect(hotkeyFor(" ", "input", false)).toBeNull();
    expect(hotkeyFor(" ", "button", false)).toBeNull();
    expect(hotkeyFor("f", "button", false)).toBe("fence");
  });

  // #347: the briefing is modal, so nothing behind it may answer a key. Escape belongs to the
  // dialog, which closes on it by itself.
  it("answers nothing while a dialog is open", () => {
    for (const key of ["Escape", "f", " "]) {
      for (const target of ["input", "button", "other"] as const) {
        expect(hotkeyFor(key, target, true)).toBeNull();
      }
    }
  });
});
