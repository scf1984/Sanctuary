import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ScenarioReport } from "../api/values";
import { Briefing } from "./Goal";

const scenario: ScenarioReport = {
  $type: "ScenarioReport",
  name: "first-split",
  title: "A species of your own",
  goal_text: "Split a species.",
  briefing: ["One.", "Two."],
  outcome: "open",
  progress: null,
  parent: null,
  daughter: null,
  split_tick: null,
  due_tick: null,
  resolved_tick: null,
  reason: null,
};

describe("Briefing", () => {
  // #347: a native modal dialog is what gives Escape, a focus trap and an inert background. It is
  // rendered closed and opened with showModal(), since the `open` attribute alone is not modal.
  it("is a native dialog, opened by script rather than by attribute", () => {
    const html = renderToStaticMarkup(<Briefing scenario={scenario} first={true} onClose={() => {}} />);
    expect(html).toMatch(/^<dialog[^>]*aria-labelledby="briefing-title"/);
    expect(html).not.toMatch(/^<dialog[^>]*\bopen\b/);
    expect(html).not.toContain('role="dialog"');
  });

  // showModal() records what had focus and returns it on close. An autofocused button takes focus
  // on mount, before showModal() runs, so the dialog would return focus to its own button.
  it("leaves the first focus to the dialog", () => {
    const html = renderToStaticMarkup(<Briefing scenario={scenario} first={false} onClose={() => {}} />);
    expect(html).not.toContain("autofocus");
  });
});
