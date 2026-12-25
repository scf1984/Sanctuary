import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { EntityReport, TraitsReport } from "../api/values";
import { Explore, type Followed, type Tab } from "./Explore";

const traits: TraitsReport = {
  $type: "TraitsReport",
  tick: 40,
  species: [0, 3],
  traits: [
    { $type: "TraitDistribution", name: "speed", low: 1, high: 3, mean: 2, counts: [[4, 0], [1, 5]] },
    { $type: "TraitDistribution", name: "signature_0", low: 0, high: 1, mean: 0.5, counts: [[4, 0], [1, 5]] },
  ],
};

const report: EntityReport = {
  $type: "EntityReport", id: 7, species: 0, age: 90, energy: 50, upkeep: 0.5, exertion: 0, x: 0, y: 0, z: 0, speed: 1,
  top_speed: 2, urge: 0, pace: 0.5,
  drives: [{ $type: "DriveShare", name: "hunger", contribution: 0 }],
  genes: [{ $type: "GeneReading", name: "speed", expressed: 2, stored: 2 }],
};

function html(tab: Tab, more: { traits?: TraitsReport; followed?: Followed; selected?: number } = {}): string {
  return renderToStaticMarkup(
    <Explore
      tab={tab} onTab={() => {}} onClose={() => {}} samples={[]} traits={more.traits ?? null} clusters={null}
      followed={more.followed ?? null} onFollow={() => {}} onCentre={() => {}} species={[]} selected={more.selected ?? null}
    />,
  );
}

describe("Explore", () => {
  it("says there is nothing yet, on every tab, before anything is read", () => {
    expect(html("population")).toContain("Nothing recorded yet");
    expect(html("traits")).toContain("Reading the animals");
    expect(html("clusters")).toContain("Reading the animals");
    expect(html("animal")).toContain("Click any animal");
  });

  it("counts every species in a bin, in each one's own colour", () => {
    const page = html("traits", { traits });
    expect(page).toContain("5 animals from 1.00 to 2.00");
    expect(page).toContain("#3987e5");
    expect(page).toContain("#c98500");
    expect(page).toContain("Scent genes (1)");
  });

  it("greys out the species a selection is not about", () => {
    expect(html("traits", { traits, selected: 3 })).toContain('fill="#5b5e55"');
  });

  it("draws an animal no drive has moved, before any history to compare it with", () => {
    const page = html("animal", { followed: { id: 7, report } });
    expect(page).toContain("1.5 hours");
    expect(page).not.toContain("NaN");
  });

  it("says so when the followed animal has died", () => {
    expect(html("animal", { followed: { id: 7, report: "dead" } })).toContain("Animal 7 has died");
  });
});
