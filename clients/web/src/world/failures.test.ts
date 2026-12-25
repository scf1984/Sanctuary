import { describe, expect, it } from "vitest";

import { describeFailures, failed, NO_FAILURES, recovered } from "./failures";

describe("failures", () => {
  it("says nothing while every read succeeds", () => {
    expect(describeFailures(NO_FAILURES)).toBeNull();
  });

  it("names each failing read, and an error they share once", () => {
    const lost = failed(failed(NO_FAILURES, "the animals", new TypeError("Failed to fetch")), "the ledger", new TypeError("Failed to fetch"));
    expect(describeFailures(lost)).toBe("Could not read the animals, the ledger (TypeError: Failed to fetch)");
  });

  it("clears only the read that recovered", () => {
    const both = failed(failed(NO_FAILURES, "the animals", "a"), "the ledger", "b");
    const one = recovered(both, "the animals");
    expect(describeFailures(one)).toBe("Could not read the ledger (b)");
    expect(describeFailures(recovered(one, "the ledger"))).toBeNull();
  });

  // Every refresh of a healthy world reports a recovery. A new map each time would re-render the
  // whole game several times a tick.
  it("is the same map when nothing was failing", () => {
    expect(recovered(NO_FAILURES, "the animals")).toBe(NO_FAILURES);
  });
});
