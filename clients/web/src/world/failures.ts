// Which reads of the world are failing right now (#346). Each refresh owns one entry: it is set when
// the read fails and dropped when the same read next succeeds, so the banner says what on screen is
// out of date and goes away by itself once nothing is.

/** What could not be read, as a person would name it, to the error it last failed with. */
export type Failures = ReadonlyMap<string, string>;

export const NO_FAILURES: Failures = new Map();

export function failed(failures: Failures, what: string, error: unknown): Failures {
  return new Map(failures).set(what, String(error));
}

/** `failures` without `what`. The same map when it was not failing, which is every refresh of a
 * healthy world, so React has nothing to render. */
export function recovered(failures: Failures, what: string): Failures {
  if (!failures.has(what)) return failures;
  const next = new Map(failures);
  next.delete(what);
  return next;
}

/** The banner's sentence, or null while every read is succeeding. A lost service fails them all
 * with one error, so each distinct error is given once. */
export function describeFailures(failures: Failures): string | null {
  if (failures.size === 0) return null;
  return `Could not read ${[...failures.keys()].join(", ")} (${[...new Set(failures.values())].join("; ")})`;
}
