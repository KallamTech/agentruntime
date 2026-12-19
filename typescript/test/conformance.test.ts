import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { loadCases, runCase } from "../src/conformance/index.js";
import { MemoryThreadStore } from "../src/threads.js";

const dir = process.env.AGENTRUNTIME_CASES ?? resolve(import.meta.dirname, "../../conformance/cases");

/** A store whose calls (all of them, or the ones named) take a moment, as a database's do. */
function slowStore(slowed: string[] | null): MemoryThreadStore {
  return new Proxy(new MemoryThreadStore(), {
    get(target, key, receiver) {
      const value: unknown = Reflect.get(target, key, receiver);
      if (typeof value !== "function") return value;
      if (slowed !== null && !slowed.includes(String(key))) return value.bind(target) as unknown;
      return async (...args: unknown[]) => {
        await new Promise((done) => setTimeout(done, 1));
        return (value as (...args: unknown[]) => unknown).apply(target, args);
      };
    },
  });
}

describe("conformance cases", () => {
  const cases = loadCases(dir);

  it("finds every case", () => {
    expect(cases.length).toBeGreaterThanOrEqual(43);
  });

  for (const [name, c] of cases) {
    it(name, async () => {
      expect(await runCase(c)).toEqual(c.expect);
    });
  }
});

// An action is taken from outside the run. A case must hold the run until it has landed, or the
// case passes on a store that answers at once and fails now and then on a database.
describe("cases with actions give the same result on a slow store", () => {
  const acting = loadCases(dir).filter(([, c]) =>
    ((c.steps as { when?: unknown[] }[] | undefined) ?? []).some((step) => step.when?.length),
  );

  it("finds them", () => {
    expect(acting.length).toBeGreaterThanOrEqual(9);
  });

  // What an action calls (a send reads the run, then adds to the inbox), and everything.
  const stores: [string, string[] | null][] = [
    ["action", ["runOf", "enqueue", "requestStop"]],
    ["all", null],
  ];
  for (const [name, c] of acting) {
    it.each(stores)(`${name} (%s)`, async (_label, slowed) => {
      expect(await runCase(c, { threads: slowStore(slowed) })).toEqual(c.expect);
    });
  }
});
