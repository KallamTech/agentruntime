import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import { condense, NOTABLE } from "../src/condense.js";

interface Vector {
  name: string;
  text: string;
  wrapped: boolean;
  expect: string | null;
}

const VECTORS = (
  JSON.parse(
    readFileSync(fileURLToPath(new URL("../../conformance/condense/vectors.json", import.meta.url)), "utf8"),
  ) as {
    cases: Vector[];
  }
).cases;

describe("condensing large tool results (SPEC §8)", () => {
  it.each(VECTORS.map((v) => [v.name, v] as const))("%s", (_, v) => {
    expect(condense(v.text, "r1", v.wrapped)).toBe(v.expect);
  });

  it("keeps condensed JSON as JSON, with the notable item between", () => {
    const rows = Array.from({ length: 40 }, (_, i) => ({ id: i, status: i === 25 ? "failed: card declined" : "paid" }));
    const out = condense(JSON.stringify({ rows }), "r9", false)!;
    const body = out.slice(out.indexOf("\n") + 1);
    const kept = (JSON.parse(body) as { rows: ({ id: number } | string)[] }).rows;
    expect(kept.map((r) => (typeof r === "string" ? r : r.id))).toEqual([
      ...Array.from({ length: 10 }, (_, i) => i),
      "[… 15 items left out]",
      25,
      "[… 11 items left out]",
      37,
      38,
      39,
    ]);
  });

  it("matches notable words in ASCII cases only", () => {
    expect(NOTABLE.test("Timed Out")).toBe(true);
    expect(NOTABLE.test("tracebacK")).toBe(false);
  });
});
