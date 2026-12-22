import { expect, it } from "vitest";

import { findUrls } from "../src/guard.js";

it("finds web addresses in linear time", () => {
  const text = "see _x.evil.com/a, a..b.io/?q www.k.dev and 1.2/3 http://h/i end.of.line";
  expect([...findUrls(text)]).toEqual(["evil.com/a,", "b.io/?q", "www.k.dev", "http://h/i"]);
  const started = performance.now();
  for (const part of ["a.", "a-", "a-".repeat(31) + ".", "."]) {
    expect([...findUrls(part.repeat(200_000 / part.length))]).toEqual([]);
  }
  expect(performance.now() - started).toBeLessThan(5000);
});
