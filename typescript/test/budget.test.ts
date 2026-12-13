import { afterEach, describe, expect, it } from "vitest";

import { RunSpend, runLimit } from "../src/budget.js";
import { setLogger } from "../src/log.js";
import { Price, priceOf } from "../src/usage.js";

afterEach(() => setLogger(null));

describe("the run budget", () => {
  it("takes a number from the run", () => {
    expect(runLimit({ max_run_usd: 2 }, 5)).toBe(2);
    expect(runLimit({ max_run_usd: 0.5 }, null)).toBe(0.5);
    expect(runLimit({ max_run_usd: true }, 5)).toBe(5);
    expect(runLimit({ max_run_usd: "1" }, null)).toBeNull();
    expect(runLimit({}, 5)).toBe(5);
  });

  it("finds a price kept under a gateway's full id, and one under the bare name", () => {
    const gateway = new Price(2, 10);
    const bare = new Price(1, 1);
    expect(priceOf("openai/gpt-6.2-sol", { "openai/gpt-6.2-sol": gateway })).toBe(gateway);
    expect(priceOf("OpenAI/GPT-6.2-sol", { "openai/gpt-6.2-sol": gateway })).toBe(gateway);
    expect(priceOf("xai/grok-9", { "grok-9": bare })).toBe(bare);
    expect(priceOf("xai/grok-9", { "other/grok-9": gateway })).toBeNull();
  });

  it("prices cached input and skips unpriced models", () => {
    const warnings: string[] = [];
    setLogger({ debug: () => {}, info: () => {}, warn: (m: string) => warnings.push(m), error: () => {} });
    const spend = new RunSpend(1, { gpt: new Price(10, 40, 1) }, {}, new Map());
    spend.add({ model: "openai/gpt", input_tokens: 1000, cached_tokens: 500 });
    expect(Math.round(spend.usd * 1e6) / 1e6).toBe(0.0055);
    spend.add({ model: "local", input_tokens: 1e9 });
    spend.add({ model: "local", input_tokens: 1e9 });
    expect(Math.round(spend.usd * 1e6) / 1e6).toBe(0.0055);
    expect(warnings.filter((m) => m.includes("no price"))).toHaveLength(1);
    expect(spend.reached).toBe(false);
    spend.add({ model: "gpt", output_tokens: 25_000 });
    expect(spend.reached).toBe(true);
  });
});
