// A run's spending limit (SPEC §7): what its model calls cost, priced as they return.

import type { Configurable } from "./context.js";
import { log } from "./log.js";
import { costOf, type Price } from "./usage.js";

export const BUDGET_KEY = "max_run_usd";

export class RunSpend {
  usd = 0;
  readonly unpriced = new Set<string>();
  reported = false;

  constructor(
    readonly limit: number,
    readonly prices: Readonly<Record<string, Price>>,
    readonly aliases: Readonly<Record<string, string>>,
    readonly owner: Map<unknown, unknown>,
  ) {}

  add(event: Record<string, unknown>): void {
    const model = String(event.model || "");
    const cost = costOf(Number(event.input_tokens || 0), Number(event.output_tokens || 0), model, this.prices, {
      cachedTokens: Number(event.cached_tokens || 0),
      aliases: this.aliases,
    });
    if (cost === null) {
      if (!this.unpriced.has(model)) {
        this.unpriced.add(model);
        log.warn(`budget: no price for model '${model}'; its calls count as free`);
      }
      return;
    }
    this.usd += cost;
  }

  get reached(): boolean {
    return this.usd >= this.limit;
  }
}

/** `configurable.max_run_usd` when it is a number, else `fallback`. */
export function runLimit(configurable: Configurable, fallback: number | null): number | null {
  const value = configurable[BUDGET_KEY];
  return typeof value === "number" ? value : fallback;
}
