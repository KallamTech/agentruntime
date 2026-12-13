// Token totals from a run's stream (SPEC §9).

import type { AIMessage, BaseMessage } from "@langchain/core/messages";

import { isAI } from "./messages.js";
import { emitEvent } from "./streaming.js";

export const TOKEN_KEYS = ["input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens"] as const;

export type UsageRow = Record<"calls" | (typeof TOKEN_KEYS)[number], number>;

export const PROVIDER_PREFIXES: readonly string[] = [
  "litellm_proxy/",
  "vercel_ai_gateway/openai/",
  "vercel_ai_gateway/anthropic/",
  "vercel_ai_gateway/google/",
  "vercel_ai_gateway/deepseek/",
  "vercel_ai_gateway/zai/",
  "vercel_ai_gateway/",
  "openai/",
  "anthropic/",
  "google/",
  "deepseek/",
  "zai/",
  "microsoft/",
  "litellm/",
];

/** US dollars per million tokens; `cacheRead` null: half the input price. */
export class Price {
  constructor(
    readonly input: number,
    readonly output: number,
    readonly cacheRead: number | null = null,
  ) {
    Object.freeze(this);
  }
}

type Prices = Readonly<Record<string, Price>>;
type Aliases = Readonly<Record<string, string>> | null | undefined;

/** `model`'s price: without its provider prefix, through `aliases`, exactly, else the longest price key it contains. */
export function priceOf(model: string, prices: Prices, aliases?: Aliases): Price | null {
  let key = (model || "").toLowerCase();
  // A price kept under the full id (a gateway's "openai/gpt-5") is found as it is.
  if (Object.hasOwn(prices, key)) return prices[key]!;
  const prefix = PROVIDER_PREFIXES.find((p) => key.startsWith(p));
  if (prefix) key = key.slice(prefix.length);
  if (aliases && Object.hasOwn(aliases, key)) key = aliases[key]!;
  if (Object.hasOwn(prices, key)) return prices[key]!;
  let best = "";
  for (const name of Object.keys(prices)) if (key.includes(name) && name.length > best.length) best = name;
  return best ? prices[best]! : null;
}

function round6(value: number): number {
  return Math.round(value * 1e6) / 1e6;
}

/** US dollars for one model's tokens; null without a price. */
export function costOf(
  inputTokens: number,
  outputTokens: number,
  model: string,
  prices: Prices,
  options: { cachedTokens?: number; aliases?: Aliases } = {},
): number | null {
  const price = priceOf(model, prices, options.aliases);
  if (!price) return null;
  const cached = options.cachedTokens ?? 0;
  const cacheRate = price.cacheRead === null ? price.input * 0.5 : price.cacheRead;
  return round6(
    ((inputTokens - cached) / 1_000_000) * price.input +
      (cached / 1_000_000) * cacheRate +
      (outputTokens / 1_000_000) * price.output,
  );
}

function empty(): UsageRow {
  return { calls: 0, input_tokens: 0, output_tokens: 0, cached_tokens: 0, reasoning_tokens: 0 };
}

/** Sums the tokens of `model_call` and `usage` events per model; other events are ignored. */
export class UsageLedger {
  readonly models = new Map<string, UsageRow>();
  readonly startedAt: number;
  firstTokenAt: number | null = null;

  constructor(options: { startedAt?: number } = {}) {
    this.startedAt = options.startedAt ?? Date.now() / 1000;
  }

  add(event: Record<string, unknown>): void {
    if (!event || (event.type !== "model_call" && event.type !== "usage")) return;
    const model = event.model ? String(event.model) : "";
    let row = this.models.get(model);
    if (!row) {
      row = empty();
      this.models.set(model, row);
    }
    row.calls += 1;
    for (const key of TOKEN_KEYS) row[key] += Math.trunc(Number(event[key] || 0));
  }

  /** The answer's first token arrived (later calls change nothing). */
  token(): void {
    this.firstTokenAt ??= Date.now() / 1000;
  }

  /** One item of a run's stream, as `stream` yields it. */
  feed(kind: string, payload: unknown): void {
    if (kind === "token") this.token();
    else if (kind === "custom" && payload && typeof payload === "object") this.add(payload as Record<string, unknown>);
  }

  get latencyMs(): number | null {
    return this.firstTokenAt === null ? null : Math.trunc((this.firstTokenAt - this.startedAt) * 1000);
  }

  get durationMs(): number {
    return Math.trunc((Date.now() / 1000 - this.startedAt) * 1000);
  }

  byModel(): Record<string, UsageRow> {
    return Object.fromEntries([...this.models].map(([model, row]) => [model, { ...row }]));
  }

  total(): UsageRow {
    const total = empty();
    for (const row of this.models.values()) {
      for (const key of Object.keys(total) as (keyof UsageRow)[]) total[key] += row[key];
    }
    return total;
  }

  costs(prices: Prices, aliases?: Aliases): Record<string, number | null> {
    return Object.fromEntries(
      [...this.models].map(([model, row]) => [
        model,
        costOf(row.input_tokens, row.output_tokens, model, prices, { cachedTokens: row.cached_tokens, aliases }),
      ]),
    );
  }

  /** US dollars for every model; null when one of them has no price. */
  cost(prices: Prices, aliases?: Aliases): number | null {
    const values = Object.values(this.costs(prices, aliases));
    if (values.some((v) => v === null)) return null;
    return round6(values.reduce<number>((sum, v) => sum + (v ?? 0), 0));
  }
}

/** A `usage` event for a model call made outside the run's loop (a summary, say); `model` names it when the reply doesn't. */
export function reportUsage(message: BaseMessage, task: string, model?: string): void {
  const meta = (message as AIMessage).usage_metadata as Record<string, unknown> | undefined;
  if (!isAI(message) || !meta) return;
  const details = (meta.input_token_details as Record<string, unknown> | undefined) ?? {};
  const out = (meta.output_token_details as Record<string, unknown> | undefined) ?? {};
  emitEvent({
    type: "usage",
    task,
    model: String(((message.response_metadata ?? {}) as Record<string, unknown>).model_name || model || ""),
    input_tokens: Math.trunc(Number(meta.input_tokens || 0)),
    output_tokens: Math.trunc(Number(meta.output_tokens || 0)),
    cached_tokens: Math.trunc(Number(details.cache_read || 0)),
    reasoning_tokens: Math.trunc(Number(out.reasoning || 0)),
  });
}
