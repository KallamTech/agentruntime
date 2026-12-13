// Where a run's time goes (model, tools, host calls, the engine), reported once per run as the
// `run_timing` event. Segments are named by category: `model`, `tool.<name>`, `host.*`,
// `engine.*`, `checkpoint.*`.

import { performance } from "node:perf_hooks";

import { scope, withScope } from "./engine-context.js";

export const CATEGORIES = ["model", "tool", "host", "engine", "checkpoint"] as const;

const round = (x: number, digits: number) => Math.round(x * 10 ** digits) / 10 ** digits;

export class TurnProfile {
  started = performance.now() / 1000;
  ended: number | null = null;
  segments = new Map<string, number[]>();
  intervals: [string, number, number][] = [];
  modelCalls: { ms: number; first_token_ms: number | null }[] = [];
  steps = new Map<string, number[]>();

  absorb(other: TurnProfile): void {
    for (const [name, times] of other.segments) this.segments.set(name, [...(this.segments.get(name) ?? []), ...times]);
    this.intervals.push(...other.intervals);
    this.modelCalls.push(...other.modelCalls);
    for (const [name, times] of other.steps) this.steps.set(name, [...(this.steps.get(name) ?? []), ...times]);
  }

  add(name: string, seconds: number, span?: [number, number]): void {
    this.segments.set(name, [...(this.segments.get(name) ?? []), seconds]);
    if (span) this.intervals.push([name, span[0], span[1]]);
  }

  /** Wall time covered by segments under `prefix` (all when empty), overlaps counted once. */
  busy(prefix = ""): number {
    const spans = this.intervals
      .filter(([name]) => !prefix || name === prefix || name.startsWith(`${prefix}.`))
      .map(([, start, end]) => [start, end] as const)
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let covered = 0;
    let reach = -Infinity;
    for (const [start, end] of spans) {
      if (end <= reach) continue;
      covered += end - Math.max(start, reach);
      reach = end;
    }
    return covered;
  }

  total(prefix: string): number {
    let sum = 0;
    for (const [name, times] of this.segments) {
      if (name === prefix || name.startsWith(`${prefix}.`)) for (const t of times) sum += t;
    }
    return sum;
  }

  wall(): number {
    return (this.ended ?? performance.now() / 1000) - this.started;
  }

  /** The `run_timing` breakdown: milliseconds per category, model calls, tools and steps. */
  report(): Record<string, unknown> {
    const wall = this.wall();
    const byCategory: Record<string, number> = {};
    for (const category of CATEGORIES) byCategory[category] = this.total(category);
    byCategory.checkpoint = this.busy("checkpoint");
    const tools: [string, { count: number; ms: number; max_ms: number }][] = [];
    const segments: Record<string, { ms: number; count: number }> = {};
    for (const name of [...this.segments.keys()].sort()) {
      const times = this.segments.get(name)!;
      const sum = times.reduce((a, b) => a + b, 0);
      if (name.startsWith("tool.")) {
        tools.push([
          name.slice(5),
          { count: times.length, ms: round(sum * 1000, 1), max_ms: round(Math.max(...times) * 1000, 1) },
        ]);
      } else if (name !== "model") {
        segments[name] = { ms: round(sum * 1000, 3), count: times.length };
      }
    }
    tools.sort((a, b) => b[1].ms - a[1].ms);
    const steps: Record<string, { count: number; ms: number }> = {};
    for (const [name, times] of this.steps) {
      steps[name] = { count: times.length, ms: round(times.reduce((a, b) => a + b, 0) * 1000, 1) };
    }
    return {
      wall_ms: round(wall * 1000, 2),
      ...Object.fromEntries(Object.entries(byCategory).map(([c, t]) => [`${c}_ms`, round(t * 1000, 2)])),
      unattributed_ms: round((wall - this.busy()) * 1000, 2),
      model_calls: this.modelCalls,
      tools: Object.fromEntries(tools),
      steps,
      segments,
    };
  }
}

/** Run `fn` with a fresh profile; inside another profiled block it is folded into that one. */
export async function profileTurn<T>(fn: (profile: TurnProfile) => Promise<T>): Promise<T> {
  const parent = scope().profile;
  const profile = new TurnProfile();
  try {
    return await withScope({ profile }, () => fn(profile));
  } finally {
    profile.ended = performance.now() / 1000;
    parent?.absorb(profile);
  }
}

export function recordModelCall(ms: number, firstTokenMs: number | null): void {
  scope().profile?.modelCalls.push({
    ms: round(ms, 1),
    first_token_ms: firstTokenMs === null ? null : round(firstTokenMs, 1),
  });
}

export function recordStep(name: string, seconds: number): void {
  const profile = scope().profile;
  if (profile) profile.steps.set(name, [...(profile.steps.get(name) ?? []), seconds]);
}

/** Time `fn` under `name` in the current profile. */
export function segment<T>(name: string, fn: () => T): T {
  const profile = scope().profile;
  if (!profile) return fn();
  const start = performance.now() / 1000;
  const done = () => {
    const end = performance.now() / 1000;
    profile.add(name, end - start, [start, end]);
  };
  let result: T;
  try {
    result = fn();
  } catch (error) {
    done();
    throw error;
  }
  if (result instanceof Promise) {
    return result.finally(done) as T;
  }
  done();
  return result;
}

/** Like `segment`, minus time recorded under `nested` inside it. */
export async function segmentExcluding<T>(name: string, nested: string, fn: () => Promise<T>): Promise<T> {
  const profile = scope().profile;
  if (!profile) return fn();
  const start = performance.now() / 1000;
  const before = profile.total(nested);
  try {
    return await fn();
  } finally {
    const end = performance.now() / 1000;
    profile.add(name, end - start - (profile.total(nested) - before), [start, end]);
  }
}

export function currentProfile(): TurnProfile | undefined {
  return scope().profile;
}
