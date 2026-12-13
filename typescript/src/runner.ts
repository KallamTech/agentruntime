// Driving the runtime for one turn, independent of the transport.

import type { RunConfig } from "./context.js";
import type { AgentRuntime, RunInput, RunOptions, StreamItem } from "./runtime.js";

/**
 * `runtime.stream`, retried once when loading the thread failed before the run started with an
 * error `retryOn` accepts (a stale pooled connection); once a step ran, retrying would apply the
 * input twice.
 */
export async function* astreamTurn(
  runtime: AgentRuntime,
  input: RunInput,
  config: RunConfig,
  options: RunOptions & { retryOn?: (error: unknown) => boolean } = {},
): AsyncGenerator<StreamItem> {
  let retried = false;
  for (;;) {
    const stream = runtime.stream(input, config, options);
    let first: IteratorResult<StreamItem>;
    try {
      first = await stream.next();
    } catch (error) {
      const beforeRun = Boolean((error as { beforeRun?: boolean } | null)?.beforeRun);
      if (retried || !beforeRun || !options.retryOn?.(error)) throw error;
      retried = true;
      continue;
    }
    if (first.done) return;
    yield first.value;
    yield* stream;
    return;
  }
}

/** Answer text the agent streamed, from a `["token", text]` item; else null. */
export function agentToken(chunk: unknown): string | null {
  if (Array.isArray(chunk) && chunk.length === 2 && chunk[0] === "token" && chunk[1]) return String(chunk[1]);
  return null;
}

/** The payload of the pause the thread waits on, or null. */
export async function pendingInterrupt(
  runtime: AgentRuntime,
  config: RunConfig,
): Promise<Record<string, unknown> | null> {
  const state = await runtime.getState(config);
  if (state.pending === null) return null;
  const value = state.pending.value;
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : { prompt: String(value) };
}
