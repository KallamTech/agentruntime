// Emitting custom stream events (shapes in `events.ts`).

import type { Configurable } from "./context.js";
import { scope, withScope } from "./engine-context.js";
import type { EngineHost } from "./host.js";
import { log } from "./log.js";
import { write } from "./runtime.js";

/** Send a custom event to whoever streams the run; dropped outside one. Never throws. */
export function emitEvent(event: Record<string, unknown>): void {
  try {
    write("custom", event);
  } catch {
    // An event is only a live update; the saves before it are what a client reads on reconnect.
  }
}

/** Show the inline progress chip ("Reviewing 21 of 23…"). */
export function emitLiveProgress(current: number, total: number, text: string, canCancel = true): void {
  emitEvent({ type: "live_progress", current, total, text, canCancel });
}

export function emitLiveProgressDone(): void {
  emitEvent({ type: "live_progress_done" });
}

/** `usage` events emitted inside `fn` are tagged `task` (a router's, an enhancer gate's). */
export function usageTagged<T>(task: string, fn: () => T): T {
  const outer = scope().writer;
  return withScope(
    {
      writer: (kind, payload) => {
        if (!outer) return;
        const usage =
          kind === "custom" &&
          payload &&
          typeof payload === "object" &&
          (payload as Record<string, unknown>).type === "usage";
        outer(kind, usage ? { ...(payload as Record<string, unknown>), task } : payload);
      },
    },
    fn,
  );
}

/** Where a turn hook's stream goes: its `usage` events to `host.onUsage`. */
export function usageWriter(host: EngineHost, configurable: Configurable) {
  return (kind: string, payload: unknown): void => {
    if (!host.onUsage || kind !== "custom" || !payload || typeof payload !== "object") return;
    if ((payload as Record<string, unknown>).type !== "usage") return;
    try {
      host.onUsage(payload as Record<string, unknown>, configurable);
    } catch (error) {
      log.error("onUsage failed", error);
    }
  };
}
