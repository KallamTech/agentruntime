/** The keys of `config.configurable` that belong to the engine (SPEC §2). */
export const ENGINE_KEYS: ReadonlySet<string> = new Set([
  "thread_id",
  "run_id",
  "session_id",
  "user_id",
  "assistant_message_id",
  "effort",
  "features",
  "model",
  "tool_selection",
  "run_started_at",
  "max_run_usd",
]);

export type Configurable = Record<string, unknown>;

export interface RunConfig {
  configurable?: Configurable;
  callbacks?: unknown;
  [key: string]: unknown;
}

export interface RunContextFields {
  threadId: string;
  runId?: string | null;
  sessionId?: unknown;
  userId?: string | null;
  /** The assistant row the turn streams into. */
  assistantMessageId?: string | null;
  effort?: string;
  /** Explicit model override; otherwise the host's model provider picks. */
  model?: string | null;
  /** Feature flags; the engine reads `prompt_enhancer`. */
  features?: Record<string, unknown>;
  /** Modules and tools this run may use (`ToolSelection`). */
  toolSelection?: unknown;
  /** When the turn's wrap-up clock started (epoch seconds); absent: no time-based wrap-up. */
  runStartedAt?: number | null;
  /** The run's budget in US dollars (SPEC §7). */
  maxRunUsd?: number | null;
}

/** The engine's keys of a run, turned into a `configurable` map with the host's own keys. */
export class RunContext {
  constructor(readonly fields: RunContextFields) {}

  configurable(hostKeys: Configurable = {}): Configurable {
    const f = this.fields;
    const engine: Configurable = {
      thread_id: f.threadId,
      run_id: f.runId ?? null,
      session_id: f.sessionId ?? null,
      user_id: f.userId ?? null,
      assistant_message_id: f.assistantMessageId ?? null,
      effort: f.effort ?? "thinking",
      features: { ...(f.features ?? {}) },
    };
    if (f.model !== undefined && f.model !== null) engine.model = f.model;
    if (f.toolSelection !== undefined && f.toolSelection !== null) engine.tool_selection = f.toolSelection;
    if (f.runStartedAt !== undefined && f.runStartedAt !== null) engine.run_started_at = f.runStartedAt;
    if (f.maxRunUsd !== undefined && f.maxRunUsd !== null) engine.max_run_usd = f.maxRunUsd;
    const clash = Object.keys(hostKeys)
      .filter((k) => k in engine)
      .sort();
    if (clash.length) throw new Error(`host keys shadow engine keys: ${JSON.stringify(clash)}`);
    return { ...engine, ...hostKeys };
  }
}
