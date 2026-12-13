import type { BaseMessage } from "@langchain/core/messages";

import type { Note } from "./scratchpad.js";

/** The thread's values (SPEC §6.3 `values`); everything but `messages` is plain JSON. */
export interface ChatState {
  messages: BaseMessage[];
  /** Steps this run may still take; set by the runtime before each step, not saved. */
  remaining_steps?: number;
  sources?: Record<string, unknown>[];
  tool_calls?: Record<string, unknown>[];
  needs_human_input?: boolean;
  human_input_request?: Record<string, unknown>;
  human_feedback?: Record<string, unknown>;
  plan?: Record<string, unknown>[];
  subgraph_research?: unknown[];
  effort?: string;
  system_prompt_stable?: string | null;
  retrieved_context?: Record<string, unknown>;
  content_seen?: boolean;
  finished?: boolean;
  /** Delivery entries a run was started with, taken by `consume_pending`. */
  deliveries?: Record<string, unknown>[];
  jobs?: Record<string, unknown>[];
  host_keys?: Record<string, unknown>;
  memory_context_stable?: string | null;
  /** The agent's notes (`scratchpad.ts`). */
  scratchpad?: Note[];
  /** The context line as this turn shows it (SPEC §4); frozen like `memory_context_stable`. */
  context_line_stable?: string | null;
  /** The notes as this turn shows them; frozen like `memory_context_stable`. */
  scratchpad_stable?: string | null;
  /** Deferred modules opened on this thread: module name -> its tools (SPEC §27). */
  open_modules?: Record<string, string[]>;
  last_model_call_at?: number;
  last_model_id?: string;
  turn_evicted?: number;
  turn_idle_seconds?: number | null;
  cold_fold?: boolean;
  prompt_enhancement?: Record<string, unknown>;
  compact_retry_at?: number;
  /** Compactions that failed in a row (SPEC §15). */
  compact_failures?: number;
  /** Batches of dropped messages stored whole after compaction gave up (SPEC §15). */
  compacted_kept?: number;
  [key: string]: unknown;
}

/** Tool calls per user turn before the agent is told to finalize. */
export const MAX_TOOL_CALLS_PER_TURN = 300;
/** Steps left at which the agent answers with tools off. */
export const WRAP_UP_REMAINING_STEPS = 8;
/** Seconds into a run at which the agent answers with tools off. */
export const WRAP_UP_AFTER_SECONDS = 25 * 60;
