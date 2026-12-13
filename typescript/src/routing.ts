// Routes between the loop's steps (SPEC §3).

import type { BaseMessage } from "@langchain/core/messages";

import { shouldCompact as overBudget, totalTokens } from "./compaction.js";
import type { RunConfig } from "./context.js";
import { EngineLimits } from "./host.js";
import { isAI } from "./messages.js";
import { toolCallsOf } from "./message-sanitize.js";
import { segment } from "./profiling.js";

const DEFAULT_LIMITS = new EngineLimits();

/** `compact` when the history is over budget and a safe cut exists (or a cold turn folds), else `agent`. */
export function shouldCompact(state: Record<string, unknown>, limits: EngineLimits = DEFAULT_LIMITS): string {
  if (state.cold_fold) return "compact";
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  if (
    messages.length < (Number(state.compact_retry_at) || 0) &&
    (limits.compactNowTokens === null || totalTokens(messages) < limits.compactNowTokens)
  )
    return "agent";
  const [compact] = segment("engine.tokens", () =>
    overBudget(messages, { threshold: limits.compactThresholdTokens, keepTokenBudget: limits.keepTokens }),
  );
  return compact ? "compact" : "agent";
}

/** `"fast"` or `"thinking"` from `configurable.effort`; anything else counts as thinking. */
export function resolveEffort(configurable: Record<string, unknown>): string {
  const raw = configurable.effort;
  if (typeof raw !== "string") return "thinking";
  return raw.trim().toLowerCase() === "fast" ? "fast" : "thinking";
}

export function routeAfterConsumePending(
  state: Record<string, unknown>,
  config: RunConfig,
  options: { canEnhance: boolean; limits?: EngineLimits },
): string {
  const features = (config.configurable?.features as Record<string, unknown> | undefined) ?? {};
  if (options.canEnhance && features.prompt_enhancer) return "enhance";
  return shouldCompact(state, options.limits ?? DEFAULT_LIMITS);
}

/** `tools` when the reply calls any, else `end`. */
export function routeAfterAgent(state: Record<string, unknown>): string {
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  if (!messages.length) return "end";
  return toolCallsOf(messages[messages.length - 1]).length ? "tools" : "end";
}

/** After delivering mid-turn messages: end if nothing was delivered after a final answer. */
export function routeAfterCheckPending(state: Record<string, unknown>, limits: EngineLimits = DEFAULT_LIMITS): string {
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  const last = messages[messages.length - 1];
  if (isAI(last) && !toolCallsOf(last).length) return "end";
  return shouldCompact(state, limits);
}
