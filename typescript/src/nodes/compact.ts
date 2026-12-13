// The compact step: drop old messages, folding them into the host's memory first (SPEC §3).

import { type BaseMessage, RemoveMessage } from "@langchain/core/messages";

import {
  COMPACT_GIVE_UP_AFTER,
  COMPACT_RETRY_AFTER_MESSAGES,
  countText,
  currentTurn,
  findCutPoint,
  totalTokens,
  turnStart,
} from "../compaction.js";
import type { Configurable, RunConfig } from "../context.js";
import type { EngineHost } from "../host.js";
import { log } from "../log.js";
import { OPEN_MODULES_KEY, type OpenModules, stillOpen } from "../modules.js";
import { segment } from "../profiling.js";
import type { ResultStore } from "../results.js";
import { RetrievedContext, type RetrievedItem } from "../retrieved-context.js";
import { emitLiveProgress, emitLiveProgressDone } from "../streaming.js";
import { transcript, transcriptWhole } from "../summary.js";

type State = Record<string, unknown>;

/**
 * The dropped messages in order, in parts whose transcript (SPEC §15) is at most `budget` tokens, so
 * each summary call fits the model's window (a smaller model plugged in after a larger one leaves
 * more than it can read at once). A message larger than that alone is a part of its own; no budget:
 * one part.
 */
export function summaryParts(dropped: BaseMessage[], budget: number | null): BaseMessage[][] {
  if (budget === null || !dropped.length) return [dropped];
  const parts: BaseMessage[][] = [];
  let part: BaseMessage[] = [];
  let used = 0;
  for (const message of dropped) {
    const size = countText(transcript([message]));
    if (part.length && used + size > budget) {
      parts.push(part);
      part = [];
      used = 0;
    }
    part.push(message);
    used += size;
  }
  parts.push(part);
  return parts;
}

/**
 * The most transcript tokens one summary call takes: half the window less the current summary, at
 * least an eighth of the window; null without a window.
 */
export function partBudget(window: number | null | undefined, summary: string): number | null {
  if (!window || window <= 0) return null;
  return Math.max(Math.floor(window / 8), Math.floor(window / 2) - countText(summary));
}

/** The dropped messages, whole, as one stored result; its ref, or null when it couldn't be saved. */
async function keepDropped(
  results: ResultStore,
  threadId: string,
  dropped: BaseMessage[],
  batch: number,
): Promise<string | null> {
  const ref = `compacted-${batch}`;
  try {
    await results.save(threadId, {
      ref,
      tool: "compaction",
      args: {},
      content: transcriptWhole(dropped),
      digest: null,
      createdAt: new Date(),
      parts: null,
    });
    return ref;
  } catch (error) {
    log.error("compact: keeping the dropped messages failed", error);
    return null;
  }
}

export async function compactMessages(
  state: State,
  config: RunConfig,
  options: { host: EngineHost; store?: unknown; results?: ResultStore | null },
): Promise<State> {
  const { host, store } = options;
  const results = options.results ?? null;
  const messages = [...((state.messages as BaseMessage[] | undefined) ?? [])];
  const cold = Boolean(state.cold_fold);
  const limits = host.limitsFor((config.configurable ?? {}) as Configurable);
  const keep = cold ? limits.restKeepTokens : limits.keepTokens;
  const cleared: State = cold ? { cold_fold: false } : {};
  const cut = segment("engine.compaction", () => findCutPoint(messages, { keepTokenBudget: keep }));
  if (cut <= 0) return { messages: [], ...cleared };

  const anchor = turnStart(messages, cut);
  const dropped = messages.slice(0, cut).filter((_, k) => k !== anchor);
  const configurable = (config.configurable ?? {}) as Configurable;
  emitLiveProgress(0, dropped.length, `Compacting earlier turns (${dropped.length} messages)…`, false);
  try {
    let summarized: State = {};
    let saved = true;
    let written = "";
    const summarizer = host.summarizer;
    if (summarizer) {
      let summary: string | null;
      try {
        const window = host.models.contextWindow?.(host.models.modelId(configurable));
        summary = String(state.summary || "");
        let parts = summaryParts(dropped, partBudget(window, summary));
        let done = 0;
        for (let k = 0; parts.length > 0; k++) {
          const part = parts[0]!;
          const total = k + parts.length;
          if (total > 1) emitLiveProgress(k, total, `Compacting earlier turns (part ${k + 1} of ${total})…`, false);
          summary = await segment("host.summarizer", () => summarizer.summarize(summary!, part, configurable));
          if (!summary) break;
          written = summary;
          done += part.length;
          const rest = dropped.slice(done);
          parts = rest.length > 0 ? summaryParts(rest, partBudget(window, summary)) : [];
        }
      } catch (error) {
        log.error("compact: summarizer raised", error);
        summary = null;
      }
      saved = Boolean(summary);
      summarized = { summary };
    }
    if (saved) {
      try {
        saved = await segment("host.memory", () =>
          host.memory.absorb(configurable, store, dropped, [
            ...((state.subgraph_research as unknown[] | undefined) ?? []),
          ]),
        );
      } catch (error) {
        log.error("compact: memory absorb raised", error);
        saved = false;
      }
    }
    const failures = Number(state.compact_failures) || 0;
    if (!saved) {
      const threadId = configurable.thread_id;
      const batch = (Number(state.compacted_kept) || 0) + 1;
      const kept =
        (failures >= COMPACT_GIVE_UP_AFTER ||
          (limits.compactNowTokens !== null && totalTokens(messages) >= limits.compactNowTokens)) &&
        results !== null &&
        threadId
          ? await keepDropped(results, String(threadId), dropped, batch)
          : null;
      if (kept === null) {
        return {
          messages: [],
          compact_retry_at: messages.length + COMPACT_RETRY_AFTER_MESSAGES,
          compact_failures: failures + 1,
          ...cleared,
        };
      }
      const base = written || String(state.summary || "");
      const line = `[${dropped.length} earlier messages were put away: recall_result(ref="${kept}") gives them word for word.]`;
      summarized = { summary: base ? `${base}\n\n${line}` : line, compacted_kept: batch };
      log.warn(`compact: not saved after ${failures + 1} tries; ${dropped.length} messages kept as ${kept}`);
    }
    const removals = dropped.filter((m) => m.id).map((m) => new RemoveMessage({ id: m.id! }));
    const retained = [...(anchor !== null ? [messages[anchor]!] : []), ...messages.slice(cut)];
    const blob: string[] = [];
    for (const message of retained) {
      const content: unknown = message.content;
      if (typeof content === "string") blob.push(content);
      else if (Array.isArray(content)) {
        for (const part of content) {
          if (part && typeof part === "object" && typeof (part as Record<string, unknown>).text === "string") {
            blob.push((part as Record<string, unknown>).text as string);
          }
        }
      }
    }
    const haystack = blob.join("\n");
    const stillInView = (item: RetrievedItem) => {
      const label = String(item.label || "");
      return label.length >= 12 && /\d/.test(label) && haystack.includes(label);
    };
    const surviving = RetrievedContext.fromState(state.retrieved_context);
    surviving.retain(stillInView);
    return {
      messages: removals,
      ...cleared,
      ...summarized,
      compact_retry_at: 0,
      compact_failures: 0,
      subgraph_research: [],
      retrieved_context: surviving.serialize(),
      [OPEN_MODULES_KEY]: stillOpen(
        (state[OPEN_MODULES_KEY] as OpenModules | undefined) ?? {},
        retained,
        currentTurn(messages),
      ),
      memory_context_stable: null,
      scratchpad_stable: null,
      context_line_stable: null,
    };
  } finally {
    emitLiveProgressDone();
  }
}
