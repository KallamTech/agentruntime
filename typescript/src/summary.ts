// The built-in running summarizer (SPEC §15).

import type { BaseMessage } from "@langchain/core/messages";

import { type AuxModel, complete, messageText } from "./aux-model.js";
import type { Configurable } from "./context.js";
import type { Summarizer } from "./host.js";
import { isAI, isHuman, isTool } from "./messages.js";
import { pyJsonDumps, pyLen, pySlice, pyStrip, pyThousands } from "./py.js";

export const SUMMARY_HEADING = "## Earlier in this conversation";

export const SUMMARY_INSTRUCTIONS = `You maintain a running summary of an ongoing conversation between a user and an AI assistant. The conversation just exceeded its message-window budget, so the messages you are given are about to be removed from the live history. Your job is to absorb their gist into the running summary BEFORE they are dropped.

Preserve every fact, decision, citation, and pending question that mattered; these messages will not be visible to the assistant on its next turn. Tool results contain the substance: capture the findings, not just "ran tool X". Keep the existing summary intact; this is an additive update, not a rewrite.

Stay under {max_tokens} tokens. If the result would exceed that, compress the OLDER portions of the previous summary first, since the messages you are absorbing now are the most relevant new content.

Reply with the updated summary only, as plain text, with no preamble.`;

/** How much of a tool call's arguments, and of a tool result, the transcript shows (SPEC §15). */
export const TRANSCRIPT_CALL_CHARS = 2000;
export const TRANSCRIPT_RESULT_CHARS = 8000;

/** `text`'s first `limit` characters, and how many more there were. */
function upTo(text: string, limit: number): string {
  const n = pyLen(text);
  return n <= limit || !Number.isFinite(limit)
    ? text
    : `${pySlice(text, 0, limit)} … [${pyThousands(n - limit)} more characters]`;
}

/**
 * The messages as the chronological transcript the summarizer reads. A call's arguments show their
 * first `TRANSCRIPT_CALL_CHARS` characters and a result its first `TRANSCRIPT_RESULT_CHARS`: a whole
 * page an agent wrote, or a long result (kept in the result store), would make the summary's call too
 * big to finish.
 */
export function transcript(messages: readonly BaseMessage[]): string {
  return lines(messages, TRANSCRIPT_CALL_CHARS, TRANSCRIPT_RESULT_CHARS);
}

/** The transcript with every argument and result whole: what compaction keeps when no summary came. */
export function transcriptWhole(messages: readonly BaseMessage[]): string {
  return lines(messages, Infinity, Infinity);
}

function lines(messages: readonly BaseMessage[], callChars: number, resultChars: number): string {
  const lines: string[] = [];
  for (const message of messages) {
    const text = pyStrip(messageText(message.content));
    if (isHuman(message)) lines.push(`USER: ${text}`);
    else if (isAI(message)) {
      if (text) lines.push(`ASSISTANT: ${text}`);
      for (const call of message.tool_calls ?? []) {
        lines.push(`  → tool_call: ${call.name}(${upTo(pyJsonDumps(call.args ?? {}), callChars)})`);
      }
    } else if (isTool(message)) lines.push(`TOOL[${message.name || "tool"}]: ${upTo(text, resultChars)}`);
    else if (text) lines.push(text);
  }
  return lines.length ? lines.join("\n") : "(no messages)";
}

export interface ModelSummarizerFields {
  model: AuxModel;
  instructions?: string;
  maxTokens?: number;
  heading?: string;
  /**
   * How long one summary may take; null (the default): as long as it takes, the agent waiting
   * ("Compacting earlier turns…"), stopped only with its run. It reads every message compaction drops.
   */
  timeoutSeconds?: number | null;
}

/** A `Summarizer` that asks `model` to fold dropped messages into the summary. */
export class ModelSummarizer implements Summarizer {
  readonly model: AuxModel;
  readonly instructions: string;
  readonly maxTokens: number;
  readonly heading: string;
  readonly timeoutSeconds: number | null;

  constructor(fields: ModelSummarizerFields) {
    this.model = fields.model;
    this.instructions = fields.instructions ?? SUMMARY_INSTRUCTIONS;
    this.maxTokens = fields.maxTokens ?? 25_000;
    this.heading = fields.heading ?? SUMMARY_HEADING;
    this.timeoutSeconds = fields.timeoutSeconds ?? null;
    Object.freeze(this);
  }

  async summarize(prior: string, dropped: BaseMessage[], _configurable: Configurable): Promise<string | null> {
    const system = this.instructions.split("{max_tokens}").join(String(this.maxTokens));
    const user =
      `PREVIOUS SUMMARY:\n${prior || "None yet."}\n\n` + `MESSAGES BEING DROPPED (in order):\n${transcript(dropped)}`;
    return (await complete(this.model, system, user, { task: "summary", timeoutSeconds: this.timeoutSeconds })) || null;
  }
}
