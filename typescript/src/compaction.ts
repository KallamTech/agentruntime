import { createHash } from "node:crypto";

import type { BaseMessage } from "@langchain/core/messages";
import { Tiktoken } from "js-tiktoken/lite";
import cl100kBase from "js-tiktoken/ranks/cl100k_base";

import { log } from "./log.js";
import { mediaTokens } from "./media.js";
import { isAI, isHuman, isTool } from "./messages.js";
import { pyRepr, pyStr } from "./py.js";

/** History size that triggers compaction. */
export const COMPACT_TOKEN_THRESHOLD = 200_000;
/** What the tail must hold at least after compaction. */
export const KEEP_TOKEN_BUDGET = 100_000;
/** After a failed memory save, wait this many new messages before compacting again. */
export const COMPACT_RETRY_AFTER_MESSAGES = 6;
/** After this many failed compactions in a row, the next keeps what it drops in the result store. */
export const COMPACT_GIVE_UP_AFTER = 2;

const PER_MESSAGE_OVERHEAD = 4;
const TEXT_CACHE_SIZE = 4096;
const CACHE_LENGTH_LIMIT = 32_000;
const BIG_CACHE_SIZE = 1024;

let encoder: Tiktoken | null = null;
const textCounts = new Map<string, number>();
const bigCounts = new Map<string, number>();

function getEncoder(): Tiktoken {
  encoder ??= new Tiktoken(cl100kBase);
  return encoder;
}

function remember(cache: Map<string, number>, key: string, count: number, size: number): void {
  cache.set(key, count);
  if (cache.size > size) cache.delete(cache.keys().next().value!);
}

/** cl100k_base tokens of `text`, as the Python engine counts them (tiktoken). */
export function countText(text: string | null | undefined): number {
  if (!text) return 0;
  const cache = text.length <= CACHE_LENGTH_LIMIT ? textCounts : bigCounts;
  const key = cache === textCounts ? text : createHash("sha256").update(text, "utf8").digest("hex");
  const hit = cache.get(key);
  if (hit !== undefined) {
    cache.delete(key);
    cache.set(key, hit);
    return hit;
  }
  const count = getEncoder().encode(text, [], []).length;
  remember(cache, key, count, cache === textCounts ? TEXT_CACHE_SIZE : BIG_CACHE_SIZE);
  return count;
}

function messageText(message: BaseMessage): string {
  const content: unknown = message.content ?? "";
  if (Array.isArray(content)) {
    return content
      .map((part: unknown) =>
        part && typeof part === "object" && !Array.isArray(part)
          ? String(((part as Record<string, unknown>).text as string | undefined) ?? "")
          : pyStr(part),
      )
      .join("");
  }
  return pyStr(content);
}

/** Tokens of one message: content, tool calls and a small per-message overhead. */
export function messageTokens(message: BaseMessage): number {
  let n = countText(messageText(message)) + mediaTokens(message.content);
  if (isAI(message)) {
    for (const call of message.tool_calls ?? []) {
      const args = call.args && Object.keys(call.args).length ? call.args : {};
      n += countText(`${call.name || ""} ${pyRepr(args)}`);
    }
  }
  return n + PER_MESSAGE_OVERHEAD;
}

export function totalTokens(messages: Iterable<BaseMessage>): number {
  let total = 0;
  for (const message of messages) total += messageTokens(message);
  return total;
}

function isSafeCutPoint(messages: BaseMessage[], i: number): boolean {
  const message = messages[i]!;
  if (isHuman(message)) return true;
  if (isAI(message)) return i === 0 || isTool(messages[i - 1]);
  return false;
}

/** The index `i` such that `messages[:i]` should be dropped; 0 for no safe cut. */
export function findCutPoint(messages: BaseMessage[], options: { keepTokenBudget?: number } = {}): number {
  const keep = options.keepTokenBudget ?? KEEP_TOKEN_BUDGET;
  if (!messages.length) return 0;
  let tokens = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    tokens += messageTokens(messages[i]!);
    if (tokens >= keep && isSafeCutPoint(messages, i)) return i;
  }
  return 0;
}

/** Index of the user message opening the turn `cut` falls inside; null at a turn boundary. */
export function turnStart(messages: BaseMessage[], cut: number): number | null {
  if (cut <= 0 || isHuman(messages[cut])) return null;
  for (let i = cut - 1; i >= 0; i--) if (isHuman(messages[i])) return i;
  return null;
}

/** The messages from the last user message on (all of them when there is none). */
export function currentTurn(messages: readonly BaseMessage[]): BaseMessage[] {
  for (let i = messages.length - 1; i >= 0; i--) if (isHuman(messages[i])) return messages.slice(i);
  return [...messages];
}

/** `[shouldRun, cutIndex]`: over the threshold and a safe cut exists that drops something. */
export function shouldCompact(
  messages: BaseMessage[],
  options: { threshold?: number; keepTokenBudget?: number } = {},
): [boolean, number] {
  const total = totalTokens(messages);
  if (total <= (options.threshold ?? COMPACT_TOKEN_THRESHOLD)) return [false, 0];
  const cut = findCutPoint(messages, { keepTokenBudget: options.keepTokenBudget ?? KEEP_TOKEN_BUDGET });
  if (cut <= 0) {
    log.warn(
      `compact: window over threshold (${total} tokens, ${messages.length} messages) but no safe boundary ` +
        "leaves enough tokens in the tail; letting the window grow rather than corrupt a tool-call pair",
    );
    return [false, 0];
  }
  return [true, cut];
}
