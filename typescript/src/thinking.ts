// The provider's reasoning text ("thinking"), streamed as `thinking` events and not stored.

import type { BaseMessage } from "@langchain/core/messages";

import { copyMessage } from "./messages.js";

/** Where OpenAI-compatible adapters keep the `reasoning_content` deltas. */
export const THINKING_KEY = "reasoning_content";

function blockText(block: Record<string, unknown>): string {
  const kind = block.type;
  if (kind === "thinking") return String(block.thinking || "");
  if (kind === "reasoning") {
    const summary = block.summary;
    if (Array.isArray(summary)) {
      return summary
        .filter((s) => s && typeof s === "object")
        .map((s) => String((s as Record<string, unknown>).text || ""))
        .join("");
    }
    return String(block.reasoning || block.text || "");
  }
  if (kind === "reasoning_content") {
    const inner = block.reasoning_content;
    return inner && typeof inner === "object" ? String((inner as Record<string, unknown>).text || "") : "";
  }
  return "";
}

/** The thinking text a message or chunk carries; empty when none. */
export function thinkingOf(message: BaseMessage | undefined | null): string {
  if (!message) return "";
  const extra = (message.additional_kwargs ?? {}) as Record<string, unknown>;
  const text = extra[THINKING_KEY];
  const parts = typeof text === "string" ? [text] : [];
  const content: unknown = message.content;
  if (Array.isArray(content)) {
    for (const block of content) {
      if (block && typeof block === "object") parts.push(blockText(block as Record<string, unknown>));
    }
  }
  return parts.join("");
}

/** `message` without the streamed thinking; thinking blocks a provider needs back stay. */
export function withoutThinking<T extends BaseMessage>(message: T): T {
  const extra = message.additional_kwargs as Record<string, unknown> | undefined;
  if (!extra || !(THINKING_KEY in extra)) return message;
  const kept = Object.fromEntries(Object.entries(extra).filter(([k]) => k !== THINKING_KEY));
  return copyMessage(message, { additional_kwargs: kept }) as T;
}
