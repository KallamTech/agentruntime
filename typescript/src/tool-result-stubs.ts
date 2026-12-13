// Trim large tool results the agent has already worked through, in the model's view only.

import type { BaseMessage, ToolMessage } from "@langchain/core/messages";

import type { CitationFormat } from "./citations.js";
import { copyMessage, isAI, isTool } from "./messages.js";
import { pyCollapse, pyLen, pyRepr, pySlice, pyThousands } from "./py.js";

const MIN_CHARS = 12_000;
const MIN_LATER_AI_TURNS = 2;
const PREVIEW_CHARS = 400;
const MAX_LISTED_HEADERS = 30;

function toolCallArgs(messages: readonly BaseMessage[], toolCallId: string | undefined): Record<string, unknown> {
  for (const message of messages) {
    if (!isAI(message)) continue;
    for (const call of message.tool_calls ?? []) {
      if (call.id === toolCallId) return { ...(call.args ?? {}) };
    }
  }
  return {};
}

/** Indexes of the tool results trimmed in the model's view (oldest first, each decision final). */
export function trimmedIndexes(
  messages: readonly BaseMessage[],
  trimmable: ReadonlySet<string>,
  fmt: CitationFormat,
): number[] {
  let laterAiTurns = 0;
  const candidates: number[] = [];
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index]!;
    if (isAI(message)) laterAiTurns += 1;
    else if (
      isTool(message) &&
      laterAiTurns >= MIN_LATER_AI_TURNS &&
      trimmable.has(message.name ?? "") &&
      typeof message.content === "string" &&
      pyLen(message.content) >= MIN_CHARS
    ) {
      candidates.push(index);
    }
  }
  const out: number[] = [];
  const trimmedHeaders = new Set<string>();
  for (const index of candidates.reverse()) {
    const headers = new Set(fmt.headersWithContent(messages[index]!.content as string));
    if ([...headers].some((h) => trimmedHeaders.has(h))) continue;
    out.push(index);
    for (const h of headers) trimmedHeaders.add(h);
  }
  return out;
}

/** Document/page headers of a result, in order, once each. */
export function headersIn(content: string, fmt: CitationFormat): string[] {
  return [...new Set(fmt.headers(content))];
}

function reference(message: ToolMessage, args: Record<string, unknown>, fmt: CitationFormat): string {
  const content = message.content as string;
  const call = `${message.name}(${Object.entries(args)
    .map(([k, v]) => `${k}=${pyRepr(v)}`)
    .join(", ")})`;
  const lines = [
    `[${message.name} result trimmed to save context: ${pyThousands(pyLen(content))} characters, shown in full ` +
      "earlier in this run and already used. Work from what you took from it.]",
  ];
  const headers = headersIn(content, fmt);
  if (headers.length) {
    const listed = headers.slice(0, MAX_LISTED_HEADERS).join(", ");
    const more = headers.length > MAX_LISTED_HEADERS ? ` and ${headers.length - MAX_LISTED_HEADERS} more` : "";
    lines.push(`It covered: ${listed}${more}.`);
  }
  lines.push(`It began: ${pyCollapse(pySlice(content, 0, PREVIEW_CHARS))}…`);
  lines.push(`If you need the exact content again, repeat the call: ${call}`);
  return lines.join("\n");
}

/** `messages` with consumed large tool results replaced by references. */
export function trimConsumedToolResults(
  messages: readonly BaseMessage[],
  trimmable: ReadonlySet<string>,
  fmt: CitationFormat,
): BaseMessage[] {
  const indexes = trimmedIndexes(messages, trimmable, fmt);
  const out = [...messages];
  for (const index of indexes) {
    const original = out[index] as ToolMessage;
    out[index] = copyMessage(original, {
      content: reference(original, toolCallArgs(messages, original.tool_call_id), fmt),
    });
  }
  return out;
}

/** Page headers the model can no longer see anywhere in its view. */
export function trimmedPageHeaders(
  messages: readonly BaseMessage[],
  trimmable: ReadonlySet<string>,
  fmt: CitationFormat,
): Set<string> {
  const trimmed = new Set(trimmedIndexes(messages, trimmable, fmt));
  const gone = new Set<string>();
  const visible = new Set<string>();
  messages.forEach((message, index) => {
    if (isTool(message) && typeof message.content === "string") {
      if (trimmed.has(index)) for (const h of headersIn(message.content, fmt)) gone.add(h);
      else for (const h of fmt.headersWithContent(message.content)) visible.add(h);
    }
  });
  return new Set([...gone].filter((h) => !visible.has(h)));
}

/** Of `labels`, those that appear in trimmed results and in no visible one. */
export function labelsOnlyInTrimmed(
  messages: readonly BaseMessage[],
  trimmable: ReadonlySet<string>,
  fmt: CitationFormat,
  labels: Set<string>,
): Set<string> {
  const trimmed = new Set(trimmedIndexes(messages, trimmable, fmt));
  if (!trimmed.size || !labels.size) return new Set();
  const gone: string[] = [];
  const visible: string[] = [];
  messages.forEach((message, index) => {
    if (isTool(message) && typeof message.content === "string") {
      (trimmed.has(index) ? gone : visible).push(message.content);
    }
  });
  return labelsGone(labels, gone, visible);
}

export function labelsGone(labels: Iterable<string>, gone: string[], visible: string[]): Set<string> {
  const goneText = gone.join("\n");
  const visibleText = visible.join("\n");
  return new Set([...labels].filter((label) => goneText.includes(label) && !visibleText.includes(label)));
}
