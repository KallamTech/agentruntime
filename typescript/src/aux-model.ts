// One cheap model call through the host's own model provider (SPEC §2). Not `aux.ts`: AUX is a
// reserved file name on Windows.

import { HumanMessage, SystemMessage } from "@langchain/core/messages";

import { abortable, scope } from "./engine-context.js";
import type { ModelProvider } from "./host.js";
import { pyStrip } from "./py.js";
import { reportUsage } from "./task.js";

export interface AuxModelFields {
  models: ModelProvider;
  modelId: string;
  effort?: string;
  /** A limit for each call; none (the default): the host's model client decides when a call stalled. */
  timeoutSeconds?: number | null;
}

/** A model of `models` for one-shot side calls: digests, summaries, memories, titles. */
export class AuxModel {
  readonly models: ModelProvider;
  readonly modelId: string;
  readonly effort: string;
  readonly timeoutSeconds: number | null;

  constructor(fields: AuxModelFields) {
    this.models = fields.models;
    this.modelId = fields.modelId;
    this.effort = fields.effort ?? "fast";
    this.timeoutSeconds = fields.timeoutSeconds ?? null;
    Object.freeze(this);
  }
}

/** The text of a message's content: the string, or its text parts joined. */
export function messageText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter(
      (part) =>
        part &&
        typeof part === "object" &&
        (part as Record<string, unknown>).type === "text" &&
        typeof (part as Record<string, unknown>).text === "string",
    )
    .map((part) => (part as Record<string, unknown>).text as string)
    .join("");
}

/** One call with `system` and `user` (text, or text and image parts), no tools; reports a `usage` event tagged `task`. */
export async function complete(
  aux: AuxModel,
  system: string,
  user: string | Record<string, unknown>[],
  /** `timeoutSeconds`: this call's own limit instead of the model's; null: none, only the run's stop. */
  options: { task: string; timeoutSeconds?: number | null },
): Promise<string> {
  const model = aux.models.chatModel(aux.modelId, aux.effort);
  const parent = scope().signal;
  const seconds = options.timeoutSeconds === undefined ? aux.timeoutSeconds : options.timeoutSeconds;
  const timeout = seconds === null ? null : AbortSignal.timeout(seconds * 1000);
  const signal =
    parent && timeout ? AbortSignal.any([parent, timeout]) : (timeout ?? parent ?? new AbortController().signal);
  const call = (s: AbortSignal) =>
    abortable(
      model.invoke([new SystemMessage(system), new HumanMessage({ content: user as never })], { signal: s }),
      s,
    );
  const { gate, inJob } = scope();
  const response = !gate
    ? await call(signal)
    : inJob
      ? await gate.asBackground(call, signal)
      : await gate.asForeground(() => call(signal));
  reportUsage(response, options.task, aux.modelId);
  return pyStrip(messageText(response.content));
}
