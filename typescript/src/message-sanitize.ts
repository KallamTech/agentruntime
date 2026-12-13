import { type BaseMessage, ToolMessage } from "@langchain/core/messages";

import { isAI, isTool } from "./messages.js";

/** The result an abandoned pause gets. */
export const ABANDONED_HITL_PLACEHOLDER =
  "<the user did not respond to this prompt; the interrupt was abandoned " +
  "(session ended, tab closed, or user moved on). Treat as cancelled and " +
  "continue with whatever comes next in the conversation>";

/** The result any other call that never finished gets. */
export const INTERRUPTED_PLACEHOLDER =
  "<tool call was interrupted before a result was produced (server restart, " +
  "run cancel, or upstream failure); treat as no output and continue>";

/** Closes a turn a new message found unfinished. */
export const CUT_OFF_NOTE =
  "<this answer was cut off before it finished. Answer the user's next message; " +
  "carry on with the earlier request only if they ask>";

/** Closes an unfinished turn when what comes next is a delivery (SPEC §6.2), not the user. */
export const CUT_OFF_DELIVERY_NOTE =
  "<this answer was cut off before it finished. What follows is a result that arrived " +
  "for this conversation, not a new request; carry on with the earlier request only if " +
  "the user asks>";

export const PAUSING_TOOLS: ReadonlySet<string> = new Set(["ask_user"]);

export function placeholderFor(toolName: string, pausingTools: ReadonlySet<string> = PAUSING_TOOLS): string {
  return pausingTools.has(toolName) ? ABANDONED_HITL_PLACEHOLDER : INTERRUPTED_PLACEHOLDER;
}

export interface AnyToolCall {
  id?: string | undefined;
  name?: string | undefined;
  args?: unknown;
}

/** Every call the provider will see on this message, parsed or not. */
export function toolCallsOf(message: BaseMessage | undefined | null): AnyToolCall[] {
  if (!isAI(message)) return [];
  return [...(message.tool_calls ?? []), ...(message.invalid_tool_calls ?? [])];
}

/**
 * A copy of `messages` where every tool call is followed by a result: a missing one gets a
 * placeholder right after the results that are there. `liveInterruptIds` are left alone.
 */
export function sanitizeToolPairs(
  messages: BaseMessage[],
  options: { liveInterruptIds?: Iterable<string>; pausingTools?: ReadonlySet<string> } = {},
): BaseMessage[] {
  if (!messages.length) return messages;
  const live = new Set([...(options.liveInterruptIds ?? [])].map(String));
  const pausing = options.pausingTools ?? PAUSING_TOOLS;
  const out: BaseMessage[] = [];
  let i = 0;
  const n = messages.length;
  while (i < n) {
    const message = messages[i]!;
    out.push(message);
    const calls = toolCallsOf(message);
    if (calls.length) {
      const expected = calls.filter((c) => c.id).map((c) => String(c.id));
      const seen = new Set<string>();
      let j = i + 1;
      while (j < n && isTool(messages[j])) {
        out.push(messages[j]!);
        const id = (messages[j] as ToolMessage).tool_call_id;
        if (id) seen.add(String(id));
        j++;
      }
      for (const id of expected) {
        if (seen.has(id) || live.has(id)) continue;
        const name = String(calls.find((c) => c.id === id)?.name || "unknown");
        out.push(new ToolMessage({ content: placeholderFor(name, pausing), name, tool_call_id: id, status: "error" }));
      }
      i = j;
      continue;
    }
    i++;
  }
  return out;
}
