// Exact repeats of a tool call within a turn, answered with a note instead of running again.

import type { BaseMessage, ToolMessage } from "@langchain/core/messages";

import { isAI, isHuman, isTool } from "./messages.js";
import { pyJsonDumps, pyStr } from "./py.js";

/** How the executor words a tool that raised. */
export const FAILED = "Error executing ";

export function callKey(name: string, args: unknown): string {
  return name + pyJsonDumps(args ?? null, { sortKeys: true });
}

/** This turn's finished calls, by name and arguments. */
export class TurnCalls {
  first = new Map<string, string>();
  repeats = new Map<string, number>();

  /** Calls since the turn's user message whose result the model can still see. */
  static of(messages: readonly BaseMessage[], hidden: Set<string>): TurnCalls {
    let start = 0;
    messages.forEach((m, i) => {
      if (isHuman(m)) start = i;
    });
    const answered = new Map<string, ToolMessage>();
    for (const m of messages.slice(start)) if (isTool(m)) answered.set(m.tool_call_id, m);
    const usable = new Set<string>();
    for (const [id, m] of answered) {
      if (!pyStr(m.content).startsWith(FAILED) && !hidden.has(id)) usable.add(id);
    }
    const turn = new TurnCalls();
    for (const message of messages.slice(start)) {
      if (!isAI(message)) continue;
      for (const call of message.tool_calls ?? []) {
        if (!call.id || !answered.has(call.id)) continue;
        const key = callKey(call.name, call.args);
        if (usable.has(call.id) && !turn.first.has(key)) turn.first.set(key, call.id);
        else if (turn.first.has(key)) turn.repeats.set(key, (turn.repeats.get(key) ?? 0) + 1);
      }
    }
    return turn;
  }

  earlier(name: string, args: unknown): string | undefined {
    return this.first.get(callKey(name, args));
  }

  /** The reply to a repeat, counting it. */
  note(name: string, args: unknown): string {
    const key = callKey(name, args);
    const times = (this.repeats.get(key) ?? 0) + 1;
    this.repeats.set(key, times);
    const earlier = this.first.get(key)!;
    if (times === 1) {
      return `Same call as earlier in this turn (${earlier}); its result is above and unchanged. Use it instead of calling again.`;
    }
    return (
      `You have repeated this exact \`${name}\` call ${times} times in this turn; the result ` +
      `is above (${earlier}). Do not call it again: continue with other work or write the answer.`
    );
  }

  add(name: string, args: unknown, toolCallId: string): void {
    const key = callKey(name, args);
    if (!this.first.has(key)) this.first.set(key, toolCallId);
  }
}
