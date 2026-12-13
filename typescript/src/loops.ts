// Loop rules: a warning when a tool is called again and again with one item at a time (SPEC §7).

import type { PromptProvider } from "./host.js";
import { log } from "./log.js";

export interface NarrowCallRuleFields {
  tool: string;
  arg: string;
  text: string;
  window?: number;
  minCalls?: number;
  minNarrow?: number;
  narrowLen?: number;
}

/** Fires when the last `window` calls hold `minCalls` of `tool`, `minNarrow` of them passing `arg` as a list of 1 to `narrowLen` items. */
export class NarrowCallRule {
  readonly tool: string;
  readonly arg: string;
  readonly text: string;
  readonly window: number;
  readonly minCalls: number;
  readonly minNarrow: number;
  readonly narrowLen: number;

  constructor(fields: NarrowCallRuleFields) {
    this.tool = fields.tool;
    this.arg = fields.arg;
    this.text = fields.text;
    this.window = fields.window ?? 10;
    this.minCalls = fields.minCalls ?? 5;
    this.minNarrow = fields.minNarrow ?? 4;
    this.narrowLen = fields.narrowLen ?? 1;
    Object.freeze(this);
  }

  check(toolCalls: readonly Record<string, unknown>[]): string | null {
    if (toolCalls.length < this.window) return null;
    const calls = toolCalls.slice(-this.window).filter((tc) => tc.name === this.tool);
    if (calls.length < this.minCalls) return null;
    let narrow = 0;
    for (const call of calls) {
      const value = ((call.args as Record<string, unknown> | undefined) ?? {})[this.arg];
      if (Array.isArray(value) && value.length > 0 && value.length <= this.narrowLen) narrow++;
    }
    if (narrow < this.minNarrow) return null;
    log.warn(`loop rule: ${narrow}/${calls.length} narrow calls of ${this.tool}(${this.arg})`);
    return this.text;
  }
}

/** The rules that fire, then the host's own `loopWarning` when it has one. */
export function loopWarning(
  rules: readonly NarrowCallRule[],
  prompts: PromptProvider,
  toolCalls: Record<string, unknown>[],
): string {
  const parts = rules.map((rule) => rule.check(toolCalls)).filter((text): text is string => !!text);
  const own = prompts.loopWarning?.(toolCalls);
  if (own) parts.push(own);
  return parts.join("\n\n");
}
