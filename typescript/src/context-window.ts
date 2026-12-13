// What fills the context window of a model call, in tokens per part (the `context_window` event).

import { type BaseMessage, SystemMessage } from "@langchain/core/messages";
import { convertToOpenAITool } from "@langchain/core/utils/function_calling";

import { CitationFormat } from "./citations.js";
import { countText, messageTokens } from "./compaction.js";
import type { EngineTool } from "./host.js";
import { mediaParts, mediaTokens } from "./media.js";
import { PAUSING_TOOLS, sanitizeToolPairs } from "./message-sanitize.js";
import { isAI, isHuman, isSystem, isTool } from "./messages.js";
import { pyRepr } from "./py.js";
import { perRun } from "./runtime.js";
import { trimConsumedToolResults } from "./tool-result-stubs.js";

export interface ToolDefinition {
  type: "function";
  function: { name: string; description?: string; parameters?: unknown };
}

function toolNames(messages: readonly BaseMessage[]): Map<string, string> {
  const names = new Map<string, string>();
  for (const message of messages) {
    if (!isAI(message)) continue;
    for (const call of message.tool_calls ?? []) if (call.id) names.set(call.id, call.name || "?");
  }
  return names;
}

function toolName(message: BaseMessage, names: Map<string, string>): string {
  return message.name || names.get((message as { tool_call_id?: string }).tool_call_id ?? "") || "?";
}

type Schema = Record<string, unknown>;

const SCHEMA_LISTS = new Set(["anyOf", "oneOf", "allOf", "prefixItems"]);
const SCHEMA_MAPS = new Set(["$defs", "definitions"]);
const SCHEMAS = new Set(["items", "additionalProperties", "not"]);

function isSchema(value: unknown): value is Schema {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNull(value: unknown): boolean {
  return isSchema(value) && Object.keys(value).length === 1 && value.type === "null";
}

/** A tool's parameter schema without what tells the model nothing (SPEC §4). */
export function cleanSchema(schema: unknown): unknown {
  return clean(schema, false);
}

function clean(schema: unknown, optional: boolean): unknown {
  if (!isSchema(schema)) return schema;
  let out: Schema = {};
  for (const [key, raw] of Object.entries(schema)) {
    if (((key === "title" || key === "$schema") && typeof raw === "string") || (key === "default" && raw === null))
      continue;
    let value = raw;
    if (key === "properties" && isSchema(raw)) {
      const required = new Set(Array.isArray(schema.required) ? (schema.required as unknown[]) : []);
      value = Object.fromEntries(Object.entries(raw).map(([name, sub]) => [name, clean(sub, !required.has(name))]));
    } else if (SCHEMAS.has(key) && isSchema(raw)) {
      value = clean(raw, false);
    } else if ((SCHEMA_LISTS.has(key) || key === "items") && Array.isArray(raw)) {
      value = raw.map((sub) => clean(sub, false));
    } else if (SCHEMA_MAPS.has(key) && isSchema(raw)) {
      value = Object.fromEntries(Object.entries(raw).map(([name, sub]) => [name, clean(sub, false)]));
    }
    out[key] = value;
  }
  if (!optional) return out;
  const types = out.type;
  if (Array.isArray(types) && types.includes("null") && types.length > 1) {
    const kept = types.filter((t) => t !== "null");
    out.type = kept.length === 1 ? kept[0] : kept;
  }
  const alternatives = out.anyOf;
  if (Array.isArray(alternatives) && alternatives.some(isNull) && alternatives.length > 1) {
    const kept = alternatives.filter((a) => !isNull(a));
    if (kept.length === 1 && isSchema(kept[0])) {
      const rest = Object.fromEntries(Object.entries(out).filter(([k]) => k !== "anyOf"));
      out = { ...kept[0], ...rest };
    } else {
      out.anyOf = kept;
    }
  }
  return out;
}

/**
 * The tool as an OpenAI function definition with its parameters cleaned (`cleanSchema`), once per
 * tool object in a run; null when it can't convert.
 */
export function toolDefinition(tool: EngineTool): ToolDefinition | null {
  const cache = perRun("tool_definitions", () => new WeakMap<object, ToolDefinition | null>());
  if (cache.has(tool)) return cache.get(tool)!;
  let definition: ToolDefinition | null;
  try {
    definition = convertToOpenAITool(tool) as ToolDefinition;
  } catch {
    definition = null;
  }
  if (definition && isSchema(definition.function?.parameters)) {
    definition = {
      ...definition,
      function: { ...definition.function, parameters: cleanSchema(definition.function.parameters) },
    };
  }
  cache.set(tool, definition);
  return definition;
}

/** Tokens of each bound tool's definition, by tool name. */
export function schemaTokens(tools: readonly EngineTool[]): Map<string, number> {
  const out = new Map<string, number>();
  for (const tool of tools) {
    const definition = toolDefinition(tool);
    if (definition) out.set(definition.function.name, countText(JSON.stringify(definition.function)));
  }
  return out;
}

function topN(counts: Map<string, number>, n?: number): Record<string, number> {
  const sorted = [...counts].sort((a, b) => b[1] - a[1]);
  return Object.fromEntries(n === undefined ? sorted : sorted.slice(0, n));
}

/** Token breakdown of one model call. */
export function breakdown(
  modelMessages: readonly BaseMessage[],
  options: {
    noteParts?: [string, string][];
    untrimmed?: readonly BaseMessage[] | null;
    tools?: readonly EngineTool[];
  } = {},
): Record<string, unknown> {
  const names = toolNames(modelMessages);
  const messages = [...modelMessages];
  let systemPrompt = 0;
  let note: Record<string, number> = {};
  let user = 0;
  let assistantText = 0;
  let toolCallTokens = 0;
  const toolResults = new Map<string, number>();
  let images = 0;
  let media = 0;
  const largest: { tool: string; tokens: number }[] = [];
  if (messages.length && isSystem(messages[0])) systemPrompt = messageTokens(messages.shift()!);
  const noteParts = options.noteParts ?? [];
  if (noteParts.length && messages.length && isSystem(messages[messages.length - 1])) {
    messages.pop();
    note = Object.fromEntries(noteParts.map(([label, text]) => [label, countText(text.trim())]));
  }
  for (const message of messages) {
    const imageTokens = mediaTokens(message.content);
    const tokens = messageTokens(message) - imageTokens;
    images += imageTokens;
    media += mediaParts(message.content).length;
    if (isTool(message)) {
      const name = toolName(message, names);
      toolResults.set(name, (toolResults.get(name) ?? 0) + tokens);
      largest.push({ tool: name, tokens });
    } else if (isAI(message)) {
      const calls = (message.tool_calls ?? []).reduce(
        (sum, c) => sum + countText(`${c.name || ""} ${pyRepr(c.args ?? {})}`),
        0,
      );
      toolCallTokens += calls;
      assistantText += tokens - calls;
    } else if (isHuman(message)) {
      user += tokens;
    } else {
      note.other_system = (note.other_system ?? 0) + tokens;
    }
  }
  const schemas = schemaTokens(options.tools ?? []);
  const toolSchemas = [...schemas.values()].reduce((a, b) => a + b, 0);
  const trimmed = new Map<string, number>();
  if (options.untrimmed) {
    const sent = new Map(modelMessages.filter((m) => isTool(m) && m.id).map((m) => [m.id!, m]));
    const untrimmedNames = toolNames(options.untrimmed);
    for (const original of options.untrimmed) {
      if (!isTool(original) || !original.id || !sent.has(original.id)) continue;
      const saved = messageTokens(original) - messageTokens(sent.get(original.id)!);
      if (saved > 0) {
        const name = toolName(original, untrimmedNames);
        trimmed.set(name, (trimmed.get(name) ?? 0) + saved);
      }
    }
  }
  const results = topN(toolResults);
  const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
  return {
    estimated_tokens:
      systemPrompt + sum(note) + user + assistantText + toolCallTokens + sum(results) + toolSchemas + images,
    messages: modelMessages.length,
    parts: {
      system_prompt: systemPrompt,
      note,
      user,
      assistant_text: assistantText,
      tool_calls: toolCallTokens,
      tool_results: results,
      tool_schemas: toolSchemas,
      images,
    },
    media_blocks: media,
    trimmed_saved: topN(trimmed),
    largest_tool_results: largest.sort((a, b) => b.tokens - a.tokens).slice(0, 5),
    largest_tool_schemas: topN(schemas, 5),
  };
}

/** `input` / `cached` / `output` / `reasoning` tokens the provider reported. */
export function providerUsage(response: BaseMessage): Record<string, number> {
  const usage = (response as { usage_metadata?: Record<string, unknown> }).usage_metadata;
  if (!usage || !Object.keys(usage).length) return {};
  const detailsIn = (usage.input_token_details as Record<string, number> | undefined) ?? {};
  const detailsOut = (usage.output_token_details as Record<string, number> | undefined) ?? {};
  return {
    input: Number(usage.input_tokens ?? 0),
    cached: Number(detailsIn.cache_read ?? 0),
    output: Number(usage.output_tokens ?? 0),
    reasoning: Number(detailsOut.reasoning ?? 0),
  };
}

/** Add the provider's counts, and how far its `input` is from the estimate. */
export function withProviderUsage(window: Record<string, unknown>, response: BaseMessage): Record<string, unknown> {
  const usage: Record<string, number> = providerUsage(response);
  if (Object.keys(usage).length) usage.unexplained = usage.input! - (window.estimated_tokens as number);
  window.provider = usage;
  return window;
}

/** The window of every model call a saved thread made, rebuilt from its state. */
export function forThread(
  values: Record<string, unknown>,
  options: {
    trimmable?: ReadonlySet<string>;
    fmt?: CitationFormat;
    pausingTools?: ReadonlySet<string>;
    tools?: readonly EngineTool[];
  } = {},
): Record<string, unknown>[] {
  const messages = (values.messages as BaseMessage[] | undefined) ?? [];
  const system = (values.system_prompt_stable as string | undefined) || "";
  const memory = (values.memory_context_stable as string | undefined) || "";
  const fmt = options.fmt ?? new CitationFormat();
  const pausing = options.pausingTools ?? PAUSING_TOOLS;
  const windows: Record<string, unknown>[] = [];
  messages.forEach((message, index) => {
    if (!isAI(message)) return;
    const history = sanitizeToolPairs(messages.slice(0, index), { pausingTools: pausing });
    const untrimmed = system ? [new SystemMessage(system), ...history] : history;
    let sent = trimConsumedToolResults(untrimmed, options.trimmable ?? new Set(), fmt);
    const note: [string, string][] = memory ? [["memory", memory]] : [];
    if (note.length) sent = [...sent, new SystemMessage(memory.trim())];
    const window = breakdown(sent, { noteParts: note, untrimmed, tools: options.tools ?? [] });
    window.call = windows.length + 1;
    windows.push(withProviderUsage(window, message));
  });
  return windows;
}
