// A minimal LangChain chat model on an OpenAI-compatible chat completions API (Azure OpenAI by
// default) that records the same timings as ollama.ts, so a cloud model runs the same scenarios.

import { readFileSync } from "node:fs";

import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { BaseChatModel, type BaseChatModelCallOptions } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, type BaseMessage } from "@langchain/core/messages";
import { ChatGenerationChunk, type ChatResult } from "@langchain/core/outputs";
import type { Runnable } from "@langchain/core/runnables";
import { convertToOpenAITool } from "@langchain/core/utils/function_calling";

import { type CallRecord, recorder } from "./ollama.js";

export const API_MODEL = process.env.AGENTRUNTIME_API_MODEL ?? "gpt-6-luna";
const API_BASE = process.env.AGENTRUNTIME_API_BASE ?? "https://kallamai.openai.azure.com";
const API_VERSION = process.env.AGENTRUNTIME_API_VERSION ?? "2025-03-01-preview";

let key: string | undefined;
function apiKey(): string {
  const file = process.env.AGENTRUNTIME_API_KEY_FILE;
  if (!process.env.AGENTRUNTIME_API_KEY && !file)
    throw new Error("set AGENTRUNTIME_API_KEY or AGENTRUNTIME_API_KEY_FILE");
  key ??= (process.env.AGENTRUNTIME_API_KEY ?? readFileSync(file!, "utf8")).trim();
  return key;
}

const url = () => `${API_BASE}/openai/deployments/${API_MODEL}/chat/completions?api-version=${API_VERSION}`;

interface CallOptions extends BaseChatModelCallOptions {
  tools?: Record<string, unknown>[];
}

function text(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((p) => p && typeof p === "object" && (p as { type?: string }).type === "text")
    .map((p) => String((p as { text?: unknown }).text ?? ""))
    .join("");
}

export function toOpenAI(messages: BaseMessage[]): Record<string, unknown>[] {
  return messages.map((m) => {
    const type = m._getType();
    if (type === "system") return { role: "system", content: text(m.content) };
    if (type === "human") return { role: "user", content: text(m.content) };
    if (type === "tool") {
      return { role: "tool", content: text(m.content), tool_call_id: (m as { tool_call_id?: string }).tool_call_id };
    }
    if (type === "ai") {
      const calls = (m as AIMessage).tool_calls ?? [];
      const out: Record<string, unknown> = { role: "assistant", content: text(m.content) || null };
      if (calls.length)
        out.tool_calls = calls.map((c) => ({
          id: c.id,
          type: "function",
          function: { name: c.name, arguments: JSON.stringify(c.args ?? {}) },
        }));
      return out;
    }
    return { role: "user", content: text(m.content) };
  });
}

function newRecord(label: string, tools: number, messages: number, think: boolean): CallRecord {
  return {
    label,
    start: recorder.now(),
    firstByte: null,
    firstThinking: null,
    firstText: null,
    toolCallsAt: null,
    end: 0,
    promptTokens: 0,
    cachedTokens: 0,
    promptMs: 0,
    evalTokens: 0,
    evalMs: 0,
    loadMs: 0,
    inflight: recorder.inflight,
    tools,
    messages,
    think,
  };
}

interface Usage {
  prompt_tokens?: number;
  completion_tokens?: number;
  prompt_tokens_details?: { cached_tokens?: number };
}

/** The API has no queue to measure: time to the first byte counts as prefill, the rest as decode. */
function finish(rec: CallRecord, usage: Usage | undefined): void {
  rec.end = recorder.now();
  rec.promptTokens = usage?.prompt_tokens ?? 0;
  rec.cachedTokens = usage?.prompt_tokens_details?.cached_tokens ?? 0;
  rec.evalTokens = usage?.completion_tokens ?? 0;
  const first = rec.firstByte ?? rec.end;
  rec.promptMs = first - rec.start;
  rec.evalMs = rec.end - first;
}

/** Send the prefix once with a one-token reply, so the provider's prompt cache holds it. */
export async function prewarmApi(messages: BaseMessage[], tools: Record<string, unknown>[]): Promise<void> {
  const rec = newRecord("prewarm", tools.length, messages.length, false);
  recorder.inflight += 1;
  recorder.calls.push(rec);
  let usage: Usage | undefined;
  try {
    const body: Record<string, unknown> = {
      messages: toOpenAI(messages),
      max_completion_tokens: 16,
      reasoning_effort: "none",
    };
    if (tools.length) body.tools = tools;
    const response = await fetch(url(), {
      method: "POST",
      headers: { "content-type": "application/json", "api-key": apiKey() },
      body: JSON.stringify(body),
    });
    rec.firstByte = recorder.now();
    usage = ((await response.json()) as { usage?: Usage }).usage;
  } finally {
    finish(rec, usage);
    recorder.inflight -= 1;
  }
}

interface ToolCallDelta {
  index?: number;
  id?: string;
  function?: { name?: string; arguments?: string };
}

interface StreamChunk {
  error?: { message?: string };
  choices?: { delta?: { content?: string | null; tool_calls?: ToolCallDelta[] } }[];
  usage?: Usage | null;
}

export interface ApiChatFields {
  label: string;
  effort: string;
}

export class ApiChat extends BaseChatModel<CallOptions, AIMessageChunk> {
  readonly label: string;
  readonly effort: string;

  constructor(fields: ApiChatFields) {
    super({});
    this.label = fields.label;
    this.effort = fields.effort;
  }

  _llmType(): string {
    return "api-live";
  }

  override bindTools(tools: unknown[], kwargs?: { tool_choice?: unknown }): Runnable {
    const defs = tools.map((t) => {
      const d = t as { type?: string; function?: unknown };
      return (d.type === "function" && d.function ? d : convertToOpenAITool(t as never)) as Record<string, unknown>;
    });
    return this.withConfig({ tools: defs, tool_choice: kwargs?.tool_choice } as unknown as Partial<CallOptions>);
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    const tools = (options.tool_choice as unknown) === "none" ? [] : (options.tools ?? []);
    const body: Record<string, unknown> = {
      messages: toOpenAI(messages),
      stream: true,
      stream_options: { include_usage: true },
      // chat completions refuses function tools with any other effort; thinking needs /v1/responses
      reasoning_effort: "none",
      seed: recorder.seed,
    };
    if (tools.length) body.tools = tools;
    const rec = newRecord(this.label, tools.length, messages.length, this.effort === "thinking");
    recorder.inflight += 1;
    recorder.calls.push(rec);
    let usage: Usage | undefined;
    try {
      const response = await fetch(url(), {
        method: "POST",
        headers: { "content-type": "application/json", "api-key": apiKey() },
        body: JSON.stringify(body),
        signal: options.signal,
      });
      if (!response.ok || !response.body) throw new Error(`api ${response.status}: ${await response.text()}`);
      const decoder = new TextDecoder();
      let buffer = "";
      for await (const part of response.body as unknown as AsyncIterable<Uint8Array>) {
        rec.firstByte ??= recorder.now();
        buffer += decoder.decode(part, { stream: true });
        let nl: number;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          const j = JSON.parse(data) as StreamChunk;
          if (j.error) throw new Error(`api: ${j.error.message}`);
          if (j.usage) usage = j.usage;
          const delta = j.choices?.[0]?.delta;
          if (!delta) continue;
          if (delta.content) {
            rec.firstText ??= recorder.now();
            const chunk = new ChatGenerationChunk({
              text: delta.content,
              message: new AIMessageChunk({ content: delta.content }),
            });
            yield chunk;
            await runManager?.handleLLMNewToken(delta.content, undefined, undefined, undefined, undefined, { chunk });
          }
          if (delta.tool_calls?.length) {
            rec.toolCallsAt ??= recorder.now();
            yield new ChatGenerationChunk({
              text: "",
              message: new AIMessageChunk({
                content: "",
                tool_call_chunks: delta.tool_calls.map((c) => ({
                  name: c.function?.name,
                  args: c.function?.arguments,
                  id: c.id,
                  index: c.index,
                  type: "tool_call_chunk" as const,
                })),
              }),
            });
          }
        }
      }
      yield new ChatGenerationChunk({
        text: "",
        message: new AIMessageChunk({
          content: "",
          usage_metadata: {
            input_tokens: usage?.prompt_tokens ?? 0,
            output_tokens: usage?.completion_tokens ?? 0,
            total_tokens: (usage?.prompt_tokens ?? 0) + (usage?.completion_tokens ?? 0),
          },
          response_metadata: { model_name: API_MODEL },
        }),
      });
    } catch (error) {
      rec.error = String(error);
      throw error;
    } finally {
      finish(rec, usage);
      recorder.inflight -= 1;
    }
  }

  async _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    let final: ChatGenerationChunk | undefined;
    for await (const chunk of this._streamResponseChunks(messages, options, runManager)) {
      final = final ? final.concat(chunk) : chunk;
    }
    const message = (final?.message as AIMessageChunk | undefined) ?? new AIMessageChunk({ content: "" });
    const ai = new AIMessage({
      content: message.content,
      tool_calls: message.tool_calls,
      additional_kwargs: message.additional_kwargs,
      usage_metadata: message.usage_metadata,
      response_metadata: message.response_metadata,
    });
    return { generations: [{ message: ai, text: typeof ai.content === "string" ? ai.content : "" }] };
  }
}
