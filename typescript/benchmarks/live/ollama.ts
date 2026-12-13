// A minimal LangChain chat model on Ollama's /api/chat that records Ollama's own timings per call.

import { performance } from "node:perf_hooks";

import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { BaseChatModel, type BaseChatModelCallOptions } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, type BaseMessage } from "@langchain/core/messages";
import { ChatGenerationChunk, type ChatResult } from "@langchain/core/outputs";
import type { Runnable } from "@langchain/core/runnables";
import { convertToOpenAITool } from "@langchain/core/utils/function_calling";

export const OLLAMA = process.env.OLLAMA_URL ?? "http://localhost:11434";

export interface CallRecord {
  label: string;
  /** ms since the recorder's epoch */
  start: number;
  firstByte: number | null;
  firstThinking: number | null;
  firstText: number | null;
  toolCallsAt: number | null;
  end: number;
  promptTokens: number;
  cachedTokens: number;
  promptMs: number;
  evalTokens: number;
  evalMs: number;
  loadMs: number;
  /** calls of this recorder already running when this one started */
  inflight: number;
  tools: number;
  messages: number;
  think: boolean;
  error?: string;
}

/** Collects every model call; `epoch` is reset per measured turn by the harness. */
export class Recorder {
  epoch = performance.now();
  seed = 7;
  calls: CallRecord[] = [];
  inflight = 0;

  now(): number {
    return performance.now() - this.epoch;
  }

  reset(): void {
    this.epoch = performance.now();
    this.calls = [];
  }
}

export const recorder = new Recorder();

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

export function toOllama(messages: BaseMessage[]): Record<string, unknown>[] {
  return messages.map((m) => {
    const type = m._getType();
    if (type === "system") return { role: "system", content: text(m.content) };
    if (type === "human") return { role: "user", content: text(m.content) };
    if (type === "tool") {
      return { role: "tool", content: text(m.content), tool_name: (m as { name?: string }).name ?? "" };
    }
    if (type === "ai") {
      const calls = (m as AIMessage).tool_calls ?? [];
      const out: Record<string, unknown> = { role: "assistant", content: text(m.content) };
      if (calls.length) out.tool_calls = calls.map((c) => ({ function: { name: c.name, arguments: c.args } }));
      return out;
    }
    return { role: "user", content: text(m.content) };
  });
}

/** Have Ollama read `messages` and `tools` into its prompt cache, writing one token. */
export async function prewarmOllama(
  model: string,
  messages: BaseMessage[],
  tools: Record<string, unknown>[],
): Promise<void> {
  const rec: CallRecord = {
    label: "prewarm",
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
    tools: tools.length,
    messages: messages.length,
    think: false,
  };
  recorder.inflight += 1;
  recorder.calls.push(rec);
  try {
    const body: Record<string, unknown> = {
      model,
      messages: toOllama(messages),
      stream: false,
      think: false,
      options: { num_predict: 1 },
    };
    if (tools.length) body.tools = tools;
    const response = await fetch(`${OLLAMA}/api/chat`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = (await response.json()) as Record<string, number>;
    rec.promptTokens = j.prompt_eval_count ?? 0;
    rec.cachedTokens = j.prompt_eval_cached_count ?? 0;
    rec.promptMs = (j.prompt_eval_duration ?? 0) / 1e6;
  } finally {
    rec.end = recorder.now();
    recorder.inflight -= 1;
  }
}

interface OllamaToolCall {
  function?: { name?: string; arguments?: Record<string, unknown> };
}

interface OllamaLine {
  error?: string;
  done?: boolean;
  message?: { content?: string; thinking?: string; tool_calls?: OllamaToolCall[] };
  prompt_eval_count?: number;
  prompt_eval_cached_count?: number;
  prompt_eval_duration?: number;
  eval_count?: number;
  eval_duration?: number;
  load_duration?: number;
}

export interface OllamaChatFields {
  model: string;
  label: string;
  think: boolean;
  options?: Record<string, unknown>;
}

export class OllamaChat extends BaseChatModel<CallOptions, AIMessageChunk> {
  readonly model: string;
  readonly label: string;
  readonly think: boolean;
  readonly ollamaOptions: Record<string, unknown>;

  constructor(fields: OllamaChatFields) {
    super({});
    this.model = fields.model;
    this.label = fields.label;
    this.think = fields.think;
    this.ollamaOptions = fields.options ?? {};
  }

  _llmType(): string {
    return "ollama-live";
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
      model: this.model,
      messages: toOllama(messages),
      stream: true,
      think: this.think,
      options: { seed: recorder.seed, ...this.ollamaOptions },
    };
    if (tools.length) body.tools = tools;
    const rec: CallRecord = {
      label: this.label,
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
      tools: tools.length,
      messages: messages.length,
      think: this.think,
    };
    if (process.env.DUMP_OLLAMA)
      (await import("node:fs")).writeFileSync(
        `${process.env.DUMP_OLLAMA}/req-${Date.now()}.json`,
        JSON.stringify(body),
      );
    recorder.inflight += 1;
    recorder.calls.push(rec);
    let index = 0;
    try {
      const response = await fetch(`${OLLAMA}/api/chat`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: options.signal,
      });
      if (!response.ok || !response.body) throw new Error(`ollama ${response.status}: ${await response.text()}`);
      const decoder = new TextDecoder();
      let buffer = "";
      for await (const part of response.body as unknown as AsyncIterable<Uint8Array>) {
        rec.firstByte ??= recorder.now();
        buffer += decoder.decode(part, { stream: true });
        let nl: number;
        while ((nl = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (!line) continue;
          const j = JSON.parse(line) as OllamaLine;
          if (process.env.DEBUG_OLLAMA) console.error("OLLAMA>", line.slice(0, 400));
          if (j.error) throw new Error(`ollama: ${j.error}`);
          const msg = j.message ?? {};
          if (msg.thinking) {
            rec.firstThinking ??= recorder.now();
            const chunk = new ChatGenerationChunk({
              text: "",
              message: new AIMessageChunk({ content: "", additional_kwargs: { reasoning_content: msg.thinking } }),
            });
            yield chunk;
            await runManager?.handleLLMNewToken("", undefined, undefined, undefined, undefined, { chunk });
          }
          if (msg.content) {
            rec.firstText ??= recorder.now();
            const chunk = new ChatGenerationChunk({
              text: msg.content,
              message: new AIMessageChunk({ content: msg.content }),
            });
            yield chunk;
            await runManager?.handleLLMNewToken(msg.content, undefined, undefined, undefined, undefined, { chunk });
          }
          if (Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
            rec.toolCallsAt ??= recorder.now();
            const chunks = msg.tool_calls.map((c: OllamaToolCall) => ({
              name: c.function?.name,
              args: JSON.stringify(c.function?.arguments ?? {}),
              id: `call_${Math.random().toString(36).slice(2, 12)}`,
              index: index++,
              type: "tool_call_chunk" as const,
            }));
            yield new ChatGenerationChunk({
              text: "",
              message: new AIMessageChunk({ content: "", tool_call_chunks: chunks }),
            });
          }
          if (j.done) {
            rec.promptTokens = j.prompt_eval_count ?? 0;
            rec.cachedTokens = j.prompt_eval_cached_count ?? 0;
            rec.promptMs = (j.prompt_eval_duration ?? 0) / 1e6;
            rec.evalTokens = j.eval_count ?? 0;
            rec.evalMs = (j.eval_duration ?? 0) / 1e6;
            rec.loadMs = (j.load_duration ?? 0) / 1e6;
            yield new ChatGenerationChunk({
              text: "",
              message: new AIMessageChunk({
                content: "",
                usage_metadata: {
                  input_tokens: rec.promptTokens,
                  output_tokens: rec.evalTokens,
                  total_tokens: rec.promptTokens + rec.evalTokens,
                },
                response_metadata: { model_name: this.model },
              }),
            });
          }
        }
      }
    } catch (error) {
      rec.error = String(error);
      throw error;
    } finally {
      rec.end = recorder.now();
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
