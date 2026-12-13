// Web search through a model with built-in web search (SPEC §28.4). The model searches, answers and
// cites the pages it used: its answer is the summary and its citations are the results, so
// `web_search` reads the same whichever service is behind it.

import { reportProgress } from "./runtime.js";
import {
  MAX_RESULTS,
  MAX_SNIPPET,
  plain,
  type SearchAnswer,
  SearchError,
  type SearchResult,
  type WebSearch,
} from "./web.js";

export type ModelSearchKind = "openai" | "azure" | "anthropic" | "gemini" | "gateway";
export const MODEL_SEARCH_KINDS: readonly ModelSearchKind[] = ["openai", "azure", "anthropic", "gemini", "gateway"];
/** How a search is asked: a kind's own way, or the Gateway's search tool over Chat Completions. */
type Route = Exclude<ModelSearchKind, "gateway"> | "chat";
const GATEWAY_URL = "https://ai-gateway.vercel.sh/v1";
const LINK_SOURCES = "End with the pages you used, each as a Markdown link: [title](https://…).";
export const MODEL_SEARCH_INSTRUCTIONS =
  "Search the web to answer this. Answer briefly from what you find and cite the pages you used.";

const DEFAULT_URLS: Partial<Record<ModelSearchKind, string>> = {
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com",
  gemini: "https://generativelanguage.googleapis.com",
  gateway: GATEWAY_URL,
};
const MESSAGE_CHARS = 300;

/**
 * What a model service speaks, from its address alone, so its owner gives one address and never
 * picks a provider: Anthropic's and Google's own APIs by their hosts, Azure OpenAI by its, and
 * anything else (OpenAI, a LiteLLM proxy, a gateway) as the OpenAI Responses API. The address comes
 * back in the form the requests are built on: Anthropic's and Google's without a version path,
 * whichever one was pasted.
 */
export function modelSearchService(address: string): { kind: ModelSearchKind; url: string } {
  const url = address.trim().replace(/\/+$/, "");
  let host = "";
  let origin = url;
  try {
    const parsed = new URL(url);
    host = parsed.hostname.toLowerCase();
    origin = parsed.origin;
  } catch {
    return { kind: "openai", url };
  }
  if (host === "api.anthropic.com") return { kind: "anthropic", url: origin };
  if (host === "ai-gateway.vercel.sh") return { kind: "gateway", url: `${origin}/v1` };
  if (host === "generativelanguage.googleapis.com") return { kind: "gemini", url: origin };
  if (host.endsWith(".openai.azure.com") || host.endsWith(".cognitiveservices.azure.com"))
    return { kind: "azure", url };
  return { kind: "openai", url };
}

export interface SearchUsage {
  inputTokens: number;
  outputTokens: number;
  searches: number;
}

export type ModelSearchProgress =
  { type: "searching" } | { type: "writing"; chars: number } | { type: "citation"; url: string; title: string };

export interface ModelSearchOptions {
  kind: ModelSearchKind;
  model: string;
  /** The service's address; every kind but `azure` has a default. */
  url?: string;
  apiKey?: string;
  /** Bounds each wait for the reply, not the whole search. */
  timeoutMs?: number;
  effort?: string | null;
  onProgress?: (event: ModelSearchProgress) => void;
  onUsage?: (usage: SearchUsage) => void;
  fetch?: typeof fetch;
}

type Json = Record<string, unknown>;

const isInt = (value: unknown): value is number => Number.isInteger(value);
const int = (value: unknown): number => (isInt(value) ? value : 0);
const dict = (value: unknown): Json =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Json) : {};
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const str = (value: unknown): string => (typeof value === "string" ? value : "");
const chars = (text: string): string[] => Array.from(text);
const cut = (text: string, limit: number): string => chars(text).slice(0, limit).join("");
const message = (value: unknown): string => cut(plain(str(value)), MESSAGE_CHARS);

/** The cited pages, one per URL in the order first cited, at most `MAX_RESULTS`. */
class Pages {
  readonly results: SearchResult[] = [];

  cite(url: unknown, title: unknown, snippet: string): number | null {
    if (typeof url !== "string" || !url) return null;
    const at = this.results.findIndex((r) => r.url === url);
    if (at >= 0) return at + 1;
    if (this.results.length >= MAX_RESULTS) return null;
    const name = typeof title === "string" && title ? title : url;
    this.results.push({ title: name, url, snippet: cut(snippet, MAX_SNIPPET) });
    return this.results.length;
  }
}

const failed = (reason: unknown): SearchError =>
  new SearchError(`the model failed: ${message(reason) || "no reason given"}`);

abstract class Reply {
  ended = false;
  protected text: string[] = [];

  constructor(protected readonly progress: (event: ModelSearchProgress) => void) {}

  protected wrote(delta: unknown): void {
    if (typeof delta !== "string" || !delta) return;
    this.text.push(...chars(delta));
    this.progress({ type: "writing", chars: this.text.length });
  }

  protected cited(item: Json): void {
    this.progress({ type: "citation", url: str(item.url), title: str(item.title) });
  }

  abstract feed(event: Json): void;
  abstract answer(): SearchAnswer;
  abstract usage(): SearchUsage;
}

class ResponsesReply extends Reply {
  private response: Json = {};

  feed(event: Json): void {
    const kind = event.type;
    if (kind === "response.web_search_call.in_progress") this.progress({ type: "searching" });
    else if (kind === "response.output_text.delta") this.wrote(event.delta);
    else if (kind === "response.output_text.annotation.added") {
      const annotation = dict(event.annotation);
      if (annotation.type === "url_citation") this.cited(annotation);
    } else if (kind === "response.completed" || kind === "response.incomplete") {
      this.response = dict(event.response);
      this.ended = true;
    } else if (kind === "response.failed") throw failed(dict(dict(event.response).error).message);
    else if (kind === "error") throw failed(event.message || dict(event.error).message);
  }

  answer(): SearchAnswer {
    const pages = new Pages();
    const parts: string[] = [];
    for (const item of list(this.response.output)) {
      if (dict(item).type !== "message") continue;
      for (const raw of list(dict(item).content)) {
        const part = dict(raw);
        if (part.type === "output_text" && typeof part.text === "string")
          parts.push(citedPart(part.text, list(part.annotations), pages));
      }
    }
    return { summary: parts.join("\n\n"), results: pages.results };
  }

  usage(): SearchUsage {
    const used = dict(this.response.usage);
    const searches = list(this.response.output).filter((i) => dict(i).type === "web_search_call").length;
    return { inputTokens: int(used.input_tokens), outputTokens: int(used.output_tokens), searches };
  }
}

/** The part with each citation's span as its page's number; snippets are the text cited. */
function citedPart(text: string, annotations: unknown[], pages: Pages): string {
  const cs = chars(text);
  const spans = annotations
    .map(dict)
    .filter(
      (a) =>
        a.type === "url_citation" &&
        isInt(a.start_index) &&
        isInt(a.end_index) &&
        0 <= a.start_index &&
        a.start_index <= a.end_index &&
        a.end_index <= cs.length,
    )
    .sort((a, b) => (a.start_index as number) - (b.start_index as number));
  const out: string[] = [];
  let at = 0;
  for (const a of spans) {
    const start = a.start_index as number;
    if (start < at) continue;
    const lineStart = start ? cs.lastIndexOf("\n", start - 1) + 1 : 0;
    const snippet = cs
      .slice(Math.max(at, lineStart), start)
      .join("")
      .replace(/^\s+|\s+$/g, "");
    const n = pages.cite(a.url, a.title, snippet);
    out.push(cs.slice(at, start).join(""), n ? `[${n}]` : "");
    at = a.end_index as number;
  }
  return out.join("") + cs.slice(at).join("");
}

interface Block {
  type: unknown;
  text: string;
  citations: unknown[];
}

class AnthropicReply extends Reply {
  private readonly blocks = new Map<unknown, Block>();
  private used: Json = {};
  /** The pages its searches found, for an answer that cites none (a gateway may not pass citations on). */
  private readonly found: Json[] = [];

  feed(event: Json): void {
    const kind = event.type;
    if (kind === "content_block_start") {
      const block = dict(event.content_block);
      this.blocks.set(event.index, { type: block.type, text: str(block.text), citations: [...list(block.citations)] });
      if (block.type === "server_tool_use") this.progress({ type: "searching" });
      if (block.type === "web_search_tool_result") this.found.push(...list(block.content).map(dict));
    } else if (kind === "content_block_delta") {
      const block = this.blocks.get(event.index);
      const delta = dict(event.delta);
      if (!block) return;
      if (delta.type === "text_delta" && typeof delta.text === "string") {
        block.text += delta.text;
        this.wrote(delta.text);
      } else if (delta.type === "citations_delta") {
        const citation = dict(delta.citation);
        block.citations.push(citation);
        this.cited(citation);
      }
    } else if (kind === "message_start") this.used = { ...this.used, ...dict(dict(event.message).usage) };
    else if (kind === "message_delta") this.used = { ...this.used, ...dict(event.usage) };
    else if (kind === "message_stop") this.ended = true;
    else if (kind === "error") throw failed(dict(event.error).message);
  }

  answer(): SearchAnswer {
    const pages = new Pages();
    let summary = "";
    for (const block of this.blocks.values()) {
      if (block.type !== "text") continue;
      const marks: number[] = [];
      for (const c of block.citations.map(dict)) {
        if (c.type !== "web_search_result_location") continue;
        const n = pages.cite(c.url, c.title, str(c.cited_text));
        if (n && !marks.includes(n)) marks.push(n);
      }
      summary += block.text + marks.map((n) => ` [${n}]`).join("");
    }
    if (!pages.results.length)
      for (const r of this.found) if (r.type === "web_search_result") pages.cite(r.url, r.title, "");
    return { summary, results: pages.results };
  }

  usage(): SearchUsage {
    return {
      inputTokens: int(this.used.input_tokens),
      outputTokens: int(this.used.output_tokens),
      searches: int(dict(this.used.server_tool_use).web_search_requests),
    };
  }
}

class GeminiReply extends Reply {
  override ended = true;
  private grounding: Json = {};
  private used: Json = {};

  feed(event: Json): void {
    if ("error" in event) throw failed(dict(event.error).message);
    const candidate = dict(list(event.candidates)[0]);
    for (const part of list(dict(candidate.content).parts))
      if (dict(part).thought !== true) this.wrote(dict(part).text);
    const grounding = candidate.groundingMetadata;
    if (grounding !== null && typeof grounding === "object" && !Array.isArray(grounding))
      this.grounding = dict(grounding);
    const used = event.usageMetadata;
    if (used !== null && typeof used === "object" && !Array.isArray(used)) this.used = dict(used);
  }

  answer(): SearchAnswer {
    const pages = new Pages();
    const supports = list(this.grounding.groundingSupports).map(dict);
    list(this.grounding.groundingChunks).forEach((chunk, i) => {
      const web = dict(dict(chunk).web);
      const support = supports.find((s) => list(s.groundingChunkIndices).some((x) => isInt(x) && x === i));
      pages.cite(web.uri, web.title, support ? str(dict(support.segment).text) : "");
    });
    return { summary: this.text.join(""), results: pages.results };
  }

  usage(): SearchUsage {
    return {
      inputTokens: int(this.used.promptTokenCount),
      outputTokens: int(this.used.candidatesTokenCount) + int(this.used.thoughtsTokenCount),
      searches: list(this.grounding.webSearchQueries).length,
    };
  }
}

/**
 * Vercel's AI Gateway over Chat Completions with its own search tool (`vercel:perplexity_search`):
 * the Gateway searches and the model answers; it names no pages, so the answer has no results.
 */
class ChatReply extends Reply {
  private used: Json = {};
  private searched = 0;

  feed(event: Json): void {
    if (event.error) throw failed(dict(event.error).message || event.error);
    if (Object.keys(dict(event.usage)).length) this.used = dict(event.usage);
    for (const raw of list(event.choices)) {
      const choice = dict(raw);
      const delta = dict(choice.delta);
      this.wrote(delta.content);
      const calls = dict(dict(dict(delta.provider_metadata).gateway).gatewayToolCalls);
      const counted = Object.values(calls).reduce((n: number, v) => n + int(v), 0);
      if (counted) {
        this.searched = counted;
        this.progress({ type: "searching" });
      }
      if (choice.finish_reason) this.ended = true;
    }
  }

  answer(): SearchAnswer {
    return { summary: this.text.join("").trim(), results: [] };
  }

  usage(): SearchUsage {
    // The search is required of it: it ran once at least, when the Gateway didn't count it.
    return {
      inputTokens: int(this.used.prompt_tokens),
      outputTokens: int(this.used.completion_tokens),
      searches: this.searched || 1,
    };
  }
}

const REPLIES: Record<Route, new (progress: (event: ModelSearchProgress) => void) => Reply> = {
  openai: ResponsesReply,
  azure: ResponsesReply,
  anthropic: AnthropicReply,
  gemini: GeminiReply,
  chat: ChatReply,
};

function statusError(status: number, raw: string): SearchError {
  if (status === 401 || status === 403) return new SearchError("the model service rejected the key");
  if (status === 429) return new SearchError("the model service is limiting requests");
  let error: unknown;
  try {
    error = dict(JSON.parse(raw)).error;
  } catch {
    error = undefined;
  }
  const said = message(typeof error === "object" ? dict(error).message : error);
  return new SearchError(`the model service answered ${status}${said ? `: ${said}` : ""}`);
}

/** Searches by asking a model with built-in web search. */
export class ModelSearch implements WebSearch {
  readonly kind: ModelSearchKind;
  private readonly url: string;
  private readonly route: Route;

  constructor(private readonly options: ModelSearchOptions) {
    if (!MODEL_SEARCH_KINDS.includes(options.kind)) throw new SearchError(`unknown model search ${options.kind}`);
    this.kind = options.kind;
    const url = (options.url || DEFAULT_URLS[options.kind] || "").replace(/\/+$/, "");
    if (!/^https?:\/\//.test(url))
      throw new SearchError("the model service's address must start with http:// or https://");
    if (!options.apiKey) throw new SearchError("this search service needs a key");
    if (!(options.model ?? "").trim()) throw new SearchError("give the model to search with");
    // The Gateway: an OpenAI model searches by the Responses API, an Anthropic one by Anthropic's
    // Messages API (both name their pages); any other by the Gateway's own search tool.
    const provider = options.model.trim().toLowerCase().split("/")[0];
    this.route =
      options.kind !== "gateway"
        ? options.kind
        : provider === "openai"
          ? "openai"
          : provider === "anthropic"
            ? "anthropic"
            : "chat";
    this.url = options.kind === "gateway" && this.route === "anthropic" ? url.replace(/\/v1$/, "") : url;
  }

  /** URL, headers and JSON body of the search for `query`. */
  request(query: string): [string, Record<string, string>, Json] {
    const { model, apiKey = "" } = this.options;
    const headers: Record<string, string> = { "content-type": "application/json", accept: "text/event-stream" };
    if (this.route === "chat") {
      headers.authorization = `Bearer ${apiKey}`;
      return [
        `${this.url}/chat/completions`,
        headers,
        {
          model,
          messages: [
            // The Gateway's search names no pages: the model lists those it used, as links.
            { role: "system", content: `${MODEL_SEARCH_INSTRUCTIONS} ${LINK_SOURCES}` },
            { role: "user", content: query },
          ],
          tools: [{ type: "vercel:perplexity_search" }],
          tool_choice: "required",
          stream: true,
          stream_options: { include_usage: true },
        },
      ];
    }
    if (this.route === "openai" || this.route === "azure") {
      const body: Json = {
        model,
        instructions: MODEL_SEARCH_INSTRUCTIONS,
        input: query,
        tools: [{ type: "web_search" }],
        stream: true,
        store: false,
      };
      if (this.options.effort) body.reasoning = { effort: this.options.effort };
      if (this.route === "openai") headers.authorization = `Bearer ${apiKey}`;
      else headers["api-key"] = apiKey;
      return [`${this.url}/responses`, headers, body];
    }
    if (this.route === "anthropic") {
      Object.assign(headers, { "x-api-key": apiKey, "anthropic-version": "2023-06-01" });
      return [
        `${this.url}/v1/messages`,
        headers,
        {
          model,
          max_tokens: 4096,
          system: MODEL_SEARCH_INSTRUCTIONS,
          messages: [{ role: "user", content: query }],
          tools: [{ type: "web_search_20250305", name: "web_search", max_uses: 5 }],
          // It searches: left to choose, a model answers what it knows without looking.
          tool_choice: { type: "any" },
          stream: true,
        },
      ];
    }
    headers["x-goog-api-key"] = apiKey;
    return [
      `${this.url}/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse`,
      headers,
      {
        systemInstruction: { parts: [{ text: MODEL_SEARCH_INSTRUCTIONS }] },
        contents: [{ role: "user", parts: [{ text: query }] }],
        tools: [{ google_search: {} }],
      },
    ];
  }

  private progress = (event: ModelSearchProgress): void => {
    try {
      this.options.onProgress?.(event);
    } catch {
      // A broken progress hook must not fail the search.
    }
  };

  async search(query: string, signal?: AbortSignal): Promise<SearchAnswer> {
    const [url, headers, body] = this.request(query);
    const reply = new REPLIES[this.route](this.progress);
    const waitMs = this.options.timeoutMs ?? 60_000;
    const stalled = new SearchError(`the model service sent nothing for ${waitMs / 1000} seconds`);
    const controller = new AbortController();
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const wait = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort(stalled);
      }, waitMs);
    };
    const stop = () => controller.abort(signal?.reason);
    signal?.addEventListener("abort", stop, { once: true });
    try {
      wait();
      let response: Response;
      try {
        response = await (this.options.fetch ?? fetch)(url, {
          method: "POST",
          headers,
          body: JSON.stringify(body),
          redirect: "manual",
          signal: controller.signal,
        });
      } catch {
        throw timedOut ? stalled : new SearchError("could not reach the model service");
      }
      if (response.status !== 200) {
        let raw = "";
        try {
          wait();
          raw = await response.text();
        } catch {
          raw = "";
        }
        throw statusError(response.status, raw);
      }
      await this.read(response, reply, wait, () => timedOut, stalled);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", stop);
    }
    if (!reply.ended) throw new SearchError("the model service's reply ended early");
    this.options.onUsage?.(reply.usage());
    const answer = reply.answer();
    // A service that cites in the text instead (a gateway): its Markdown links are its pages.
    return answer.results.length ? answer : { ...answer, results: linkedPages(answer.summary) };
  }

  private async read(
    response: Response,
    reply: Reply,
    wait: () => void,
    timedOut: () => boolean,
    stalled: SearchError,
  ): Promise<void> {
    if (!response.body) throw new SearchError("the model service's reply ended early");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const data: string[] = [];
    let buffer = "";
    try {
      for (;;) {
        wait();
        let chunk: Awaited<ReturnType<typeof reader.read>>;
        try {
          chunk = await reader.read();
        } catch {
          throw timedOut() ? stalled : new SearchError("the model service's reply ended early");
        }
        if (chunk.done) break;
        const lines = (buffer + decoder.decode(chunk.value, { stream: true })).split("\n");
        buffer = lines.pop()!;
        for (const line of lines) if (readLine(line.replace(/\r$/, ""), data, reply)) return;
      }
      buffer += decoder.decode();
      readLine(buffer.replace(/\r$/, ""), data, reply);
      readLine("", data, reply);
    } finally {
      reader.cancel().catch(() => undefined);
    }
  }
}

/** The pages an answer links to as Markdown, `[title](https://…)`, each once, in order. */
export function linkedPages(text: string): SearchResult[] {
  const pages: SearchResult[] = [];
  for (const m of text.matchAll(/\[([^\]\n]{1,300})\]\((https?:\/\/[^\s)]{1,2000})\)/g)) {
    const url = m[2]!;
    if (pages.some((p) => p.url === url) || pages.length >= MAX_RESULTS) continue;
    pages.push({ title: m[1]!.trim() || url, url, snippet: "" });
  }
  return pages;
}

/** Reads one line of the stream; true once it says `[DONE]`. */
function readLine(line: string, data: string[], reply: Reply): boolean {
  if (line.startsWith("data:")) {
    data.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
    return false;
  }
  if (line || !data.length) return false;
  const frame = data.join("\n");
  data.length = 0;
  reportProgress();
  if (frame === "[DONE]") return true;
  let event: unknown;
  try {
    event = JSON.parse(frame);
  } catch {
    return false;
  }
  if (event !== null && typeof event === "object" && !Array.isArray(event)) reply.feed(event as Json);
  return false;
}
