import { describe, expect, it } from "vitest";

import {
  linkedPages,
  ModelSearch,
  type ModelSearchOptions,
  modelSearchService,
  type SearchUsage,
} from "../src/model-search.js";
import { formatResults, SearchError } from "../src/web.js";

const DONE = {
  type: "response.completed",
  response: { output: [{ type: "message", content: [{ type: "output_text", text: "Canberra.", annotations: [] }] }] },
};

const frame = (event: unknown): string => `data: ${JSON.stringify(event)}\n\n`;

/** A fetch that answers with `chunks`, then waits forever when `hang`. */
function streaming(chunks: string[], hang = false): typeof fetch {
  return ((_url: unknown, init?: RequestInit) => {
    const body = new ReadableStream<Uint8Array>({
      async pull(controller) {
        const next = chunks.shift();
        if (next !== undefined) return controller.enqueue(new TextEncoder().encode(next));
        if (!hang) return controller.close();
        await new Promise((_, reject) =>
          init?.signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true }),
        );
      },
    });
    return Promise.resolve(new Response(body, { status: 200 }));
  }) as typeof fetch;
}

const search = (options: Partial<ModelSearchOptions>) =>
  new ModelSearch({ kind: "openai", model: "gpt", apiKey: "k", ...options });

describe("ModelSearch", () => {
  it("refuses bad setups", () => {
    expect(() => new ModelSearch({ kind: "bing" as "openai", model: "m", apiKey: "k" })).toThrow(
      "unknown model search bing",
    );
    expect(() => new ModelSearch({ kind: "azure", model: "m", apiKey: "k" })).toThrow("must start with http");
    expect(() => new ModelSearch({ kind: "openai", model: "m" })).toThrow("needs a key");
    expect(() => new ModelSearch({ kind: "openai", model: "  ", apiKey: "k" })).toThrow("give the model");
  });

  it("searches through Vercel's AI Gateway the way each model can: its provider's own, else the Gateway's", () => {
    expect(modelSearchService("https://ai-gateway.vercel.sh/v1/")).toEqual({
      kind: "gateway",
      url: "https://ai-gateway.vercel.sh/v1",
    });
    const via = (model: string) => search({ kind: "gateway", model }).request("q");
    // OpenAI's models: the Responses API, its web_search.
    const [openai, openaiHeaders, openaiBody] = via("openai/gpt-5-mini");
    expect(openai).toBe("https://ai-gateway.vercel.sh/v1/responses");
    expect(openaiHeaders.authorization).toBe("Bearer k");
    expect(openaiBody.tools).toEqual([{ type: "web_search" }]);
    // Anthropic's: Anthropic's Messages API on the Gateway, made to search.
    const [anthropic, anthropicHeaders, anthropicBody] = via("anthropic/claude-sonnet-4.5");
    expect(anthropic).toBe("https://ai-gateway.vercel.sh/v1/messages");
    expect(anthropicHeaders["x-api-key"]).toBe("k");
    expect(anthropicBody.tool_choice).toEqual({ type: "any" });
    // Any other: Chat Completions with the Gateway's own search, asked to list its pages as links.
    const [chat, chatHeaders, chatBody] = via("google/gemini-2.5-flash");
    expect(chat).toBe("https://ai-gateway.vercel.sh/v1/chat/completions");
    expect(chatHeaders.authorization).toBe("Bearer k");
    expect(chatBody).toMatchObject({ tools: [{ type: "vercel:perplexity_search" }], tool_choice: "required" });
    expect(String((chatBody.messages as { content: string }[])[0]!.content)).toContain("Markdown link");
  });

  it("reads the Gateway's searched answer, its pages from its links", async () => {
    const used: SearchUsage[] = [];
    const chunks = [
      frame({ choices: [{ delta: { content: "Canberra is the capital " } }] }),
      frame({
        choices: [{ delta: { provider_metadata: { gateway: { gatewayToolCalls: { perplexity_search: 1 } } } } }],
      }),
      frame({
        choices: [
          { delta: { content: "([Canberra](https://en.wikipedia.org/wiki/Canberra))." }, finish_reason: "stop" },
        ],
      }),
      frame({ choices: [], usage: { prompt_tokens: 120, completion_tokens: 30 } }),
      "data: [DONE]\n\n",
    ];
    const found = await search({
      kind: "gateway",
      model: "google/gemini-2.5-flash",
      fetch: streaming(chunks),
      onUsage: (u) => used.push(u),
    }).search("q");
    expect(found.results).toEqual([{ title: "Canberra", url: "https://en.wikipedia.org/wiki/Canberra", snippet: "" }]);
    expect(found.summary).toContain("Canberra is the capital");
    expect(used).toEqual([{ inputTokens: 120, outputTokens: 30, searches: 1 }]);
    expect(
      linkedPages("[a](https://x.example/1) and [b](https://x.example/1), [c](http://y.example) [no](ftp://z)"),
    ).toEqual([
      { title: "a", url: "https://x.example/1", snippet: "" },
      { title: "c", url: "http://y.example", snippet: "" },
    ]);
  });

  it("takes the pages Anthropic's search found when the answer cites none (a gateway's stream)", async () => {
    const chunks = [
      frame({ type: "message_start", message: { usage: { input_tokens: 10 } } }),
      frame({ type: "content_block_start", index: 0, content_block: { type: "server_tool_use" } }),
      frame({
        type: "content_block_start",
        index: 1,
        content_block: {
          type: "web_search_tool_result",
          content: [{ type: "web_search_result", url: "https://en.wikipedia.org/wiki/Canberra", title: "Canberra" }],
        },
      }),
      frame({ type: "content_block_start", index: 2, content_block: { type: "text", text: "" } }),
      frame({ type: "content_block_delta", index: 2, delta: { type: "text_delta", text: "Canberra." } }),
      frame({ type: "message_delta", usage: { output_tokens: 5, server_tool_use: { web_search_requests: 1 } } }),
      frame({ type: "message_stop" }),
    ];
    const found = await search({
      kind: "gateway",
      model: "anthropic/claude-sonnet-4.5",
      fetch: streaming(chunks),
    }).search("q");
    expect(found).toEqual({
      summary: "Canberra.",
      results: [{ title: "Canberra", url: "https://en.wikipedia.org/wiki/Canberra", snippet: "" }],
    });
  });

  it("sends Azure's key as api-key", () => {
    const [url, headers, body] = search({ kind: "azure", url: "https://r.openai.azure.com/openai/v1//" }).request("q");
    expect(url).toBe("https://r.openai.azure.com/openai/v1/responses");
    expect(headers["api-key"]).toBe("k");
    expect(headers.authorization).toBeUndefined();
    expect(body.reasoning).toBeUndefined();
  });

  it("reads frames split across chunks, with CRLF", async () => {
    const event = frame(DONE).replace(/\n/g, "\r\n");
    const found = await search({ fetch: streaming([event.slice(0, 7), event.slice(7, 30), event.slice(30)]) }).search(
      "q",
    );
    expect(found).toEqual({ summary: "Canberra.", results: [] });
  });

  it("fails a stalled stream with the wait", async () => {
    const seen: unknown[] = [];
    const s = search({
      timeoutMs: 50,
      onProgress: (e) => seen.push(e),
      fetch: streaming([frame({ type: "response.output_text.delta", delta: "x" })], true),
    });
    await expect(s.search("q")).rejects.toThrow("the model service sent nothing for 0.05 seconds");
    expect(seen).toEqual([{ type: "writing", chars: 1 }]);
  });

  it("fails a reply that never starts with the wait", async () => {
    const never = ((_url: unknown, init?: RequestInit) =>
      new Promise((_, reject) =>
        init?.signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true }),
      )) as typeof fetch;
    await expect(search({ timeoutMs: 50, fetch: never }).search("q")).rejects.toThrow("sent nothing");
  });

  it("tells unreachable services and broken streams apart", async () => {
    const refuse = (() => Promise.reject(new TypeError("fetch failed"))) as typeof fetch;
    await expect(search({ fetch: refuse }).search("q")).rejects.toThrow("could not reach the model service");
    const broken = (() => {
      let sent = false;
      const body = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (sent) return controller.error(new Error("reset"));
          sent = true;
          controller.enqueue(new TextEncoder().encode(frame({ type: "response.output_text.delta", delta: "x" })));
        },
      });
      return Promise.resolve(new Response(body));
    }) as typeof fetch;
    await expect(search({ fetch: broken }).search("q")).rejects.toThrow("ended early");
  });

  it("ignores a failing progress hook and reports usage", async () => {
    const used: SearchUsage[] = [];
    const s = search({
      onProgress: () => {
        throw new Error("hook");
      },
      onUsage: (u) => used.push(u),
      fetch: streaming([frame({ type: "response.web_search_call.in_progress" }), frame(DONE)]),
    });
    expect((await s.search("q")).summary).toBe("Canberra.");
    expect(used).toEqual([{ inputTokens: 0, outputTokens: 0, searches: 0 }]);
  });

  it.each([
    [403, "{}", "the model service rejected the key"],
    [400, "not json", "the model service answered 400"],
    [400, '{"error": {"message": "  "}}', "the model service answered 400"],
    [502, '{"error": "bad gateway"}', "the model service answered 502: bad gateway"],
    [307, "", "the model service answered 307"],
  ])("reads a %i reply", async (status, body, said) => {
    const fetch = (() => Promise.resolve(new Response(body, { status }))) as typeof globalThis.fetch;
    const error = await search({ fetch })
      .search("q")
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(SearchError);
    expect((error as Error).message).toBe(said);
  });

  it("formats a summary before the results", () => {
    const page = { title: "Title", url: "https://a.example/", snippet: "Snippet" };
    expect(formatResults({ summary: "  Canberra   is it.  ", results: [page] })).toBe(
      "Summary: Canberra is it.\n\n[1] Title\nhttps://a.example/\nSnippet",
    );
    expect(formatResults({ summary: "Only an answer", results: [] })).toBe("Summary: Only an answer");
    expect(formatResults({ summary: " ", results: [] })).toBe("The search found nothing.");
    expect(formatResults({ summary: "x".repeat(7000), results: [] })).toBe("Summary: " + "x".repeat(6000));
  });
});

describe("modelSearchService", () => {
  it("tells what a service speaks from its address alone", () => {
    expect(modelSearchService("https://api.openai.com/v1/")).toEqual({
      kind: "openai",
      url: "https://api.openai.com/v1",
    });
    expect(modelSearchService(" https://api.anthropic.com/v1 ")).toEqual({
      kind: "anthropic",
      url: "https://api.anthropic.com",
    });
    expect(modelSearchService("https://generativelanguage.googleapis.com/v1beta/openai/")).toEqual({
      kind: "gemini",
      url: "https://generativelanguage.googleapis.com",
    });
    expect(modelSearchService("https://acme.openai.azure.com/openai/v1")).toEqual({
      kind: "azure",
      url: "https://acme.openai.azure.com/openai/v1",
    });
    expect(modelSearchService("http://127.0.0.1:4000/v1")).toEqual({ kind: "openai", url: "http://127.0.0.1:4000/v1" });
    expect(modelSearchService("not a url")).toEqual({ kind: "openai", url: "not a url" });
  });
});
