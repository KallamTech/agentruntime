import { crc32 } from "node:zlib";

import { AIMessage, type BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { afterEach, describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { CitationFormat } from "../src/citations.js";
import { countText, messageTokens } from "../src/compaction.js";
import type * as ContextWindow from "../src/context-window.js";
import { breakdown, forThread, providerUsage, schemaTokens } from "../src/context-window.js";
import { createAgentRuntime } from "../src/graph.js";
import { ToolPolicy } from "../src/host.js";
import { imageSize, imageTokens, mediaTokens } from "../src/media.js";
import { copyMessage } from "../src/messages.js";
import { canonicalNumber, verifyAnswerNumbers, verifyResponse } from "../src/number-verify.js";
import { RetrievedContext } from "../src/retrieved-context.js";
import { capturedInto, makeHost, ScriptedChatModel, StaticPrompts } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import * as stubs from "../src/tool-result-stubs.js";
import { canonicalize } from "../src/url-canonical.js";

const failBreakdown = vi.hoisted(() => ({ on: false }));

vi.mock("../src/context-window.js", async (importOriginal) => {
  const real = await importOriginal<typeof ContextWindow>();
  return {
    ...real,
    breakdown: (...args: Parameters<typeof real.breakdown>) => {
      if (failBreakdown.on) throw new Error("bad");
      return real.breakdown(...args);
    },
  };
});

afterEach(() => {
  failBreakdown.on = false;
});

describe("canonicalize", () => {
  it("lowercases scheme and host", () => {
    expect(canonicalize("HTTP://Example.COM/Path")).toBe("http://example.com/Path");
  });

  it("strips utm and fbclid", () => {
    expect(canonicalize("https://example.com/a?utm_source=x&utm_medium=y&fbclid=abc&keep=1")).toBe(
      "https://example.com/a?keep=1",
    );
  });

  it("strips trailing sentence punctuation", () => {
    expect(canonicalize("https://example.com/a.")).toBe("https://example.com/a");
    expect(canonicalize("https://example.com/a).")).toBe("https://example.com/a");
  });

  it("an empty path becomes root", () => {
    expect(canonicalize("https://example.com")).toBe("https://example.com/");
  });

  it("removes a trailing slash from a non-root path", () => {
    expect(canonicalize("https://example.com/foo/")).toBe("https://example.com/foo");
    expect(canonicalize("https://example.com/")).toBe("https://example.com/");
  });

  it("drops the fragment", () => {
    expect(canonicalize("https://example.com/x#section-2")).toBe("https://example.com/x");
  });

  it("removes default ports", () => {
    expect(canonicalize("http://example.com:80/x")).toBe("http://example.com/x");
    expect(canonicalize("https://example.com:443/x")).toBe("https://example.com/x");
    expect(canonicalize("http://example.com:8080/x")).toBe("http://example.com:8080/x");
  });

  it("returns the input on garbage", () => {
    expect(canonicalize("")).toBe("");
    expect(canonicalize("not-a-url")).toBe("not-a-url");
  });

  it("is stable across variants", () => {
    const forms = [
      "https://example.com/foo",
      "https://Example.com/foo/",
      "HTTPS://EXAMPLE.COM/foo?utm_source=twitter",
      "https://example.com/foo#top",
    ];
    expect(new Set(forms.map(canonicalize)).size).toBe(1);
  });
});

function png(width: number, height: number): Buffer {
  const chunk = (kind: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(kind, "latin1"), data]);
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body));
    return Buffer.concat([len, body, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function jpeg(width: number, height: number): Buffer {
  const app0 = Buffer.concat([
    Buffer.from([0xff, 0xe0, 0x00, 0x10]),
    Buffer.from("JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00", "latin1"),
  ]);
  const sof = Buffer.alloc(13);
  sof.set([0xff, 0xc0], 0);
  sof.writeUInt16BE(11, 2);
  sof.writeUInt8(8, 4);
  sof.writeUInt16BE(height, 5);
  sof.writeUInt16BE(width, 7);
  sof.set([1, 0x01, 0x11, 0x00], 9);
  return Buffer.concat([Buffer.from([0xff, 0xd8]), app0, sof, Buffer.from([0xff, 0xd9])]);
}

function block(data: Buffer, mime = "image/png") {
  return { type: "image_url", image_url: { url: `data:${mime};base64,${data.toString("base64")}` } };
}

describe("media", () => {
  it("reads the size from png and jpeg headers in any block shape", () => {
    expect(imageSize(block(png(1600, 900)))).toEqual([1600, 900]);
    expect(imageSize(block(jpeg(640, 480), "image/jpeg"))).toEqual([640, 480]);
    const anthropic = {
      type: "image",
      source: { type: "base64", media_type: "image/png", data: png(300, 200).toString("base64") },
    };
    expect(imageSize(anthropic)).toEqual([300, 200]);
    expect(imageSize({ type: "image_url", image_url: { url: "https://x/y.png" } })).toEqual([1024, 1024]);
  });

  it("tokens follow the tile rule", () => {
    expect(imageTokens(512, 512)).toBe(255);
    expect(imageTokens(1024, 1024)).toBe(765);
    expect(imageTokens(4000, 1000)).toBe(765);
    expect(imageTokens(4000, 4000, "low")).toBe(85);
  });

  it("images count in token totals and have their own part", () => {
    const page = block(png(1700, 2200));
    const human = new HumanMessage({ content: [{ type: "text", text: "Read this scan." }, page], id: "h" });
    const toolMsg = new ToolMessage({
      content: [{ type: "text", text: "Page 1" }, page],
      tool_call_id: "t",
      name: "read",
    });
    expect(mediaTokens(human.content)).toBe(imageTokens(1700, 2200));
    expect(imageTokens(1700, 2200)).toBe(765);
    expect(messageTokens(human)).toBeGreaterThan(765);
    const window = breakdown([human, toolMsg]) as { parts: Record<string, number>; media_blocks: number };
    expect(window.parts.images).toBe(2 * 765);
    expect(window.media_blocks).toBe(2);
    expect(window.parts.user).toBeLessThan(20);
  });
});

describe("RetrievedContext", () => {
  it("registers new, then seen", () => {
    const ctx = new RetrievedContext();
    const key = RetrievedContext.chunkKey(49, 6);
    expect(ctx.register(key, { kind: "page", label: "[Exhibit 49, Page 6]" })).toBe(true);
    expect(ctx.seen(key)).toBe(true);
    expect(ctx.register(key, { kind: "page", label: "[Exhibit 49, Page 6]" })).toBe(false);
  });

  it("the reference keeps the label", () => {
    const ctx = new RetrievedContext();
    const key = RetrievedContext.chunkKey(49, 6);
    ctx.register(key, { kind: "page", label: "[Exhibit 49, Page 6]" });
    const ref = ctx.reference(key);
    expect(ref).toContain("[Exhibit 49, Page 6]");
    expect(ref.toLowerCase()).toContain("already retrieved");
  });

  it("keys match across tools", () => {
    expect(RetrievedContext.chunkKey("49", 6)).toBe(RetrievedContext.chunkKey(49, 6));
  });

  it("a serialize round trip preserves order and meta", () => {
    const ctx = new RetrievedContext();
    ctx.register("a", { kind: "page", label: "A" });
    ctx.register("b", { kind: "summary", label: "B" });
    ctx.register("a", { kind: "page", label: "A" });
    const restored = RetrievedContext.fromState(ctx.serialize());
    expect(restored.serialize().items.map((it) => it.key)).toEqual(["a", "b"]);
    expect(restored.seen("a") && restored.seen("b")).toBe(true);
    expect(restored.serialize().items.find((it) => it.key === "a")!.refs).toBe(2);
  });

  it("index lines are labels only", () => {
    const ctx = new RetrievedContext();
    ctx.register(RetrievedContext.chunkKey(49, 6), { kind: "page", label: "[Exhibit 49, Page 6]" });
    ctx.register(RetrievedContext.summaryKey(7), { kind: "summary", label: "Exhibit 7 summary" });
    const lines = ctx.indexLines();
    expect(lines).toContain("page: [Exhibit 49, Page 6]");
    expect(lines).toContain("summary: Exhibit 7 summary");
  });

  it("is LRU bounded", () => {
    const ctx = new RetrievedContext();
    for (let i = 0; i < 600; i++) ctx.register(`k${i}`, { kind: "page", label: `L${i}` });
    expect(ctx.size).toBeLessThanOrEqual(500);
    expect(ctx.seen("k0")).toBe(false);
    expect(ctx.seen("k599")).toBe(true);
  });

  it("fromState handles garbage", () => {
    expect(RetrievedContext.fromState(null).size).toBe(0);
    expect(RetrievedContext.fromState({}).size).toBe(0);
    expect(RetrievedContext.fromState({ items: "nope" }).size).toBe(0);
  });
});

describe("canonicalNumber", () => {
  it.each([
    ["2.535.826,53", "2535826.53"],
    ["2,535,826.53", "2535826.53"],
    ["12,50", "12.5"],
    ["12.50", "12.5"],
    ["1,000", "1000"],
    ["1.000", "1000"],
    ["10,96%", "10.96"],
    ["-8.076,26", "-8076.26"],
  ])("%s -> %s", (token, expected) => {
    expect(canonicalNumber(token)).toBe(expected);
  });

  it("European and US forms match", () => {
    expect(canonicalNumber("2.535.826,53")).toBe(canonicalNumber("2,535,826.53"));
  });
});

describe("number tokens (through verifyAnswerNumbers)", () => {
  const haystack = [new ToolMessage({ content: "no figures", tool_call_id: "t" })];
  const tokens = (text: string) => verifyAnswerNumbers(text, haystack).map((u) => u.token);

  it("finds money and percent", () => {
    const found = tokens("Total is 2.535.826,53 € with a variance of -10,96% on Abbruch (-8.076,26).");
    expect(found).toContain("2.535.826,53");
    expect(found.includes("-10,96%") || found.includes("10,96%")).toBe(true);
    expect(found.includes("-8.076,26") || found.includes("8.076,26")).toBe(true);
  });

  it("skips small integers without decimals", () => {
    expect(tokens("See section 1 for the details.")).toEqual([]);
  });

  it("captures bare large ints", () => {
    expect(tokens("cell holds 12345")).toContain("12345");
  });
});

describe("verifyAnswerNumbers", () => {
  const toolOut = (content: string) => new ToolMessage({ content, tool_call_id: "tc_1", name: "query_table" });

  it("returns empty when all are grounded", () => {
    const haystack = "Prognose brutto 2.535.826,53. Abbruch -8.076,26. Variance -10,96%.";
    const answer = "The Prognose is 2.535.826,53 € and Abbruch variance is -10,96%.";
    expect(verifyAnswerNumbers(answer, [toolOut(haystack)])).toEqual([]);
  });

  it("flags a single cent flip", () => {
    const unverified = verifyAnswerNumbers("The Prognose brutto is 2.535.826,52 €.", [
      toolOut("Prognose brutto 2.535.826,53"),
    ]);
    expect(unverified.length).toBe(1);
    expect(unverified[0]!.token).toBe("2.535.826,52");
  });

  it("does not flag a year", () => {
    expect(verifyAnswerNumbers("In 2024 the cost was 100.000 €.", [toolOut("cost was 100.000 €")])).toEqual([]);
  });

  it("checks a US answer against European tool output", () => {
    expect(verifyAnswerNumbers("The value is 2,535,826.53.", [toolOut("2.535.826,53")])).toEqual([]);
  });

  it("no haystack, no check", () => {
    expect(verifyAnswerNumbers("Some 12.345,67 value.", [])).toEqual([]);
    expect(verifyAnswerNumbers("Some 12.345,67 value.", [new HumanMessage({ content: "hi" })])).toEqual([]);
  });
});

describe("verifyResponse", () => {
  it("skips a tool call response", () => {
    const response = new AIMessage({
      content: "",
      tool_calls: [{ id: "x", name: "query_table", args: {}, type: "tool_call" }],
    });
    expect(verifyResponse(response, [])).toEqual([]);
  });

  it("verifies a final answer", () => {
    const haystack = new ToolMessage({ content: "Prognose 2.535.826,53", tool_call_id: "tc1", name: "q" });
    const unverified = verifyResponse(new AIMessage({ content: "Prognose is 2.535.826,52 €." }), [haystack]);
    expect(unverified.length).toBe(1);
    expect(unverified[0]!.token).toBe("2.535.826,52");
  });

  it("checks answers made of text blocks", () => {
    const answer = new AIMessage({
      content: [{ type: "text", text: "Total 4,321.50 EUR" }, { type: "image" }] as never,
    });
    const tools = [new ToolMessage({ content: [{ type: "text", text: "nothing" }], tool_call_id: "t" })];
    expect(verifyResponse(answer, tools).map((u) => u.token)).toEqual(["4,321.50"]);
  });
});

describe("repeats", () => {
  const CONFIG = { configurable: { thread_id: "t" } };
  const runs: string[] = [];

  const search = tool(
    ({ query }: { query: string }) => {
      runs.push(query);
      if (query === "boom") throw new Error("index offline");
      return `[Document 1, Page 1]\nResult for ${query}. ` + (query === "big" ? "Long text. ".repeat(1400) : "");
    },
    { name: "search", description: "Search the documents.", schema: z.object({ query: z.string() }) },
  );

  const calls = (...pairs: [string, string][]) =>
    new AIMessage({
      content: "",
      tool_calls: pairs.map(([id, q]) => ({ name: "search", args: { query: q }, id, type: "tool_call" as const })),
    });

  const REPEAT_FREE = new ToolPolicy({ repeatFree: ["search"] });

  async function chat(turns: AIMessage[][], policy = REPEAT_FREE): Promise<[Record<string, string>, string[]]> {
    runs.length = 0;
    const model = new ScriptedChatModel({ responses: turns.flat() });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [search], { policy }) });
    let values: Record<string, unknown> = {};
    for (let n = 0; n < turns.length; n++) {
      values = await runtime.invoke({ messages: [new HumanMessage(`Q${n}`)] }, CONFIG);
    }
    const results: Record<string, string> = {};
    for (const m of values.messages as BaseMessage[]) {
      if (m instanceof ToolMessage) results[m.tool_call_id] = m.content as string;
    }
    return [results, [...runs]];
  }

  it("a repeat later in the turn points at the earlier result", async () => {
    const [results, ran] = await chat([[calls(["a", "lease"]), calls(["b", "lease"]), new AIMessage("Done.")]]);
    expect(ran).toEqual(["lease"]);
    expect(results.b!.startsWith("Same call as earlier in this turn (a)")).toBe(true);
  });

  it("repeats in one batch and again get a firmer note", async () => {
    const [results, ran] = await chat([
      [calls(["a", "lease"], ["b", "lease"], ["c", "rent"]), calls(["d", "lease"]), new AIMessage("Done.")],
    ]);
    expect(ran).toEqual(["lease", "rent"]);
    expect(results.b!.startsWith("Same call as earlier")).toBe(true);
    expect(results.d).toContain("repeated this exact `search` call 2 times");
  });

  it("the next turn runs the same call again", async () => {
    const [, ran] = await chat([
      [calls(["a", "lease"]), new AIMessage("One.")],
      [calls(["b", "lease"]), new AIMessage("Two.")],
    ]);
    expect(ran).toEqual(["lease", "lease"]);
  });

  it("a failed call is tried again", async () => {
    const [results, ran] = await chat([[calls(["a", "boom"]), calls(["b", "boom"]), new AIMessage("Done.")]]);
    expect(ran).toEqual(["boom", "boom"]);
    expect(results.b!.startsWith("Error executing search")).toBe(true);
  });

  it("a result trimmed from the view is fetched again", async () => {
    const policy = new ToolPolicy({ repeatFree: ["search"], trimmable: ["search"] });
    const [results, ran] = await chat(
      [[calls(["a", "big"]), calls(["b", "lease"]), calls(["c", "rent"]), calls(["d", "big"]), new AIMessage("Done.")]],
      policy,
    );
    expect(ran).toEqual(["big", "lease", "rent", "big"]);
    expect(results.d!.startsWith("[Document 1, Page 1]")).toBe(true);
  });

  it("tools not declared repeat-free always run", async () => {
    const [, ran] = await chat(
      [[calls(["a", "lease"]), calls(["b", "lease"]), new AIMessage("Done.")]],
      new ToolPolicy(),
    );
    expect(ran).toEqual(["lease", "lease"]);
  });
});

describe("tool result stubs", () => {
  const TRIMMABLE = new Set(["case_search", "read_pages_content", "read_spreadsheet"]);
  const FMT = new CitationFormat("Exhibit");
  const trimConsumed = (m: BaseMessage[]) => stubs.trimConsumedToolResults(m, TRIMMABLE, FMT);
  const trimmedIndexes = (m: BaseMessage[]) => stubs.trimmedIndexes(m, TRIMMABLE, FMT);
  const trimmedPageHeaders = (m: BaseMessage[]) => stubs.trimmedPageHeaders(m, TRIMMABLE, FMT);

  const BIG_SEARCH = [1, 3, 4].map((p) => `[Exhibit 36, Page ${p}]\n` + "clause text ".repeat(400)).join("\n\n---\n\n");
  const BIG_SHEET = "### Sheet: KOSTENKONTROLLE (9000 cells)\n" + "A1: 2391291.2\n".repeat(2000);

  const call = (name: string, id: string, args: Record<string, unknown>) =>
    new AIMessage({ content: "", tool_calls: [{ name, args, id, type: "tool_call" }] });
  const result = (name: string, id: string, content: string) =>
    new ToolMessage({ content, name, tool_call_id: id, id: `msg-${id}` });

  function history(laterTurns: number): BaseMessage[] {
    const messages: BaseMessage[] = [
      new HumanMessage("What did the cold room cost?"),
      call("case_search", "c1", { query: "cold room" }),
      result("case_search", "c1", BIG_SEARCH),
    ];
    for (let n = 0; n < laterTurns; n++) {
      messages.push(call("calc", `k${n}`, { expressions: ["1+1"] }), result("calc", `k${n}`, "2"));
    }
    return messages;
  }

  it("a fresh result is left alone", () => {
    expect(trimmedIndexes(history(0))).toEqual([]);
    expect(trimmedIndexes(history(1))).toEqual([]);
  });

  it("trims once the agent has moved two turns past it", () => {
    expect(trimmedIndexes(history(2))).toEqual([2]);
  });

  it("never trims small results or other tools", () => {
    let messages = history(3);
    messages[2] = result("case_search", "c1", "[Exhibit 36, Page 1]\nshort");
    expect(trimmedIndexes(messages)).toEqual([]);
    messages = history(3);
    messages[1] = call("edit_document", "c1", { operation: "replace" });
    messages[2] = result("edit_document", "c1", "x".repeat(50_000));
    expect(trimmedIndexes(messages)).toEqual([]);
  });

  it("never trims a re-read of trimmed pages", () => {
    const reread = [3, 9].map((p) => `[Exhibit 36, Page ${p}]\n` + "clause text ".repeat(400)).join("\n\n---\n\n");
    const other = [1, 2].map((p) => `[Exhibit 40, Page ${p}]\n` + "other text ".repeat(700)).join("\n\n---\n\n");
    const messages = [
      ...history(2),
      call("read_pages_content", "r1", { document_id: 36, pages: [3, 9] }),
      result("read_pages_content", "r1", reread),
      call("read_pages_content", "r2", { document_id: 40, pages: [1, 2] }),
      result("read_pages_content", "r2", other),
    ];
    for (let n = 0; n < 5; n++) {
      messages.push(call("calc", `z${n}`, { expressions: ["1"] }), result("calc", `z${n}`, "1"));
    }
    expect(trimmedIndexes(messages)).toEqual([2, 10]);
  });

  it("decisions do not change as the turn grows", () => {
    const reread = "[Exhibit 36, Page 1]\n" + "clause text ".repeat(1200);
    const messages = [
      ...history(2),
      call("case_search", "s2", { query: "cold room again" }),
      result("case_search", "s2", reread),
    ];
    const seen: number[][] = [];
    for (let n = 0; n < 4; n++) {
      messages.push(call("calc", `q${n}`, { expressions: ["1"] }), result("calc", `q${n}`, "1"));
      seen.push(trimmedIndexes(messages));
    }
    expect(seen).toEqual([[2], [2], [2], [2]]);
  });

  it("the reference keeps pairing ids and tells how to get the text back", () => {
    const messages = history(2);
    const view = trimConsumed(messages);
    const trimmed = view[2] as ToolMessage;
    expect([trimmed.id, trimmed.tool_call_id, trimmed.name]).toEqual(["msg-c1", "c1", "case_search"]);
    const content = trimmed.content as string;
    expect(content.length).toBeLessThan(1_500);
    expect(content).toContain("It covered: [Exhibit 36, Page 1], [Exhibit 36, Page 3], [Exhibit 36, Page 4].");
    expect(content).toContain("repeat the call: case_search(query='cold room')");
    view.forEach((m, i) => {
      if (i !== 2) expect(m).toBe(messages[i]);
    });
  });

  it("does not mutate state messages", () => {
    const messages = history(2);
    trimConsumed(messages);
    expect(messages[2]!.content).toBe(BIG_SEARCH);
  });

  it("a spreadsheet reference names the sheet", () => {
    const messages = [
      new HumanMessage("totals?"),
      call("read_spreadsheet", "s1", { document_id: 36, sheet: "KOSTENKONTROLLE " }),
      result("read_spreadsheet", "s1", BIG_SHEET),
      ...history(2).slice(3),
    ];
    expect(trimConsumed(messages)[2]!.content).toContain("read_spreadsheet(document_id=36, sheet='KOSTENKONTROLLE ')");
  });

  it("the same input always trims to the same bytes", () => {
    expect(trimConsumed(history(2))[2]!.content).toBe(trimConsumed(history(9))[2]!.content);
  });

  it("forgets trimmed pages so a repeat search returns them", () => {
    const ctx = new RetrievedContext();
    for (const page of [1, 3, 4]) {
      ctx.register(RetrievedContext.chunkKey(36, page), { kind: "search", label: `[Exhibit 36, Page ${page}]` });
    }
    expect(ctx.forgetLabels(trimmedPageHeaders(history(2)))).toBe(3);
    expect(ctx.seen(RetrievedContext.chunkKey(36, 1))).toBe(false);
  });

  it("does not forget a page still visible in a newer result", () => {
    const messages = [
      ...history(2),
      call("read_pages_content", "p1", { document_id: 36, page_numbers: [3] }),
      result("read_pages_content", "p1", "[Exhibit 36, Page 3]\nthe page again"),
    ];
    expect(trimmedPageHeaders(messages)).toEqual(new Set(["[Exhibit 36, Page 1]", "[Exhibit 36, Page 4]"]));
  });

  it("an already-retrieved pointer does not count as visible", () => {
    const messages = [
      ...history(2),
      call("case_search", "c2", { query: "cold room again" }),
      result(
        "case_search",
        "c2",
        "[Exhibit 36, Page 3]\n(already retrieved earlier this session; its content is in the conversation above)",
      ),
    ];
    expect(trimmedPageHeaders(messages).has("[Exhibit 36, Page 3]")).toBe(true);
  });

  it("forgets nothing while nothing is trimmed", () => {
    expect(trimmedPageHeaders(history(1))).toEqual(new Set());
  });

  it("a label only in removed text is gone", () => {
    const labels = new Set(["**lease.pdf** (Exhibit 3)", "**other.pdf** (Exhibit 4)", "**x.pdf** (Exhibit 5)"]);
    const gone = ["**lease.pdf** (Exhibit 3)\nHighlights: rent", "**x.pdf** (Exhibit 5)\n..."];
    const visible = ["**x.pdf** (Exhibit 5)\nstill here"];
    expect(stubs.labelsGone(labels, gone, visible)).toEqual(new Set(["**lease.pdf** (Exhibit 3)"]));
  });
});

describe("context window", () => {
  const CONFIG = { configurable: { thread_id: "t1" } };

  const search = tool(({ query }: { query: string }) => "found " + query, {
    name: "search",
    description: "Search the documents.",
    schema: z.object({ query: z.string() }),
  });
  const lookup = tool(({ term }: { term: string; limit?: number }) => term, {
    name: "lookup",
    description: "Look a term up.",
    schema: z.object({ term: z.string(), limit: z.number().int().default(5) }),
  });

  type Window = {
    parts: {
      system_prompt: number;
      note: Record<string, number>;
      user: number;
      assistant_text: number;
      tool_calls: number;
      tool_results: Record<string, number>;
      tool_schemas: number;
      images: number;
    };
    media_blocks: number;
    largest_tool_results: { tool: string; tokens: number }[];
    estimated_tokens: number;
    trimmed_saved: Record<string, number>;
    call: number;
    model: string;
    provider: Record<string, number>;
    type?: string;
  };

  function history(): BaseMessage[] {
    const callMsg = new AIMessage({
      content: "Let me check.",
      id: "a1",
      tool_calls: [
        { name: "search", args: { query: "lease" }, id: "c1", type: "tool_call" },
        { name: "lookup", args: { term: "rent" }, id: "c2", type: "tool_call" },
      ],
    });
    return [
      new HumanMessage({
        content: [
          { type: "text", text: "What does the lease say?" },
          { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        ],
        id: "h1",
      }),
      callMsg,
      new ToolMessage({ content: "x ".repeat(400), tool_call_id: "c1", id: "t1" }),
      new ToolMessage({ content: "rent is due monthly", tool_call_id: "c2", name: "lookup", id: "t2" }),
    ];
  }

  it("counts every part once", () => {
    const h = history();
    const note: [string, string][] = [
      ["memory", "Known: tenant is Acme."],
      ["plan", "Plan:\n- read the lease"],
    ];
    const sent = [
      new SystemMessage("You are careful."),
      ...h,
      new SystemMessage(note.map(([, text]) => text).join("\n\n")),
    ];
    const window = breakdown(sent, { noteParts: note, tools: [search, lookup] as never }) as unknown as Window;
    const parts = window.parts;
    expect(parts.system_prompt).toBe(messageTokens(sent[0]!));
    expect(parts.note).toEqual({ memory: countText(note[0]![1]), plan: countText(note[1]![1]) });
    expect(parts.images).toBe(765);
    expect(parts.user).toBe(messageTokens(h[0]!) - 765);
    expect(parts.tool_calls).toBeGreaterThan(0);
    expect(parts.assistant_text + parts.tool_calls).toBe(messageTokens(h[1]!));
    expect(Object.keys(parts.tool_results)).toEqual(["search", "lookup"]);
    expect(parts.tool_results.search).toBe(messageTokens(h[2]!));
    expect(parts.tool_schemas).toBe([...schemaTokens([search, lookup] as never).values()].reduce((a, b) => a + b, 0));
    expect(window.media_blocks).toBe(1);
    expect(window.largest_tool_results[0]).toEqual({ tool: "search", tokens: messageTokens(h[2]!) });
    const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
    expect(window.estimated_tokens).toBe(
      parts.system_prompt +
        sum(parts.note) +
        parts.user +
        parts.assistant_text +
        parts.tool_calls +
        sum(parts.tool_results) +
        parts.tool_schemas +
        parts.images,
    );
  });

  it("reports trimming savings per tool", () => {
    const h = history();
    const trimmed = [...h];
    trimmed[2] = copyMessage(h[2]!, { content: "[search result, see above]" });
    const window = breakdown(trimmed, { untrimmed: h }) as unknown as Window;
    const saved = messageTokens(h[2]!) - messageTokens(trimmed[2]);
    expect(window.trimmed_saved).toEqual({ search: saved });
    expect(window.parts.tool_results.search).toBe(messageTokens(trimmed[2]));
  });

  it("provider usage reads cached and reasoning tokens", () => {
    const response = new AIMessage({
      content: "ok",
      usage_metadata: {
        input_tokens: 1200,
        output_tokens: 80,
        total_tokens: 1280,
        input_token_details: { cache_read: 1024 },
        output_token_details: { reasoning: 50 },
      },
    });
    expect(providerUsage(response)).toEqual({ input: 1200, cached: 1024, output: 80, reasoning: 50 });
    expect(providerUsage(new AIMessage("ok"))).toEqual({});
  });

  it("each model call reports its window", async () => {
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [{ name: "search", args: { query: "q" }, id: "c1", type: "tool_call" }],
        }),
        new AIMessage({ content: "done", usage_metadata: { input_tokens: 300, output_tokens: 5, total_tokens: 305 } }),
      ],
    });
    const prompts = new StaticPrompts();
    prompts.memory = "Remember: the tenant is Acme.";
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [search as never], { prompts }),
    });
    const events: Window[] = [];
    await capturedInto(events, () => runtime.invoke({ messages: [new HumanMessage("find q")] }, CONFIG));
    const windows = events.filter((e) => e.type === "context_window");
    expect(windows.map((w) => w.call)).toEqual([1, 2]);
    expect(windows[0]!.model).toBe("scripted");
    expect(windows[1]!.parts.note).toHaveProperty("memory");
    expect(windows[1]!.parts.tool_results).toEqual({
      search: messageTokens(new ToolMessage({ content: "found q", tool_call_id: "c1" })),
    });
    expect(windows[1]!.provider).toEqual({
      input: 300,
      cached: 0,
      output: 5,
      reasoning: 0,
      unexplained: 300 - windows[1]!.estimated_tokens,
    });
    expect(windows[1]!.estimated_tokens).toBeGreaterThan(windows[0]!.estimated_tokens);
  });

  it("a failing breakdown never fails the call", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("fine")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    const events: Window[] = [];
    failBreakdown.on = true;
    const values = await capturedInto(events, () => runtime.invoke({ messages: [new HumanMessage("hi")] }, CONFIG));
    const messages = values.messages as BaseMessage[];
    expect(messages[messages.length - 1]!.content).toBe("fine");
    expect(events.filter((e) => e.type === "context_window")).toEqual([]);
  });

  it("a saved thread shows the window of each past call", async () => {
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [{ name: "search", args: { query: "q" }, id: "c1", type: "tool_call" }],
        }),
        new AIMessage("done"),
      ],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [search as never]) });
    await runtime.invoke({ messages: [new HumanMessage("find q")] }, CONFIG);
    const values = (await runtime.getState(CONFIG)).values;
    const windows = forThread(values) as unknown as Window[];
    expect(windows.map((w) => w.call)).toEqual([1, 2]);
    expect(windows[0]!.parts.system_prompt).toBe(messageTokens(new SystemMessage("You are a test agent.")));
    expect(windows[0]!.parts.tool_results).toEqual({});
    expect(Object.keys(windows[1]!.parts.tool_results)).toEqual(["search"]);
    expect(windows[1]!.estimated_tokens).toBeGreaterThan(windows[0]!.estimated_tokens);
  });
});
