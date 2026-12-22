import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { COMPACT_TOKEN_THRESHOLD, findCutPoint, messageTokens, shouldCompact, totalTokens } from "../src/compaction.js";
import { sanitizeToolPairs } from "../src/message-sanitize.js";

function aiWithToolCalls(...calls: [string, string][]): AIMessage {
  return new AIMessage({
    content: "",
    tool_calls: calls.map(([id, name]) => ({ id, name, args: {}, type: "tool_call" as const })),
  });
}

const human = (text: string) => new HumanMessage({ content: text });
const ai = (content = "", toolCalls: { id: string; name: string; args: Record<string, unknown> }[] = []) =>
  new AIMessage({ content, tool_calls: toolCalls.map((c) => ({ ...c, type: "tool_call" as const })) });
const toolMsg = (name: string, content: string, callId = "x") =>
  new ToolMessage({ content, name, tool_call_id: callId });
const filler = (approxTokens: number) => "word ".repeat(approxTokens).trim();

const isTool = (m: BaseMessage | undefined): m is ToolMessage => m instanceof ToolMessage;

describe("sanitizeToolPairs", () => {
  it("passes through when all pairs are present", () => {
    const msgs = [
      human("hi"),
      aiWithToolCalls(["c1", "search"]),
      new ToolMessage({ content: "result", name: "search", tool_call_id: "c1" }),
      new AIMessage({ content: "done" }),
    ];
    const out = sanitizeToolPairs(msgs);
    expect(out.length).toBe(msgs.length);
    expect((out[2] as ToolMessage).tool_call_id).toBe("c1");
  });

  it("inserts a missing tool message", () => {
    const msgs = [
      human("hi"),
      aiWithToolCalls(["c1", "search"], ["c2", "fetch"]),
      new ToolMessage({ content: "result", name: "search", tool_call_id: "c1" }),
      human("follow-up"),
    ];
    const out = sanitizeToolPairs(msgs);
    expect(out.length).toBe(msgs.length + 1);
    const synth = out[3];
    expect(isTool(synth)).toBe(true);
    expect((synth as ToolMessage).tool_call_id).toBe("c2");
    expect(synth!.name).toBe("fetch");
    expect(out[4]).toBeInstanceOf(HumanMessage);
  });

  it("inserts when there are no tool messages at all across turns", () => {
    const msgs = [human("hi"), aiWithToolCalls(["c1", "search"], ["c2", "fetch"]), human("new turn")];
    const out = sanitizeToolPairs(msgs);
    expect(out.length).toBe(5);
    expect(isTool(out[2])).toBe(true);
    expect(isTool(out[3])).toBe(true);
    expect(new Set([(out[2] as ToolMessage).tool_call_id, (out[3] as ToolMessage).tool_call_id])).toEqual(
      new Set(["c1", "c2"]),
    );
    expect(out[4]).toBeInstanceOf(HumanMessage);
  });

  it("seals an abandoned HITL orphan by default", () => {
    const msgs = [
      human("please draft a plan"),
      aiWithToolCalls(["call_ask_user_1", "ask_user"]),
      human("actually forget that, do this instead"),
    ];
    const out = sanitizeToolPairs(msgs);
    expect(out.length).toBe(4);
    const synth = out[2] as ToolMessage;
    expect(isTool(synth)).toBe(true);
    expect(synth.tool_call_id).toBe("call_ask_user_1");
    expect(synth.name).toBe("ask_user");
    expect(synth.status).toBe("error");
  });

  it("preserves a live interrupt by id", () => {
    const msgs = [human("please draft a plan"), aiWithToolCalls(["call_ask_user_1", "ask_user"])];
    const out = sanitizeToolPairs(msgs, { liveInterruptIds: new Set(["call_ask_user_1"]) });
    expect(out.length).toBe(2);
    expect(out[1]).toBeInstanceOf(AIMessage);
    expect((out[1] as AIMessage).tool_calls?.length).toBeGreaterThan(0);
  });

  it("seals a HITL orphan not in the live set", () => {
    const msgs = [human("please draft a plan"), aiWithToolCalls(["call_stale_hitl", "ask_user"])];
    const out = sanitizeToolPairs(msgs, { liveInterruptIds: new Set(["some_other_id"]) });
    expect(out.length).toBe(3);
    expect(isTool(out[2])).toBe(true);
    expect((out[2] as ToolMessage).tool_call_id).toBe("call_stale_hitl");
  });

  it("repairs only the abandoned one of live and stale HITL orphans", () => {
    const msgs = [
      human("first turn"),
      aiWithToolCalls(["c_abandoned", "ask_user"]),
      human("second turn"),
      aiWithToolCalls(["c_live", "propose_plan"]),
    ];
    const out = sanitizeToolPairs(msgs, { liveInterruptIds: new Set(["c_live"]) });
    expect(out.length).toBe(5);
    expect(out.filter(isTool).map((m) => m.tool_call_id)).toEqual(["c_abandoned"]);
    const finalAi = out[out.length - 1] as AIMessage;
    expect(finalAi).toBeInstanceOf(AIMessage);
    expect(finalAi.tool_calls![0]!.id).toBe("c_live");
  });

  it("handles empty", () => {
    expect(sanitizeToolPairs([])).toEqual([]);
  });

  it("treats an empty live iterable like none", () => {
    const msgs = [human("hi"), aiWithToolCalls(["c1", "ask_user"])];
    const out = sanitizeToolPairs(msgs, { liveInterruptIds: [] });
    expect(out.length).toBe(3);
    expect(isTool(out[2])).toBe(true);
  });
});

describe("messageTokens", () => {
  it("an empty message has only the overhead", () => {
    expect(messageTokens(human(""))).toBe(4);
  });

  it("counts text content", () => {
    expect(messageTokens(human("hello world"))).toBeGreaterThan(4);
  });

  it("counts special-token text as plain text", () => {
    expect(messageTokens(human("what does <|endoftext|> mean?"))).toBeGreaterThan(8);
    expect(messageTokens(human("word ".repeat(4000) + "<|endoftext|>"))).toBeGreaterThan(4000);
  });

  it("tool calls add to the count", () => {
    const noCalls = messageTokens(ai("thinking"));
    const withCalls = messageTokens(ai("thinking", [{ id: "1", name: "case_search", args: { query: "x" } }]));
    expect(withCalls).toBeGreaterThan(noCalls);
  });

  it("matches the Python engine's tiktoken counts", () => {
    expect(messageTokens(human("hello world"))).toBe(6);
    expect(messageTokens(ai("thinking", [{ id: "1", name: "case_search", args: { query: "x" } }]))).toBe(13);
    expect(messageTokens(human("word ".repeat(1000)))).toBe(1005);
    expect(messageTokens(human("Ünïcödé — 日本語のテキスト 🚀 émoji"))).toBe(26);
    expect(
      messageTokens(
        new HumanMessage({
          content: [
            { type: "text", text: "part one" },
            { type: "text", text: " part two" },
          ],
        }),
      ),
    ).toBe(8);
    expect(
      messageTokens(ai("", [{ id: "1", name: "s", args: { q: "it's", n: 2, f: 1.5, b: true, z: null, l: [1, "a"] } }])),
    ).toBe(45);
  });
});

describe("shouldCompact with no safe cut", () => {
  it("does not compact when over the threshold with no cut", () => {
    const msgs = [
      human("kick off"),
      ai("", [{ id: "t1", name: "case_search", args: {} }]),
      toolMsg("case_search", filler(COMPACT_TOKEN_THRESHOLD + 5000), "t1"),
      ai("response"),
    ];
    expect(shouldCompact(msgs)).toEqual([false, 0]);
  });
});

describe("findCutPoint", () => {
  it("empty messages return zero", () => {
    expect(findCutPoint([])).toBe(0);
  });

  it("under budget returns zero", () => {
    expect(findCutPoint([human("hi"), ai("hello")], { keepTokenBudget: 10_000 })).toBe(0);
  });

  it("cuts at a human boundary", () => {
    const msgs = [human("first"), ai(filler(50)), human("second"), ai(filler(100))];
    const cut = findCutPoint(msgs, { keepTokenBudget: 80 });
    expect(cut).toBe(2);
    expect(msgs.slice(cut)[0]).toBeInstanceOf(HumanMessage);
  });

  it("never splits a tool pair", () => {
    const msgs = [
      human("turn 1"),
      ai(filler(50)),
      human("turn 2"),
      ai("", [{ id: "t1", name: "case_search", args: {} }]),
      toolMsg("case_search", filler(200), "t1"),
      ai("the answer"),
    ];
    const cut = findCutPoint(msgs, { keepTokenBudget: 100 });
    expect(cut).toBe(2);
    const kept = msgs.slice(cut);
    expect(kept[0]).toBeInstanceOf(HumanMessage);
    const after = kept.slice(1).map((m) => m.getType());
    expect(after).toContain("ai");
    expect(after).toContain("tool");
  });

  it("returns zero when no human boundary satisfies the budget", () => {
    const msgs = [
      human("kick off"),
      ai("", [{ id: "t1", name: "case_search", args: {} }]),
      toolMsg("case_search", filler(50), "t1"),
      ai("response"),
    ];
    expect(findCutPoint(msgs, { keepTokenBudget: 10_000 })).toBe(0);
  });

  it("cuts at an assistant message after a tool result in a long sequence", () => {
    const msgs = [
      human("start"),
      ai("", [{ id: "t1", name: "search", args: {} }]),
      toolMsg("search", filler(100), "t1"),
      ai("", [{ id: "t2", name: "search", args: {} }]),
      toolMsg("search", filler(100), "t2"),
      ai("", [{ id: "t3", name: "search", args: {} }]),
      toolMsg("search", filler(100), "t3"),
      ai("final"),
    ];
    const cut = findCutPoint(msgs, { keepTokenBudget: 150 });
    expect([3, 5, 7]).toContain(cut);
    expect(msgs[cut]).toBeInstanceOf(AIMessage);
    expect(msgs[cut - 1]).toBeInstanceOf(ToolMessage);
  });
});

describe("shouldCompact", () => {
  it("under the threshold returns false", () => {
    expect(shouldCompact([human("hi"), ai("hi back")])).toEqual([false, 0]);
  });

  it("over the threshold with a safe cut returns true", () => {
    const msgs = [
      human("turn 1 question"),
      ai(filler(Math.floor(COMPACT_TOKEN_THRESHOLD / 2))),
      human("turn 2 question"),
      ai(filler(Math.floor(COMPACT_TOKEN_THRESHOLD / 2) + 1000)),
    ];
    expect(totalTokens(msgs)).toBeGreaterThan(COMPACT_TOKEN_THRESHOLD);
    const [doCompact, cut] = shouldCompact(msgs);
    expect(doCompact).toBe(true);
    expect(cut).toBeGreaterThan(0);
  });

  it("over the threshold but one huge exchange returns false", () => {
    const msgs = [
      human("kick off"),
      ai("", [{ id: "t1", name: "case_search", args: {} }]),
      toolMsg("case_search", filler(COMPACT_TOKEN_THRESHOLD + 5000), "t1"),
      ai("response"),
    ];
    expect(totalTokens(msgs)).toBeGreaterThan(COMPACT_TOKEN_THRESHOLD);
    expect(shouldCompact(msgs)).toEqual([false, 0]);
  });
});
