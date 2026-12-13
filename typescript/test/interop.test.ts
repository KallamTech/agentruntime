import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AIMessage, HumanMessage, SystemMessage, ToolMessage, type BaseMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { createAgentRuntime } from "../src/graph.js";
import { fromJson, toJson } from "../src/messages.js";
import { Resume } from "../src/runtime.js";
import { decode, encode, MemoryThreadStore, RunInfo, type ThreadDocument } from "../src/threads.js";
import { askHost, FIXTURES, PYTHON, PYTHON_SCRIPT, python } from "./support/python.js";

interface Fixture {
  messages: Record<string, unknown>[];
  values: Record<string, unknown>;
  run: Record<string, unknown>;
  paused: { document: ThreadDocument; version: number; run: Record<string, unknown> };
}

const fixture = JSON.parse(readFileSync(join(FIXTURES, "python-interop.json"), "utf8")) as Fixture;

function messages(): BaseMessage[] {
  return [
    new SystemMessage("Rules."),
    new HumanMessage({
      id: "u1",
      content: [
        { type: "text", text: "Look at this, café ☕" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } },
      ],
      additional_kwargs: { message_id: "m-9" },
    }),
    new AIMessage({
      id: "a1",
      content: [
        { type: "thinking", thinking: "hm", signature: "s" },
        { type: "text", text: "Here." },
      ],
      tool_calls: [
        { id: "c1", name: "search", args: { q: "lease", n: 3, f: 1.5, on: true, x: null }, type: "tool_call" },
      ],
      invalid_tool_calls: [{ id: "c2", name: "read", args: "{bad", error: "not JSON", type: "invalid_tool_call" }],
      usage_metadata: {
        input_tokens: 10,
        output_tokens: 2,
        total_tokens: 12,
        input_token_details: { cache_read: 8 },
        output_token_details: { reasoning: 1 },
      },
      response_metadata: { model_name: "model-a", finish_reason: "tool_calls", id: "x" },
      additional_kwargs: { tool_calls: [{ raw: true }] as never, refusal: null, custom: { k: [1, 2] } },
    }),
    new ToolMessage({ id: "t1", content: "Found.", tool_call_id: "c1", name: "search" }),
    new ToolMessage({ id: "t2", content: "Error", tool_call_id: "c2", name: "read", status: "error" }),
    new AIMessage({
      id: "a2",
      content: "",
      tool_calls: [{ id: "c3_result", name: "research", args: { job: "c3" }, type: "tool_call" }],
      additional_kwargs: { job_id: "c3" },
    }),
    new ToolMessage({
      id: "t3",
      content: "[Background job c3 (research) finished]\n\nReport.",
      tool_call_id: "c3_result",
      name: "research",
      additional_kwargs: { job_id: "c3", job_failed: false },
    }),
    new AIMessage({ id: "a3", content: "Ünïcødé answer — done.", response_metadata: { model: "model-b" } }),
  ];
}

describe("threads shared with the Python engine", () => {
  it("encodes messages exactly as Python does", () => {
    expect(messages().map(toJson)).toEqual(fixture.messages);
  });

  it("decodes Python's messages and writes them back unchanged", () => {
    const decoded = fixture.messages.map((m) => fromJson(m));
    expect(decoded.map(toJson)).toEqual(fixture.messages);
    expect(JSON.parse(JSON.stringify(decoded.map(toJson)))).toEqual(fixture.messages);
  });

  it("reads Python's state values and writes the same document", () => {
    const values = decode(fixture.values);
    expect(JSON.parse(JSON.stringify(encode(values)))).toEqual(fixture.values);
  });

  it("reads and writes Python's run record", () => {
    const run = RunInfo.of(fixture.run)!;
    expect(run.handedOff).toBe(true);
    expect(run.takeovers).toBe(2);
    expect(JSON.parse(run.toJson())).toEqual(fixture.run);
    expect(Object.keys(JSON.parse(run.toJson()))).toEqual(Object.keys(fixture.run));
  });

  it("resumes a thread the Python engine paused", async () => {
    const threads = new MemoryThreadStore();
    const { document, version } = fixture.paused;
    await threads.save("shared", JSON.stringify(document), version);
    const { model, host } = askHost([new AIMessage("The 2023 lease.")]);
    const runtime = createAgentRuntime(threads, { host });
    const config = { configurable: { thread_id: "shared", run_id: "ts-run" } };

    const before = await runtime.getState(config);
    expect(before.pending?.value).toEqual({ type: "input_request", prompt: "Which lease?" });

    const values = await runtime.invoke(new Resume("2023"), config);
    expect((values.messages as BaseMessage[]).map((m) => ({ ...toJson(m), id: undefined }))).toEqual([
      { role: "user", content: "Q", id: undefined },
      {
        role: "assistant",
        content: "",
        id: undefined,
        tool_calls: [{ id: "q1", name: "ask", args: { question: "Which lease?" } }],
      },
      { role: "tool", content: "User said: 2023", name: "ask", tool_call_id: "q1", id: undefined },
      { role: "assistant", content: "The 2023 lease.", id: undefined },
    ]);
    const sent = model.calls[0]!.map(toJson);
    const pythonMessages = (document.values as { messages: Record<string, unknown>[] }).messages;
    expect(sent.slice(1, 3)).toEqual(pythonMessages);
    expect((await runtime.runOf(config))?.state).toBe("done");
  });

  it.skipIf(!PYTHON)("Python decodes what TypeScript wrote", async () => {
    const threads = new MemoryThreadStore();
    const { host } = askHost([new AIMessage("The 2023 lease.")]);
    const runtime = createAgentRuntime(threads, { host });
    const config = { configurable: { thread_id: "shared", run_id: "ts-run" } };
    await threads.save("shared", JSON.stringify(fixture.paused.document), fixture.paused.version);
    await runtime.invoke(new Resume("2023"), config);
    const [document] = (await threads.load("shared"))!;
    const out = join(mkdtempSync(join(tmpdir(), "agent-engine-")), "typescript-out.json");
    writeFileSync(
      out,
      JSON.stringify({
        messages: messages().map(toJson),
        run: JSON.parse(RunInfo.of(fixture.run)!.toJson()),
        documents: [document],
      }),
    );
    expect(python(PYTHON_SCRIPT, "check", out).trim()).toBe("ok");
  });
});
