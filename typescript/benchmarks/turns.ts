/**
 * Whole turns through the runtime with a scripted model and an in-memory tool: the TypeScript
 * twin of the Python benchmark's `turn` cases (`python/benchmarks/agentruntime/bench.py`), with the same
 * case shapes, result sizes and timing. With zero model latency the wall time is engine, runtime
 * and thread store.
 *
 *   node --expose-gc --import tsx benchmarks/turns.ts [--postgres DSN] [--repeat N] [--save FILE]
 */
import { writeFileSync } from "node:fs";
import os from "node:os";

import { AIMessage, HumanMessage, ToolMessage, type BaseMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import pg from "pg";
import { z } from "zod";

import { createAgentRuntime } from "../src/graph.js";
import { ToolPolicy, type EngineTool } from "../src/host.js";
import { profileTurn, type TurnProfile } from "../src/profiling.js";
import { ScriptedChatModel, makeHost } from "../src/testing.js";
import { MemoryThreadStore, PostgresThreadStore, type ThreadStore } from "../src/threads.js";

const WORDS = (
  "the lessee shall indemnify landlord against claims arising under clause section agreement " +
  "payment invoice amount due date termination notice period renewal option schedule exhibit"
).split(" ");

function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function prose(chars: number, seed = 0): string {
  const rng = random(seed);
  const out: string[] = [];
  let size = 0;
  while (size < chars) {
    let word = WORDS[Math.floor(rng() * WORDS.length)]!;
    if (rng() < 0.05) {
      const whole = 1000 + Math.floor(rng() * 99000);
      word = `${whole.toLocaleString("en-US")}.${10 + Math.floor(rng() * 90)}`;
    }
    out.push(word);
    size += word.length + 1;
  }
  return out.join(" ").slice(0, chars);
}

function searchResult(doc: number, pages: number, charsPerPage: number, seed: number): string {
  return Array.from(
    { length: pages },
    (_, i) => `[Document ${doc}, Page ${i + 1}]\n${prose(charsPerPage, seed * 100 + i + 1)}`,
  ).join("\n\n---\n\n");
}

function history(rounds: number, resultChars: number, turns: number): BaseMessage[] {
  const messages: BaseMessage[] = [];
  let n = 0;
  for (let turn = 0; turn < turns; turn++) {
    messages.push(new HumanMessage({ content: `Question ${turn}: ${prose(200, turn)}`, id: `h${turn}` }));
    for (let r = 0; r < rounds; r++) {
      n += 1;
      messages.push(
        new AIMessage({
          content: "",
          id: `a${n}`,
          tool_calls: [{ name: "search", args: { query: `q${n}` }, id: `c${n}`, type: "tool_call" }],
        }),
      );
      const pages = Math.max(1, Math.floor(resultChars / 4000));
      messages.push(
        new ToolMessage({
          content: searchResult((n % 40) + 1, pages, Math.floor(resultChars / pages), n),
          name: "search",
          tool_call_id: `c${n}`,
          id: `t${n}`,
        }),
      );
    }
    messages.push(new AIMessage({ content: prose(1500, turn), id: `f${turn}` }));
  }
  return messages;
}

function citedAnswer(citations: number, seed: number): string {
  const rng = random(seed);
  const parts: string[] = [];
  for (let i = 0; i < citations; i++) {
    const doc = 1 + Math.floor(rng() * 200);
    const page = 1 + Math.floor(rng() * 30);
    parts.push(`${prose(120, Math.floor(rng() * 1e6))} [Document ${doc}, Page ${page}].`);
  }
  return parts.join(" ");
}

interface TurnSpec {
  rounds: number;
  parallel?: number;
  resultChars?: number;
  priorRounds?: number;
  priorTurns?: number;
}

const TURNS: Record<string, TurnSpec> = {
  "turn.answer_only": { rounds: 0 },
  "turn.10_tool_rounds": { rounds: 10 },
  "turn.40_tool_rounds": { rounds: 40 },
  "turn.5_rounds_x_8_parallel": { rounds: 5, parallel: 8 },
  "turn.5_rounds_long_history": { rounds: 5, priorRounds: 30, priorTurns: 4, resultChars: 6000 },
  "turn.5_rounds_big_results": { rounds: 5, resultChars: 45_000 },
};

function turnModel(spec: TurnSpec, latency: number): ScriptedChatModel {
  const parallel = spec.parallel ?? 1;
  const responses: AIMessage[] = [];
  for (let r = 0; r < spec.rounds; r++) {
    responses.push(
      new AIMessage({
        content: "",
        tool_calls: Array.from({ length: parallel }, (_, p) => ({
          name: "search",
          args: { query: `r${r}p${p}` },
          id: `r${r}p${p}`,
          type: "tool_call" as const,
        })),
      }),
    );
  }
  responses.push(new AIMessage(citedAnswer(20, spec.rounds)));
  return new ScriptedChatModel({ responses, latency });
}

function searchTool(resultChars: number): EngineTool {
  const pages = Math.max(1, Math.floor(resultChars / 4000));
  let n = 0;
  return tool(
    async () => {
      const i = n++;
      return searchResult((i % 40) + 1, pages, Math.floor(resultChars / pages), i);
    },
    { name: "search", description: "Search the documents.", schema: z.object({ query: z.string() }) },
  ) as unknown as EngineTool;
}

interface Settings {
  repeat: number;
  warmup: number;
  latencyMs: number;
  threads: () => Promise<ThreadStore>;
}

async function oneTurn(spec: TurnSpec, settings: Settings): Promise<Record<string, unknown>> {
  const model = turnModel(spec, settings.latencyMs / 1000);
  const host = makeHost(model, [searchTool(spec.resultChars ?? 4000)], {
    policy: new ToolPolicy({ trimmable: ["search"] }),
  });
  const runtime = createAgentRuntime(await settings.threads(), { host });
  const prior = spec.priorTurns ? history(spec.priorRounds ?? 0, spec.resultChars ?? 4000, spec.priorTurns) : [];
  const state = { messages: [...prior, new HumanMessage("What does the lease say?")] };
  const config = { configurable: { thread_id: `bench-${process.hrtime.bigint()}` } };
  (globalThis as { gc?: () => void }).gc?.();
  let profile: TurnProfile | undefined;
  let values: { messages: BaseMessage[] } | undefined;
  await profileTurn(async (p) => {
    profile = p;
    values = (await runtime.invoke(state, config)) as { messages: BaseMessage[] };
  });
  const turn = values!.messages.slice(prior.length);
  const toolResults = turn.filter((m) => m.getType() === "tool").length;
  if (toolResults !== spec.rounds * (spec.parallel ?? 1) || turn.at(-1)?.getType() !== "ai") {
    throw new Error(`turn did not finish: ${toolResults} tool results`);
  }
  return profile!.report();
}

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

const round3 = (x: number) => Math.round(x * 1000) / 1000;

async function runTurn(spec: TurnSpec, settings: Settings): Promise<Record<string, unknown>> {
  for (let i = 0; i < settings.warmup; i++) await oneTurn(spec, settings);
  const reports: Record<string, unknown>[] = [];
  for (let i = 0; i < settings.repeat; i++) reports.push(await oneTurn(spec, settings));
  const runs = reports.map((r) => r.wall_ms as number).sort((a, b) => a - b);
  const keys = ["model_ms", "tool_ms", "host_ms", "engine_ms", "checkpoint_ms", "unattributed_ms"];
  const profile = Object.fromEntries(keys.map((k) => [k, round3(median(reports.map((r) => r[k] as number)))]));
  const calls = spec.rounds + 1;
  return {
    group: "turn",
    n: runs.length,
    median_ms: round3(median(runs)),
    p95_ms: round3(runs[Math.min(runs.length - 1, Math.round(0.95 * (runs.length - 1)))]!),
    min_ms: round3(runs[0]!),
    profile_median_ms: profile,
    engine_ms_per_model_call: round3((profile.engine_ms! + profile.unattributed_ms!) / calls),
    checkpoint_ms_per_model_call: round3(profile.checkpoint_ms! / calls),
  };
}

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : undefined;
}

async function main(): Promise<void> {
  const dsn = arg("--postgres");
  let pool: pg.Pool | undefined;
  if (dsn) {
    const host = dsn.split("@").at(-1)!.split("/")[0]!;
    if (!host.startsWith("localhost") && !host.startsWith("127.0.0.1")) {
      throw new Error(`refusing to benchmark against a non-local database (${host})`);
    }
    pool = new pg.Pool({ connectionString: dsn, max: 4 });
    await new PostgresThreadStore(pool).setup();
  }
  const settings: Settings = {
    repeat: Number(arg("--repeat") ?? 15),
    warmup: Number(arg("--warmup") ?? 2),
    latencyMs: Number(arg("--model-latency-ms") ?? 0),
    threads: async () => (pool ? new PostgresThreadStore(pool) : new MemoryThreadStore()),
  };
  const only = arg("--only");
  const results: Record<string, Record<string, unknown>> = {};
  for (const [name, spec] of Object.entries(TURNS)) {
    if (only && !name.includes(only)) continue;
    results[name] = await runTurn(spec, settings);
    const r = results[name]!;
    console.log(
      `${name.padEnd(30)} median ${String(r.median_ms).padStart(8)} ms   p95 ${String(r.p95_ms).padStart(8)} ms   engine/call ${r.engine_ms_per_model_call} ms`,
    );
  }
  await pool?.end();
  const save = arg("--save");
  if (save) {
    const report = {
      machine: { node: process.version, platform: os.platform(), arch: os.arch(), cpu: os.cpus()[0]?.model },
      settings: { repeat: settings.repeat, model_latency_ms: settings.latencyMs, threads: dsn ? "postgres" : "memory" },
      results,
    };
    writeFileSync(save, `${JSON.stringify(report, null, 2)}\n`);
  }
}

await main();
