/**
 * User-facing latency of AgentRuntime turns on a local Ollama model: time to the first thing the user
 * sees, and time until the turn is done, across chat flows.
 *
 *   node --import tsx benchmarks/live/run.ts [--only scenario,...] [--variants bare,kallam] [--reps N] [--out file.jsonl]
 */
import { appendFileSync, writeFileSync } from "node:fs";

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";

import { EngineLimits } from "../../src/host.js";
import { createAgentRuntime } from "../../src/graph.js";
import { MemoryResultStore } from "../../src/results.js";
import { type AgentRuntime, Resume } from "../../src/runtime.js";
import { MemoryThreadStore } from "../../src/threads.js";

import { buildHost, type HostOptions } from "./host.js";
import { type CallRecord, recorder } from "./ollama.js";

const args = process.argv.slice(2);
const flag = (name: string) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : undefined;
};
const ONLY = flag("only")?.split(",");
const VARIANTS = flag("variants")?.split(",");
const REPS = Number(flag("reps") ?? 3);
const OUT = flag("out") ?? "benchmarks/live/results.jsonl";
const TAG = flag("tag") ?? "";

interface Variant {
  name: string;
  host: HostOptions;
  effort: "fast" | "thinking";
}

const VARIANT_DEFS: Variant[] = [
  { name: "bare", host: { builtins: "none" }, effort: "fast" },
  { name: "kallam", host: { builtins: "kallam" }, effort: "fast" },
  { name: "thinking", host: { builtins: "none", think: true, plan: true }, effort: "thinking" },
  { name: "large-prompt", host: { builtins: "none", largePrompt: true }, effort: "fast" },
  { name: "kallam-shared", host: { builtins: "kallam", shared: true }, effort: "fast" },
  { name: "kallam-local", host: { builtins: "kallam", shared: true, noRouter: true }, effort: "fast" },
  {
    name: "kallam-local-notes",
    host: { builtins: "kallam", shared: true, noRouter: true, turnNotes: true },
    effort: "fast",
  },
  { name: "api-bare", host: { builtins: "none", api: true }, effort: "fast" },
  { name: "api-kallam", host: { builtins: "kallam", api: true }, effort: "fast" },
  { name: "api-kallam-shared", host: { builtins: "kallam", api: true, shared: true }, effort: "fast" },
  {
    name: "api-kallam-ahead",
    host: { builtins: "kallam", api: true, shared: true, routeAhead: true, turnNotes: true },
    effort: "fast",
  },
];

export interface TurnRow {
  tag: string;
  scenario: string;
  variant: string;
  rep: number;
  turn: number;
  label: string;
  /** first token, tool status, thinking or narration: anything the user sees */
  firstVisibleMs: number | null;
  firstStatusMs: number | null;
  firstThinkingMs: number | null;
  firstAnswerTokenMs: number | null;
  /** the stream ended: the user has the answer (or the pause question) */
  doneMs: number;
  /** turn hooks and titles finished too */
  settledMs: number;
  paused: boolean;
  mainCalls: number;
  auxCalls: number;
  promptTokens: number;
  uncachedTokens: number;
  maxPromptTokens: number;
  prefillMs: number;
  decodeTokens: number;
  decodeMs: number;
  /** main-call time spent waiting for another request on the model */
  queueMs: number;
  auxBeforeDoneMs: number;
  auxAfterDoneMs: number;
  toolMs: number;
  engineMs: number;
  answerChars: number;
  answer: string;
  calls: (CallRecord & { phase: string })[];
  timing: Record<string, unknown> | null;
  error?: string;
}

const now = () => recorder.now();

/** Wall time a call spent not computing: waiting behind another request, plus HTTP and parsing. */
function queued(c: CallRecord): number {
  return Math.max(0, c.end - c.start - c.promptMs - c.evalMs - c.loadMs);
}

async function measure(
  runtime: AgentRuntime,
  input: Record<string, unknown> | Resume | null,
  config: Record<string, unknown>,
  meta: { scenario: string; variant: string; rep: number; turn: number; label: string },
  options: { settle?: boolean } = {},
): Promise<TurnRow> {
  recorder.reset();
  recorder.seed = 1000 * meta.rep + meta.turn;
  let firstVisible: number | null = null;
  let firstStatus: number | null = null;
  let firstThinking: number | null = null;
  let firstAnswer: number | null = null;
  let answer = "";
  let timing: Record<string, unknown> | null = null;
  let error: string | undefined;
  const seen = (t: number) => (firstVisible ??= t);
  try {
    for await (const [kind, payload] of runtime.stream(input, config as never)) {
      const t = now();
      if (kind === "token") {
        firstAnswer ??= t;
        seen(t);
        answer += String(payload);
      } else if (kind === "custom") {
        const e = payload as Record<string, unknown>;
        if (e.type === "tool_status") {
          firstStatus ??= t;
          seen(t);
        } else if (e.type === "thinking") {
          firstThinking ??= t;
          seen(t);
        } else if (e.type === "reasoning") seen(t);
        else if (e.type === "run_timing") timing = e as Record<string, unknown>;
      }
    }
  } catch (err) {
    error = String(err);
  }
  const done = now();
  if (options.settle !== false) await runtime.settled(120);
  const settled = now();
  const state = await runtime.getState(config as never);
  const calls = recorder.calls.map((c) => ({ ...c, phase: c.start < done ? "turn" : "after" }));
  const main = calls.filter((c) => c.label === "main");
  const aux = calls.filter((c) => c.label !== "main");
  const auxSpan = (cs: typeof calls, before: boolean) =>
    cs.reduce((n, c) => {
      const lo = before ? c.start : Math.max(c.start, done);
      const hi = before ? Math.min(c.end, done) : c.end;
      return n + Math.max(0, hi - lo);
    }, 0);
  const t = (timing ?? {}) as Record<string, number>;
  return {
    tag: TAG,
    ...meta,
    firstVisibleMs: firstVisible,
    firstStatusMs: firstStatus,
    firstThinkingMs: firstThinking,
    firstAnswerTokenMs: firstAnswer,
    doneMs: done,
    settledMs: settled,
    paused: state.pending !== null,
    mainCalls: main.length,
    auxCalls: aux.length,
    promptTokens: main.reduce((n, c) => n + c.promptTokens, 0),
    uncachedTokens: main.reduce((n, c) => n + c.promptTokens - c.cachedTokens, 0),
    maxPromptTokens: Math.max(0, ...main.map((c) => c.promptTokens)),
    prefillMs: main.reduce((n, c) => n + c.promptMs, 0),
    decodeTokens: main.reduce((n, c) => n + c.evalTokens, 0),
    decodeMs: main.reduce((n, c) => n + c.evalMs, 0),
    queueMs: main.reduce((n, c) => n + queued(c), 0),
    auxBeforeDoneMs: auxSpan(aux, true),
    auxAfterDoneMs: auxSpan(aux, false),
    toolMs: t.tool_ms ?? 0,
    engineMs: (t.engine_ms ?? 0) + (t.host_ms ?? 0) + (t.checkpoint_ms ?? 0) + (t.unattributed_ms ?? 0),
    answerChars: answer.length,
    answer: answer.slice(0, 600),
    calls,
    timing,
    error,
  };
}

interface Ctx {
  variant: Variant;
  rep: number;
  out: (row: TurnRow) => void;
}

function fresh(variant: Variant, extra: Partial<HostOptions> = {}) {
  const built = buildHost({ ...variant.host, ...extra });
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host: built.host, results: new MemoryResultStore() });
  return { runtime, ...built };
}

let threadSeq = 0;
function config(variant: Variant, extra: Record<string, unknown> = {}) {
  threadSeq += 1;
  return {
    configurable: {
      thread_id: `live-${Date.now()}-${threadSeq}`,
      user_id: "bench",
      effort: variant.effort,
      assistant_message_id: `m${threadSeq}`,
      ...extra,
    },
  };
}

async function chat(
  ctx: Ctx,
  scenario: string,
  turns: string[],
  hostExtra: Partial<HostOptions> = {},
  options: { settle?: boolean } = {},
) {
  const { runtime } = fresh(ctx.variant, hostExtra);
  const cfg = config(ctx.variant);
  for (const [i, text] of turns.entries()) {
    const row = await measure(
      runtime,
      { messages: [new HumanMessage(text)] },
      cfg,
      { scenario, variant: ctx.variant.name, rep: ctx.rep, turn: i + 1, label: text.slice(0, 60) },
      options,
    );
    ctx.out(row);
  }
  await runtime.settled(120);
}

const CONVERSATION = [
  "What is the monthly base rent in the lease?",
  "And the service charge?",
  "Which rent invoices for 2026 are unpaid or only part paid?",
  "Add those up for me: what is outstanding in total?",
  "Why did the tenant stop paying?",
  "Was the landlord actually responsible for the heating under the lease?",
  "What did the heating contractor find?",
  "Is the tenant's insurance compliant with the lease?",
  "What was offered at the July meeting?",
  "If the tenant accepted that offer, how much would they need to pay by 31 August? Use the outstanding total you found.",
  "Summarize where the dispute stands in five bullet points.",
  "Draft a three-sentence reply from the tenant to the landlord's demand letter.",
];

/** A finished earlier conversation of `turns` question/search/answer rounds, ~1.1k tokens each. */
function seededHistory(turns: number): BaseMessage[] {
  const out: BaseMessage[] = [];
  const topics = [
    "rent",
    "service charge",
    "late payment",
    "insurance",
    "repairs",
    "termination",
    "deposit",
    "heating",
  ];
  for (let i = 0; i < turns; i++) {
    const topic = topics[i % topics.length]!;
    out.push(new HumanMessage(`Earlier question ${i + 1}: what does the lease say about ${topic}?`));
    out.push(
      new AIMessage({
        content: "",
        tool_calls: [{ name: "search_documents", args: { query: topic }, id: `seed${i}`, type: "tool_call" }],
      }),
    );
    out.push(
      new ToolMessage({
        content: `[Document 1, Page ${(i % 5) + 1}] Commercial Lease Agreement\n` + "Clause text. ".repeat(250),
        tool_call_id: `seed${i}`,
        name: "search_documents",
      }),
    );
    out.push(
      new AIMessage(
        `On ${topic}: the lease covers it in its clauses; see [Document 1, Page ${(i % 5) + 1}]. ` +
          "Detail. ".repeat(60),
      ),
    );
  }
  return out;
}

const SCENARIOS: Record<string, (ctx: Ctx) => Promise<void>> = {
  greeting: (ctx) => chat(ctx, "greeting", ["Hi! What can you help me with on this case?"]),
  general: (ctx) =>
    chat(ctx, "general", [
      "In two sentences, what is a security deposit for in a commercial lease? No need to look at the documents.",
    ]),
  lookup: (ctx) => chat(ctx, "lookup", ["What is the monthly base rent under the lease?"]),
  multistep: (ctx) =>
    chat(ctx, "multistep", [
      "How much rent is outstanding right now in total, and is the tenant already in default under the lease after the landlord's demand? Show the total.",
    ]),
  parallel: (ctx) =>
    chat(ctx, "parallel", [
      "Compare the termination notice periods in the lease and in the cleaning services agreement.",
    ]),
  bigread: (ctx) =>
    chat(ctx, "bigread", ["Read the whole lease (document 1) and list every numbered clause with a one-line summary."]),
  pause: async (ctx) => {
    const { runtime } = fresh(ctx.variant);
    const cfg = config(ctx.variant);
    const meta = { scenario: "pause", variant: ctx.variant.name, rep: ctx.rep };
    ctx.out(
      await measure(
        runtime,
        {
          messages: [
            new HumanMessage(
              "Email Lukas Brandt at Meridian that we will pay the July balance by Friday. Keep it to two sentences and send it.",
            ),
          ],
        },
        cfg,
        { ...meta, turn: 1, label: "ask to send (until the confirmation question)" },
      ),
    );
    const state = await runtime.getState(cfg as never);
    if (state.pending !== null)
      ctx.out(await measure(runtime, new Resume("yes"), cfg, { ...meta, turn: 2, label: "resume after yes" }));
  },
  helper: (ctx) =>
    chat(ctx, "helper", [
      "Use the helper to go through all the documents for anything about the heating system and report the dates of each failure and repair. Then give me the list.",
    ]),
  background: (ctx) =>
    chat(ctx, "background", [
      "Start a background helper job that checks every document for insurance obligations and whether they are met. While it runs, tell me the deposit amount.",
    ]),
  conversation: (ctx) => chat(ctx, "conversation", CONVERSATION),
  /** The user sends the next message the moment the answer ends. */
  rapid: (ctx) => chat(ctx, "rapid", CONVERSATION.slice(0, 6), {}, { settle: false }),
  compaction: (ctx) =>
    chat(ctx, "compaction", CONVERSATION.slice(0, 8), {
      limits: new EngineLimits({ maxToolCalls: 25, compactThresholdTokens: 6000, keepTokens: 2500 }),
    }),
  "long-history": async (ctx) => {
    const { runtime } = fresh(ctx.variant);
    const cfg = config(ctx.variant, { prompt_nonce: `lh-${Date.now()}` });
    const questions = [
      "Given all that, what is the single biggest risk for the tenant right now?",
      "And what should they do first?",
      "What is the monthly base rent again?",
    ];
    for (const [i, q] of questions.entries()) {
      const input =
        i === 0 ? { messages: [...seededHistory(24), new HumanMessage(q)] } : { messages: [new HumanMessage(q)] };
      ctx.out(
        await measure(runtime, input, cfg, {
          scenario: "long-history",
          variant: ctx.variant.name,
          rep: ctx.rep,
          turn: i + 1,
          label: q.slice(0, 60),
        }),
      );
    }
  },
  /** A long chat reopened after the model lost its prompt cache: as is, with cold-turn eviction, and prewarmed while the user types. */
  reopen: async (ctx) => {
    for (const mode of ["plain", "evict", "prewarm"] as const) {
      const evict = mode !== "plain";
      const threads = new MemoryThreadStore();
      const results = new MemoryResultStore();
      const first = buildHost({ ...ctx.variant.host });
      const cfg = config(ctx.variant, { prompt_nonce: `first-${Date.now()}` });
      const scenario = mode === "plain" ? "reopen" : `reopen-${mode}`;
      const seed = createAgentRuntime(threads, { host: first.host, results });
      ctx.out(
        await measure(
          seed,
          {
            messages: [
              ...seededHistory(24),
              new HumanMessage("Given all that, what is the single biggest risk for the tenant right now?"),
            ],
          },
          cfg,
          {
            scenario,
            variant: ctx.variant.name,
            rep: ctx.rep,
            turn: 1,
            label: "first open (fresh thread)",
          },
        ),
      );
      const later = buildHost({
        ...ctx.variant.host,
        limits: new EngineLimits({ maxToolCalls: 25, restAfterSeconds: evict ? 0 : null }),
      });
      const runtime = createAgentRuntime(threads, { host: later.host, results });
      const reopened = { configurable: { ...cfg.configurable, prompt_nonce: `n${Date.now()}` } };
      for (const [i, q] of ["What should the tenant do first?", "What is the monthly base rent again?"].entries()) {
        if (mode === "prewarm" && i === 0) {
          recorder.reset();
          const warmed = await runtime.prewarm(reopened as never);
          const call = recorder.calls.find((c) => c.label === "prewarm");
          console.log(
            `  prewarm ${warmed ? "sent" : "skipped"}: ${call ? `${call.promptTokens} tokens (${call.cachedTokens} cached) in ${Math.round(call.end - call.start)} ms` : "no call"}`,
          );
        }
        ctx.out(
          await measure(runtime, { messages: [new HumanMessage(q)] }, reopened, {
            scenario,
            variant: ctx.variant.name,
            rep: ctx.rep,
            turn: i + 2,
            label: i === 0 ? "reopened, cache lost" : "next turn",
          }),
        );
      }
    }
  },
  multiagent: async (ctx) => {
    const a = fresh(ctx.variant, { helper: false });
    const b = fresh(ctx.variant, { helper: false });
    const cfgA = config(ctx.variant);
    const cfgB = config(ctx.variant);
    let message =
      "You are negotiating for the LANDLORD, Meridian. Open with your proposal to the tenant's side to settle the rent arrears and the heating issue. Use the documents for figures. Reply in at most 4 sentences, addressed to the tenant's counsel.";
    for (let round = 1; round <= 4; round++) {
      for (const [side, agent, cfg, who] of [
        ["landlord", a, cfgA, "LANDLORD"],
        ["tenant", b, cfgB, "TENANT"],
      ] as const) {
        const prefix =
          round === 1 && side === "tenant"
            ? "You are negotiating for the TENANT, Brightline. Reply to the landlord's counsel in at most 4 sentences, using the documents for figures. Their message:\n\n"
            : round === 1
              ? ""
              : `Counsel for the other side wrote (you act for the ${who}; reply in at most 4 sentences):\n\n`;
        const row = await measure(agent.runtime, { messages: [new HumanMessage(prefix + message)] }, cfg, {
          scenario: "multiagent",
          variant: ctx.variant.name,
          rep: ctx.rep,
          turn: (round - 1) * 2 + (side === "landlord" ? 1 : 2),
          label: `${side} round ${round}`,
        });
        ctx.out(row);
        message = row.answer || "(no reply)";
      }
    }
  },
};

const MATRIX: Record<string, { scenarios: string[]; reps?: number }> = {
  bare: {
    scenarios: [
      "greeting",
      "general",
      "lookup",
      "multistep",
      "parallel",
      "bigread",
      "pause",
      "helper",
      "background",
      "conversation",
      "rapid",
      "long-history",
      "reopen",
      "multiagent",
    ],
  },
  kallam: {
    scenarios: ["greeting", "lookup", "multistep", "parallel", "bigread", "conversation", "rapid", "compaction"],
  },
  "kallam-shared": {
    scenarios: [
      "greeting",
      "lookup",
      "multistep",
      "parallel",
      "bigread",
      "conversation",
      "rapid",
      "compaction",
      "background",
    ],
  },
  "kallam-local": { scenarios: ["greeting", "lookup", "bigread", "conversation", "rapid"] },
  "kallam-local-notes": { scenarios: ["greeting", "lookup", "bigread", "conversation", "rapid"] },
  thinking: { scenarios: ["greeting", "lookup", "multistep"], reps: 3 },
  "large-prompt": { scenarios: ["greeting", "lookup"] },
  "api-bare": {
    scenarios: [
      "greeting",
      "general",
      "lookup",
      "multistep",
      "parallel",
      "bigread",
      "pause",
      "helper",
      "background",
      "conversation",
      "rapid",
      "long-history",
      "reopen",
      "multiagent",
    ],
  },
  "api-kallam": {
    scenarios: ["greeting", "lookup", "multistep", "parallel", "bigread", "conversation", "rapid", "compaction"],
  },
  "api-kallam-shared": { scenarios: ["greeting", "lookup", "bigread", "conversation", "rapid", "background"] },
  "api-kallam-ahead": { scenarios: ["greeting", "lookup", "bigread", "conversation", "rapid", "background"] },
};

const SINGLE_RUN = new Set(["conversation", "rapid", "compaction", "long-history", "reopen", "multiagent"]);

async function warm(): Promise<void> {
  const variant = VARIANT_DEFS.find((v) => !VARIANTS || VARIANTS.includes(v.name))!;
  const { runtime } = fresh(variant);
  await runtime.invoke({ messages: [new HumanMessage("Say ready.")] }, config(variant) as never);
}

async function main(): Promise<void> {
  if (!args.includes("--append")) writeFileSync(OUT, "");
  const out = (row: TurnRow) => {
    appendFileSync(OUT, JSON.stringify(row) + "\n");
    const f = (n: number | null) => (n === null ? "   -  " : (n / 1000).toFixed(2).padStart(6));
    console.log(
      `${row.variant.padEnd(12)} ${row.scenario.padEnd(13)} r${row.rep} t${String(row.turn).padStart(2)} ` +
        `visible ${f(row.firstVisibleMs)} answer ${f(row.firstAnswerTokenMs)} done ${f(row.doneMs)} settled ${f(row.settledMs)} ` +
        `calls ${row.mainCalls}+${row.auxCalls} prompt ${String(row.maxPromptTokens).padStart(6)} queue ${f(row.queueMs)}` +
        (row.paused ? " PAUSED" : "") +
        (row.error ? ` ERROR ${row.error.slice(0, 120)}` : ""),
    );
  };
  await warm();
  for (const variant of VARIANT_DEFS) {
    if (VARIANTS && !VARIANTS.includes(variant.name)) continue;
    const plan = MATRIX[variant.name]!;
    for (const scenario of plan.scenarios) {
      if (ONLY && !ONLY.includes(scenario)) continue;
      const reps = SINGLE_RUN.has(scenario) ? 1 : (plan.reps ?? REPS);
      for (let rep = 1; rep <= reps; rep++) await SCENARIOS[scenario]!({ variant, rep, out });
    }
  }
}

await main();
