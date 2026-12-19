// The conformance cases (SPEC §13): the engine's behaviour as data, shared with the Python package.
// `runCase` runs one case on this engine and returns what it did in the shape of the case's
// `expect`; a conforming engine reproduces every `expect` exactly.

import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { Attachments } from "../attachments.js";
import { type Browser, BrowserError, browserModule, type PageView } from "../browser.js";
import { AuxModel } from "../aux-model.js";
import { CachedDocuments, CitationFormat, finalizeAnswer, SourceCollector, type SourceRow } from "../citations.js";
import { ModelClassifier } from "../classify.js";
import { approved } from "../confirm.js";
import { cleanSchema } from "../context-window.js";
import type { Configurable } from "../context.js";
import { ModelDigester } from "../digest.js";
import {
  applyEdit,
  type Compose,
  type DraftEdit,
  DraftError,
  type DraftInfo,
  type DraftVersion,
  draftingModule,
  exportDraft,
  PostgresDraftStore,
  SqliteDraftStore,
} from "../drafting.js";
import { ModelEnhancer } from "../enhancer.js";
import { FollowUps } from "../followups.js";
import { BulkRule, ExposureGuard, hostOf, type TurnExposure, wrapDigest } from "../guard.js";
import { segment, starterPrompts } from "../helpers.js";
import { Signal, withScope, yieldNow } from "../engine-context.js";
import { createAgentRuntime } from "../graph.js";
import {
  type Answers,
  Choice,
  type Classifier,
  type EngineHostFields,
  EngineLimits,
  type EngineLimitsFields,
  type EngineTool,
  type Enhancement,
  type Exposure,
  type FinishedTurn,
  type PromptEnhancer,
  type ResultDigester,
  type Summarizer,
  type ToolGuard,
  ToolPolicy,
  type ToolPolicyFields,
  type ToolProvider,
  type ToolRequest,
  type TurnHook,
  type TurnRouter,
  YesNo,
} from "../host.js";
import { NarrowCallRule } from "../loops.js";
import {
  checkHop,
  DEFAULT_MCP_POLICY,
  discover,
  type Hop,
  type McpNetwork,
  type McpPolicy,
  type McpReply,
  McpUrlBlocked,
  toolMetadata,
  uniqueSlugs,
} from "../mcp.js";
import { Guide, guidanceModule, describe as describeGuides } from "../guidance.js";
import {
  InMemoryMemoryStore,
  knownMemories,
  type MemoryEntry,
  memoryModule,
  type NewMemory,
  recallDescription,
  saveMemories,
  type Scope,
  storeDescription,
} from "../memories.js";
import { type Recordings, type Transcriber, transcriptionModule } from "../speech.js";
import { VoiceRelay, voiceSessionConfig, type VoiceToolDefinition } from "../voice.js";
import { DEFAULT_KINDS, MemoryExtractor, memoryKey } from "../memory-extract.js";
import { TurnNotes } from "../turn-notes.js";
import { fromJson, type MessageJson, toJson } from "../messages.js";
import { describeGroups, ModularTools, moduleOf, ToolModule } from "../modules.js";
import { formatPlanBlock, planModule } from "../plan.js";
import type * as FilesModule from "../files/index.js";
import { errorText, pyCollapse, pyFloatRepr, pyFormat, pyJsonDumps, pyLen, pyStr } from "../py.js";
import { MemoryResultStore, type ResultStore } from "../results.js";
import { CodeLimits, codeModule, type CodeResult, type Sandbox } from "../code/core.js";
import { INPUT_FILE, type MadeCapability, type MadeTool, toolmakerModule } from "../code/toolmaker.js";
import { ClassifierRouter, escalationModule } from "../router.js";
import { type AgentRuntime, interrupt, Resume, type RunInput } from "../runtime.js";
import {
  fuseRankings,
  ModelReranker,
  PageIndex,
  pagePassages,
  type PageRef,
  type RerankCandidate,
  type Reranker,
  type RerankResult,
  searchWords,
  SqliteMemoryStore,
} from "../search.js";
import {
  type Extraction,
  GraphExtractor,
  knowledgeModule,
  PostgresGraphStore,
  SqliteGraphStore,
} from "../knowledge.js";
import type { PgPool } from "../pg.js";
import { SheetTables, type SheetSource, showValue, SpreadsheetQueryError, spreadsheetModule } from "../spreadsheets.js";
import { SubAgent, subagent } from "../subagents.js";
import {
  type PageImage,
  PageReader,
  PostgresVisualStore,
  SqliteVisualStore,
  VisionError,
  visionModule,
} from "../vision.js";
import { ModelSummarizer } from "../summary.js";
import { type OutputSchema, Task, TaskSession } from "../task.js";
import {
  makeHost,
  RecordingPlanStore,
  RecordingRunStore,
  ScriptedChatModel,
  StaticModels,
  StaticPrompts,
} from "../testing.js";
import { THINKING_KEY } from "../thinking.js";
import { MemoryThreadStore, type ThreadStore } from "../threads.js";
import { Titles } from "../titles.js";
import { SCRATCHPAD } from "../tools/index.js";
import { createStopJobTool } from "../tools/stop-job.js";
import { Price } from "../usage.js";
import { ModelSearch, type ModelSearchKind } from "../model-search.js";
import { PAGE_CHARS, type SearchResult, type SiteApproval, siteOf, type WebSearch, webModule } from "../web.js";

export const THREAD_ID = "t";
export const MAIN_MODEL = "scripted";
/** Diagnostics whose fields are timings; not part of the contract. */
const UNCHECKED_EVENTS = new Set(["context_window", "run_timing", "model_call"]);
/** Ids the engine or the client mints (uuids, queue entries). */
const MINTED_KEYS = new Set(["stepId", "parentStepId", "messageId", "runId"]);

export type Case = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
type Json = Record<string, unknown>;

/** What the case's turn hooks, memory, titles and `onUsage` received. */
interface Recorded {
  turns: Json[];
  memories: Json[];
  titles: string[];
  usage: Json[];
  escalations: string[];
  followups: string[][];
  codeRuns: Json[];
  toolmakerRuns: Json[];
  madeTools: MadeTool[];
  madeCapabilities: MadeCapability[] | null;
  transcribed: string[];
  memoryStore?: InMemoryMemoryStore;
  webRequests: string[];
  webSearches: string[];
  webSites: string[];
  modelSearchRequests: Json[];
  webProgress: Json[];
  webUsage: Json[];
  browserActions: Json[];
  browserSites: string[];
}

/** Returns the case's results in order, the last repeated, and records what it was given. */
function scriptedSandbox(results: Json[], recorded: Recorded): Sandbox {
  return {
    run(language, code, _limits, files) {
      const given = [...(files ?? [])];
      recorded.codeRuns.push({
        language,
        code,
        ...(given.length ? { files: Object.fromEntries(given.map(([name, data]) => [name, data.length])) } : {}),
      });
      return Promise.resolve(caseResult(results[Math.min(recorded.codeRuns.length, results.length) - 1] as Json));
    },
  };
}

function caseResult(result: Json): CodeResult {
  return {
    status: result.status as string,
    exitCode: (result.exit_code as number | null | undefined) ?? null,
    stdout: (result.stdout as string | undefined) ?? "",
    stderr: (result.stderr as string | undefined) ?? "",
    truncated: (result.truncated as boolean | undefined) ?? false,
  };
}

function caseLimits(limits: Json = {}): CodeLimits {
  return new CodeLimits({
    seconds: limits.seconds as number | undefined,
    memoryMb: limits.memory_mb as number | undefined,
    outputBytes: limits.output_bytes as number | undefined,
    codeChars: limits.code_chars as number | undefined,
    inputFiles: limits.input_files as number | undefined,
    inputBytes: limits.input_bytes as number | undefined,
  });
}

/** Like `scriptedSandbox`, recording the text of each run's input. */
function toolmakerSandbox(results: Json[], recorded: Recorded): Sandbox {
  return {
    run(language, code, _limits, files) {
      const input = new TextDecoder().decode(files!.get(INPUT_FILE));
      recorded.toolmakerRuns.push({ language, code, input });
      const runs = recorded.toolmakerRuns.length;
      return Promise.resolve(caseResult(results[Math.min(runs, results.length) - 1] as Json));
    },
  };
}

/** Gives the transcript the case has for the audio's text, or raises the case's error. */
function scriptedTranscriber(spec: Json, recorded: Recorded): Transcriber {
  return {
    transcribe(audio) {
      const heard = new TextDecoder().decode(audio);
      recorded.transcribed.push(heard);
      if ("error" in spec) return Promise.reject(new Error(spec.error as string));
      const transcripts = (spec.transcripts as Record<string, string> | undefined) ?? {};
      return Promise.resolve(Object.hasOwn(transcripts, heard) ? transcripts[heard]! : "");
    },
  };
}

function caseToolmakerModule(spec: Json, recorded: Recorded) {
  recorded.madeTools = [...((spec.tools as MadeTool[] | undefined) ?? [])];
  const withCapabilities = Array.isArray(spec.capabilities);
  if (withCapabilities) recorded.madeCapabilities = [...(spec.capabilities as MadeCapability[])];
  const guides = Object.fromEntries(
    Object.entries((spec.guides as Record<string, Json> | undefined) ?? {}).map(([name, g]) => [
      name,
      new Guide(g.description as string, g.text as string),
    ]),
  );
  return toolmakerModule(
    toolmakerSandbox(spec.results as Json[], recorded),
    {
      list: () => [...recorded.madeTools],
      save: (_configurable, made) => {
        recorded.madeTools = [...recorded.madeTools.filter((t) => t.name !== made.name), made];
      },
    },
    {
      capabilities: withCapabilities
        ? {
            list: () => [...recorded.madeCapabilities!],
            save: (_configurable, made) => {
              recorded.madeCapabilities = [...recorded.madeCapabilities!.filter((c) => c.name !== made.name), made];
            },
          }
        : null,
      guides,
      making: spec.making as boolean | undefined,
      approve: spec.approve as boolean | undefined,
      maxTools: spec.max_tools as number | undefined,
      maxCapabilities: spec.max_capabilities as number | undefined,
      languages: spec.languages as string[] | undefined,
      limits: caseLimits(spec.limits as Json | undefined),
      reserved: (spec.reserved as string[] | undefined) ?? [],
    },
  );
}

function caseRecordings(recordings: Json[]): Recordings {
  return {
    list: () => recordings.map((r) => ({ id: r.id as string, title: r.title as string })),
    audio: (_configurable, id) => {
      const audio = recordings.find((r) => r.id === id)?.audio as string | null | undefined;
      return Promise.resolve(audio == null ? null : new TextEncoder().encode(audio));
    },
  };
}

/**
 * Per case: the thread store tools enqueue to, calls held until a `release` action, the request
 * the tools were last built for, and what the plug-ins recorded.
 */
interface CaseState {
  threads: ThreadStore | null;
  holds: Map<string, Signal[]>;
  built: ToolRequest | null;
  recorded: Recorded;
}

const snake = (key: string) => key.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());

function camelKeys<T>(record: Record<string, unknown> | undefined): T {
  return Object.fromEntries(Object.entries(record ?? {}).map(([k, v]) => [snake(k), v])) as T;
}

function paramSchema(kind: string, name: string): z.ZodTypeAny {
  switch (kind) {
    case "string":
      return z.string().describe(name);
    case "integer":
      return z.coerce.number().int().describe(name);
    case "number":
      return z.coerce.number().describe(name);
    case "boolean":
      return z.boolean().describe(name);
    case "array":
      return z.array(z.any()).describe(name);
    default:
      throw new Error(`unknown parameter type ${kind}`);
  }
}

function fields(params: Record<string, string>): Record<string, z.ZodTypeAny> {
  return Object.fromEntries(Object.entries(params).map(([name, kind]) => [name, paramSchema(kind, name)]));
}

function scriptedTool(spec: Json, state: CaseState): EngineTool {
  const outputs = [...((spec.results as string[] | undefined) ?? [])];
  const params = (spec.params as Record<string, string> | undefined) ?? {};
  let calls = 0;
  const render = (name: string, value: unknown) =>
    params[name] === "number" && typeof value === "number" ? pyFloatRepr(value) : pyStr(value);
  return tool(
    async (input: Json) => {
      calls += 1;
      const args: Json = { ...input };
      if ("enqueue" in spec && state.threads !== null) {
        await state.threads.enqueue(THREAD_ID, { id: `i${calls}`, message: spec.enqueue });
      }
      if (spec.stall) await new Promise<never>(() => undefined);
      if (spec.hold) await held(state, spec.name as string);
      if ("retrieve" in spec && state.built?.retrievedContext) {
        const item = spec.retrieve as Json;
        state.built.retrievedContext.register(item.key as string, {
          kind: item.kind as string,
          label: item.label as string,
        });
      }
      if ("error" in spec) throw new Error(spec.error as string);
      if ("pause" in spec) {
        args.answer = interrupt({ type: "input_request", prompt: pyFormat(spec.pause as string, args, render) });
      }
      if ("parts" in spec) return (spec.parts as Json[]).map((p) => ({ ...p }));
      const template = outputs.length ? outputs[Math.min(calls, outputs.length) - 1]! : (spec.result as string);
      return pyFormat(template, args, render);
    },
    {
      name: spec.name as string,
      description: (spec.description as string | undefined) || (spec.name as string),
      schema: z.object(fields(params)),
    },
  ) as unknown as EngineTool;
}

/** Waits under `name` until a `release` action lets it go. */
async function held(state: CaseState, name: string): Promise<void> {
  const gate = new Signal();
  state.holds.set(name, [...(state.holds.get(name) ?? []), gate]);
  await gate.wait();
}

/** The case's replies in order; one with `hold` is kept back until a `release` action names it. */
class CaseChatModel extends ScriptedChatModel {
  private readonly holds: (string | null)[];

  constructor(
    replies: Json[],
    private readonly state: CaseState,
  ) {
    super({ responses: replies.map(reply) });
    this.holds = replies.map((spec) => (spec.hold as string | undefined) ?? null);
  }

  override async _generate(
    ...call: Parameters<ScriptedChatModel["_generate"]>
  ): ReturnType<ScriptedChatModel["_generate"]> {
    const name = this.holds.shift() ?? null;
    const result = await super._generate(...call);
    if (name !== null) await held(this.state, name);
    return result;
  }
}

function reply(spec: Json): AIMessage | Error {
  if ("error" in spec) return new Error(spec.error as string);
  const usage = spec.usage as { input_tokens: number; output_tokens: number } | undefined;
  return new AIMessage({
    ...(usage
      ? {
          usage_metadata: {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            total_tokens: usage.input_tokens + usage.output_tokens,
          },
        }
      : {}),
    content: (spec.content as string | undefined) ?? "",
    tool_calls: ((spec.tool_calls as Json[] | undefined) ?? []).map((c) => ({
      name: c.name as string,
      args: (c.args as Json | undefined) ?? {},
      id: c.id as string,
      type: "tool_call" as const,
    })),
    invalid_tool_calls: ((spec.invalid_tool_calls as Json[] | undefined) ?? []).map((c) => ({
      type: "invalid_tool_call" as const,
      error: "bad JSON",
      ...c,
    })),
    additional_kwargs: spec.thinking ? { [THINKING_KEY]: spec.thinking } : {},
  });
}

class ByModel extends StaticModels {
  readonly prewarms: Json[] = [];

  constructor(
    model: BaseChatModel,
    modelName: string,
    private readonly others: Record<string, BaseChatModel>,
    private readonly window: number | null = null,
  ) {
    super(model, modelName);
  }

  override chatModel(modelId: string): BaseChatModel {
    return this.others[modelId] ?? this.model;
  }

  contextWindow(): number | null {
    return this.window;
  }

  prewarm(_modelId: string, effort: string, messages: BaseMessage[], tools: Record<string, unknown>[]): Promise<void> {
    this.prewarms.push({
      effort,
      tools: tools.map((t) => (t as { function: { name: string } }).function.name),
      messages: messages.map(messageJson),
    });
    return Promise.resolve();
  }
}

class CaseMemory {
  folded = 0;

  constructor(private readonly prompts: StaticPrompts) {}

  absorb(_configurable: Configurable, _store: unknown, dropped: BaseMessage[]): Promise<boolean> {
    this.folded += dropped.length;
    this.prompts.memory = `Memory: ${this.folded} earlier messages folded.`;
    return Promise.resolve(true);
  }
}

class CaseEnhancer implements PromptEnhancer {
  constructor(private readonly spec: Json) {}

  propose(): Promise<Enhancement> {
    return Promise.resolve({
      needsEnhancement: true,
      enhancedPrompt: this.spec.proposal as string,
      rationale: (this.spec.rationale as string | undefined) ?? "",
    });
  }
}

/** Gates the listed tools behind one confirmation; `{approved}` answers it. */
class CaseGuard implements ToolGuard {
  constructor(private readonly spec: Json) {}

  exposure(_calls: unknown, _configurable: unknown, _messages: unknown, options: { contentSeen: boolean }): Exposure {
    return { tainted: options.contentSeen };
  }

  gated(name: string): boolean {
    return (this.spec.gated as string[]).includes(name);
  }

  gate(name: string, args: Json): [string, string, string] {
    return [
      (this.spec.title as string | undefined) ?? "Allow this action?",
      pyFormat(this.spec.prompt as string, { name, ...args }),
      (this.spec.declined as string | undefined) ?? "The user declined this action.",
    ];
  }

  confirm(toolCallId: string, title: string, prompt: string): Promise<[boolean, string]> {
    const answer = interrupt({ type: "input_request", title, prompt, tool_call_id: toolCallId });
    if (answer && typeof answer === "object" && !Array.isArray(answer)) {
      const a = answer as Json;
      return Promise.resolve([Boolean(a.approved), String(a.response || "")]);
    }
    return Promise.resolve([false, answer ? pyStr(answer) : ""]);
  }

  wrap(name: string, result: unknown, options: { external: boolean }): unknown {
    const template = this.spec.wrap as string | undefined;
    if (!template || typeof result !== "string") return result;
    if (!(options.external || this.isContentTool(name))) return result;
    return pyFormat(template, { text: result });
  }

  isContentTool(name: string): boolean {
    return ((this.spec.content_tools as string[] | undefined) ?? []).includes(name);
  }
}

class CaseDigester implements ResultDigester {
  digest(toolName: string, _args: Json, _content: string, question: string): Promise<string> {
    return Promise.resolve(`Digest of ${toolName} for: ${question}`);
  }
}

/** The scripted summary: the prior one, then how many messages this compaction folded. */
function folded(prior: string, dropped: BaseMessage[]): Promise<string> {
  return Promise.resolve(prior ? `${prior}; ${dropped.length} messages folded` : `${dropped.length} messages folded`);
}

class CaseSummarizer implements Summarizer {
  readonly heading = "## Earlier in this conversation";

  summarize(prior: string, dropped: BaseMessage[]): Promise<string | null> {
    return folded(prior, dropped);
  }
}

class TurnRecorder implements TurnHook {
  constructor(private readonly recorded: Recorded) {}

  afterTurn(turn: FinishedTurn): Promise<void> {
    this.recorded.turns.push({
      thread_id: turn.threadId,
      run_id: turn.runId,
      turn: turn.turn,
      question: turn.question,
      answer: turn.answer,
      content_seen: turn.contentSeen,
    });
    return Promise.resolve();
  }
}

/** Gives the scripted answers to the questions it is asked. */
class CaseClassifier implements Classifier {
  constructor(private readonly spec: Json) {}

  classify(_text: string, questions: Record<string, unknown>): Promise<Answers> {
    if ("error" in this.spec) return Promise.reject(new Error(this.spec.error as string));
    const answers = (this.spec.answers as Answers | undefined) ?? {};
    return Promise.resolve(
      Object.fromEntries(Object.keys(questions).flatMap((k) => (k in answers ? [[k, { ...answers[k] }]] : []))),
    );
  }
}

class CaseRouter implements TurnRouter {
  constructor(private readonly spec: Json) {}

  route() {
    if ("error" in this.spec) return Promise.reject(new Error(this.spec.error as string));
    return Promise.resolve({
      effort: this.spec.effort as string,
      rewrite: (this.spec.rewrite as "no" | "maybe" | undefined) ?? null,
    });
  }
}

function caseClassifier(spec: Json, aux: (id: unknown) => AuxModel): Classifier {
  return "model" in spec ? new ModelClassifier(aux(spec.model)) : new CaseClassifier(spec);
}

function exposureGuard(spec: Json, aux: (id: unknown) => AuxModel): ExposureGuard {
  return new ExposureGuard({
    contentFree: (spec.content_free as string[] | undefined) ?? [],
    outbound: (spec.outbound as string[] | undefined) ?? [],
    bulk: Object.fromEntries(
      Object.entries((spec.bulk as Record<string, [string, string, boolean?]> | undefined) ?? {}).map(([k, v]) => [
        k,
        new BulkRule(v[0], v[1], v[2] ?? false),
      ]),
    ),
    memoryTools: (spec.memory_tools as string[] | undefined) ?? [],
    describe: spec.describe
      ? (ids) =>
          ids.map((i) =>
            (typeof spec.describe === "string" ? spec.describe : "Document {id}: uploaded")
              .split("{id}")
              .join(String(i)),
          )
      : null,
    classifier: spec.classifier ? caseClassifier(spec.classifier as Json, aux) : null,
  });
}

function guardCheck(guard: ExposureGuard, check: Json): unknown {
  if ("exposure" in check) {
    const c = check.exposure as Json;
    const found = guard.exposure(
      (c.tool_calls as Json[] | undefined) ?? [],
      (c.configurable as Json | undefined) ?? {},
      ((c.messages as MessageJson[] | undefined) ?? []).map((m) => fromJson(m)),
      { contentSeen: Boolean(c.content_seen) },
    );
    return { tainted: found.tainted, seen_text: found.seenText, allowed_hosts: [...found.allowedHosts].sort() };
  }
  if ("gate" in check) {
    const c = check.gate as Json;
    const exposure: TurnExposure = {
      tainted: (c.tainted as boolean | undefined) ?? true,
      seenText: (c.seen_text as string | undefined) ?? "",
      allowedHosts: new Set((c.allowed_hosts as string[] | undefined) ?? []),
    };
    return guard.gate(c.tool as string, (c.args as Json | undefined) ?? {}, exposure, {
      outbound: Boolean(c.outbound),
    });
  }
  if ("wrap" in check) {
    const c = check.wrap as Json;
    return guard.wrap(c.tool as string, c.result, { external: Boolean(c.external), configurable: {}, cache: {} });
  }
  if ("host" in check) return hostOf(check.host as string);
  if ("wrap_digest" in check) {
    const c = check.wrap_digest as Json;
    return wrapDigest(c.digest as string, c.source as string);
  }
  if ("batch" in check) {
    const c = check.batch as Json;
    const raw = c.calls as Json[];
    const calls = raw.map((call, i) => ({
      name: call.tool as string,
      args: (call.args as Json | undefined) ?? {},
      id: `b${i}`,
      type: "tool_call" as const,
    }));
    const seen = c.seen ? [new ToolMessage({ content: c.seen as string, name: "case_search", tool_call_id: "s" })] : [];
    return withScope({ runLocal: new Map() }, () => {
      const exposure = guard.exposure(
        [],
        { web_allowed_hosts: (c.allowed_hosts as string[] | undefined) ?? [] },
        [...seen, new AIMessage({ content: "", tool_calls: calls })],
        { contentSeen: (c.tainted as boolean | undefined) ?? true },
      );
      const gates = calls.map((call, i) =>
        guard.gate(call.name, call.args, exposure, { outbound: Boolean(raw[i]!.outbound) }),
      );
      return { gates, offer: guard.allowableHosts() };
    });
  }
  throw new CaseError(`unknown guard check ${JSON.stringify(check)}`);
}

function caseEnhancer(spec: Json, aux: (id: unknown) => AuxModel): PromptEnhancer {
  if (!("model" in spec)) return new CaseEnhancer(spec);
  return new ModelEnhancer({
    model: aux(spec.model),
    rewriteAt: spec.rewrite_at as number | undefined,
    gate: "gate" in spec ? new YesNo(spec.gate as string) : null,
    context: "context" in spec ? () => spec.context as string : null,
  });
}

function caseRouter(spec: Json, classifier: Classifier | null | undefined): TurnRouter {
  if (!spec.classifier) return new CaseRouter(spec);
  return new ClassifierRouter({
    classifier: classifier!,
    criteria: spec.criteria as Record<string, string> | undefined,
    threshold: spec.threshold as number | undefined,
    upgradeOnly: spec.upgrade_only as boolean | undefined,
    rewriteAt: spec.rewrite_at as number | undefined,
    rewrite: "rewrite" in spec ? new YesNo(spec.rewrite as string) : null,
  });
}

class PlanPrompts extends StaticPrompts {
  override planBlock(plan: Record<string, unknown>[]): string {
    return formatPlanBlock(plan);
  }
}

/** The tool provider, remembering the request the tools were last built for. */
class Requests implements ToolProvider {
  constructor(
    private readonly inner: ToolProvider,
    private readonly state: CaseState,
  ) {}

  get policy(): ToolPolicy {
    return this.inner.policy;
  }

  set policy(policy: ToolPolicy) {
    this.inner.policy = policy;
  }

  tools(request: ToolRequest) {
    this.state.built = request;
    return this.inner.tools(request);
  }

  label(name: string, args: unknown): string {
    return this.inner.label(name, args);
  }

  newTurn(configurable: Configurable): void {
    this.inner.newTurn(configurable);
  }

  async deferredModule(name: string, request: ToolRequest): Promise<[string, string[]] | null> {
    return this.inner.deferredModule ? this.inner.deferredModule(name, request) : null;
  }
}

function caseTask(spec: Json, tools: Record<string, EngineTool>, extra: ToolModule[] = []): Task {
  const output = spec.output
    ? (z.object(fields(spec.output as Record<string, string>)) as unknown as OutputSchema)
    : null;
  return new Task({
    instructions: spec.instructions as string,
    modules: [
      moduleOf(
        "tools",
        ((spec.tools as string[] | undefined) ?? []).map((n) => tools[n]!),
      ),
      ...extra,
    ],
    model: (spec.model as string | undefined) ?? null,
    output,
    name: (spec.name as string | undefined) ?? "task",
    limits: spec.limits ? new EngineLimits(camelKeys<EngineLimitsFields>(spec.limits as Json)) : null,
    summarize: spec.summarize ? folded : null,
    moduleContext: Boolean(spec.module_context),
  });
}

/** The message as the thread document stores it (SPEC §6.3), less its generated id. */
export function messageJson(message: BaseMessage): Omit<MessageJson, "id"> {
  const { id: _id, ...rest } = toJson(message);
  return rest;
}

export function eventJson(event: Json): Json {
  return Object.fromEntries(Object.entries(event).filter(([k]) => !MINTED_KEYS.has(k)));
}

function calls(model: ScriptedChatModel): Json[] {
  if (model.callBindings.length !== model.calls.length) throw new Error("bindings and calls differ in number");
  return model.calls.map((call, i) => ({
    tools: model.callBindings[i]!.tools,
    tool_choice: model.callBindings[i]!.tool_choice,
    messages: call.map(messageJson),
  }));
}

function caseHost(
  c: Case,
  main: ScriptedChatModel,
  others: Record<string, ScriptedChatModel>,
  tools: Record<string, EngineTool>,
  state: CaseState,
) {
  const host = caseParts(c, main, others, tools, state.recorded);
  return host.with({ tools: new Requests(host.tools, state) });
}

function caseParts(
  c: Case,
  main: ScriptedChatModel,
  others: Record<string, ScriptedChatModel>,
  tools: Record<string, EngineTool>,
  recorded: Recorded,
) {
  const spec = (c.host ?? {}) as Json;
  const prompts = spec.plan ? new PlanPrompts() : new StaticPrompts();
  const models = new ByModel(main, MAIN_MODEL, others, (spec.context_window as number | undefined) ?? null);
  const components: Partial<EngineHostFields> = {
    models,
    prompts,
    limits: new EngineLimits(camelKeys<EngineLimitsFields>(spec.limits as Json | undefined)),
  };
  const aux = (id: unknown) => new AuxModel({ models, modelId: id as string });
  if (spec.memory) components.memory = new CaseMemory(prompts);
  if (spec.enhancer) components.enhancer = caseEnhancer(spec.enhancer as Json, aux);
  const classifierSpec = spec.classifier as Json | undefined;
  if (classifierSpec) {
    components.classifier =
      "model" in classifierSpec ? new ModelClassifier(aux(classifierSpec.model)) : new CaseClassifier(classifierSpec);
  }
  if (spec.router) components.router = caseRouter(spec.router as Json, components.classifier);
  if (spec.guard) components.guard = new CaseGuard(spec.guard as Json);
  if (spec.exposure_guard) components.guard = exposureGuard(spec.exposure_guard as Json, aux);
  const digester = spec.digester as Json | boolean | undefined;
  if (digester && typeof digester === "object") {
    components.digester = new ModelDigester({
      model: aux(digester.model),
      instructions: (digester.instructions as string | undefined) ?? null,
    });
  } else if (digester) components.digester = new CaseDigester();
  const summarizer = spec.summarizer as Json | boolean | undefined;
  if (summarizer && typeof summarizer === "object") {
    components.summarizer = new ModelSummarizer({
      model: aux(summarizer.model),
      instructions: summarizer.instructions as string | undefined,
      maxTokens: summarizer.max_tokens as number | undefined,
    });
  } else if (summarizer) components.summarizer = new CaseSummarizer();
  const hooks: TurnHook[] = [];
  if (spec.turn_hooks) hooks.push(new TurnRecorder(recorded));
  const extract = spec.memory_extract as Json | undefined;
  let extractor: MemoryExtractor | null = null;
  let followUps: FollowUps | null = null;
  if (extract) {
    const kept = extract.store ? caseMemoryScope((spec.memories as Json | undefined) ?? {}) : null;
    const embedder = kept && "similarity" in extract ? new LetterEmbedder("letters") : null;
    hooks.push(
      (extractor = new MemoryExtractor({
        model: aux(extract.model),
        save: async (configurable, memories) => {
          recorded.memories.push(...memories.map((m) => ({ ...m })));
          if (kept)
            await saveMemories(recorded.memoryStore!, kept, {
              embed: embedder?.embed ?? null,
              similarity: extract.similarity as number | undefined,
            })(configurable, memories);
        },
        kinds: extract.kinds as Record<string, string> | undefined,
        known: kept ? (turn, limit) => knownMemories(recorded.memoryStore!, kept)(turn, limit) : null,
      })),
    );
  }
  const follow = spec.followups as Json | undefined;
  if (follow) {
    hooks.push(
      (followUps = new FollowUps({
        model: aux(follow.model),
        save: (_configurable, found) => {
          recorded.followups.push([...found]);
          return Promise.resolve();
        },
        count: follow.count as number | undefined,
      })),
    );
  }
  const notes = spec.turn_notes as Json | undefined;
  if (notes && extractor && followUps) {
    const both = new TurnNotes({ model: aux(notes.model), memories: extractor, followUps });
    hooks.splice(hooks.indexOf(extractor), 1, both);
    hooks.splice(hooks.indexOf(followUps), 1);
  }
  components.turnHooks = hooks;
  const titles = spec.titles as Json | undefined;
  if (titles) {
    components.titles = new Titles({
      model: aux(titles.model),
      save: (_configurable, title) => {
        recorded.titles.push(title);
        return Promise.resolve();
      },
      turns: (titles.turns as number | undefined) ?? 2,
    });
  }
  if (spec.on_usage) components.onUsage = (event) => recorded.usage.push({ ...event });
  if (spec.runs) components.runs = new RecordingRunStore();
  if (spec.plan) components.runs = new RecordingPlanStore();
  if (spec.loop_rules) {
    components.loopRules = (spec.loop_rules as Json[]).map(
      (rule) =>
        new NarrowCallRule({
          tool: rule.tool as string,
          arg: rule.arg as string,
          text: rule.text as string,
          window: rule.window as number | undefined,
          minCalls: rule.min_calls as number | undefined,
          minNarrow: rule.min_narrow as number | undefined,
          narrowLen: rule.narrow_len as number | undefined,
        }),
    );
  }
  if (spec.prices) {
    components.prices = Object.fromEntries(
      Object.entries(spec.prices as Record<string, Json>).map(([model, p]) => [
        model,
        new Price(p.input as number, p.output as number, (p.cache_read as number | undefined) ?? null),
      ]),
    );
  }
  let all = tools;
  if (spec.jobs) all = { ...tools, stop_job: createStopJobTool() };
  const policy = new ToolPolicy(camelKeys<ToolPolicyFields>(spec.policy as Json | undefined));
  const modular = [
    "subagents",
    "scratchpad",
    "escalation",
    "plan",
    "labels",
    "code",
    "toolmaker",
    "guidance",
    "memories",
    "transcription",
    "deferred",
    "web",
    "browser",
  ];
  if (!modular.some((key) => spec[key])) {
    return makeHost(main, Object.values(all), { policy, ...components });
  }
  const deferred = (spec.deferred as Record<string, { summary?: string; tools: string[] }> | undefined) ?? {};
  const grouped = new Set(Object.values(deferred).flatMap((group) => group.tools));
  const offered = ((spec.offered as string[] | undefined) ?? Object.keys(all))
    .filter((n) => !grouped.has(n))
    .map((n) => all[n]!);
  const agents = ((spec.subagents as Json[] | undefined) ?? []).map((a) =>
    subagent(
      new SubAgent({
        name: a.name as string,
        description: a.description as string,
        task: caseTask(a, all),
        takes: (a.takes as string[] | undefined) ?? [],
      }),
    ),
  );
  const labels = Object.fromEntries(
    Object.entries((spec.labels as Record<string, string> | undefined) ?? {}).map(([name, template]) => [
      name,
      (args: unknown) => pyFormat(template, (args as Json | undefined) ?? {}),
    ]),
  );
  const extra = spec.scratchpad ? [SCRATCHPAD] : [];
  if (spec.escalation) {
    extra.push(
      escalationModule((spec.escalation as Json).criteria as string, (_configurable, reason) => {
        recorded.escalations.push(reason);
        return Promise.resolve();
      }),
    );
  }
  if (spec.code) {
    const code = spec.code as Json;
    extra.push(
      codeModule(
        scriptedSandbox(code.results as Json[], recorded),
        caseLimits(code.limits as Json | undefined),
        code.languages as string[] | undefined,
        code.files ? () => code.files as Record<string, string> : undefined,
      ),
    );
  }
  if (spec.toolmaker) extra.push(caseToolmakerModule(spec.toolmaker as Json, recorded));
  if (spec.guidance) {
    const guides = Object.fromEntries(
      Object.entries(spec.guidance as Record<string, Json>).map(([name, g]) => [
        name,
        new Guide(g.description as string, g.text as string),
      ]),
    );
    extra.push(guidanceModule(guides));
  }
  if (spec.memories) extra.push(caseMemoryModule(spec.memories as Json, recorded));
  if (spec.transcription) {
    const transcription = spec.transcription as Json;
    extra.push(
      transcriptionModule(
        scriptedTranscriber(transcription, recorded),
        caseRecordings((transcription.recordings as Json[] | undefined) ?? []),
      ),
    );
  }
  if (spec.web) extra.push(caseWebModule(spec.web as Json, recorded));
  if (spec.browser) extra.push(caseBrowserModule(spec.browser as Json, recorded));
  if (spec.plan) {
    const options = typeof spec.plan === "object" ? (spec.plan as Json) : {};
    const own = options.classifier as Json | undefined;
    extra.push(
      planModule({
        minSteps: options.min_steps as number | undefined,
        approvalFrom: options.approval_from as number | undefined,
        classifier: own ? ("model" in own ? new ModelClassifier(aux(own.model)) : new CaseClassifier(own)) : null,
      }),
    );
  }
  const groups = Object.entries(deferred).map(([name, group]) =>
    moduleOf(
      name,
      group.tools.map((n) => all[n]!),
      undefined,
      { deferred: true, summary: group.summary ?? "" },
    ),
  );
  const provider = new ModularTools(
    [moduleOf("tools", offered, undefined, { labels }), ...agents, ...extra, ...groups],
    { policy },
  );
  return makeHost(main, provider, components);
}

/** Each frame as an event (an object) or as written (a string). */
function sse(frames: (Json | string)[]): string {
  return frames
    .map((f) =>
      typeof f === "string" ? f : `event: ${(f.type as string | undefined) ?? ""}\ndata: ${JSON.stringify(f)}\n\n`,
    )
    .join("");
}

/** A `ModelSearch` over a fake streaming endpoint giving the case's replies in order. */
function caseModelSearch(spec: Json, recorded: Recorded): ModelSearch {
  const replies = spec.replies as Json[];
  const fake = (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const sent = recorded.modelSearchRequests;
    sent.push({
      url: String(url),
      headers: { ...(init?.headers as Record<string, string>) },
      body: JSON.parse(init?.body as string) as Json,
    });
    const reply = replies[Math.min(sent.length, replies.length) - 1]!;
    const status = (reply.status as number | undefined) ?? 200;
    const body = reply.frames ? sse(reply.frames as (Json | string)[]) : JSON.stringify(reply.body ?? {});
    return Promise.resolve(new Response(body, { status }));
  };
  return new ModelSearch({
    kind: spec.kind as ModelSearchKind,
    model: spec.model as string,
    url: spec.url as string | undefined,
    apiKey: (spec.api_key as string | undefined) ?? "test-key",
    effort: spec.effort as string | undefined,
    onProgress: (event) => recorded.webProgress.push({ ...event }),
    onUsage: (used) =>
      recorded.webUsage.push({
        input_tokens: used.inputTokens,
        output_tokens: used.outputTokens,
        searches: used.searches,
      }),
    fetch: fake as typeof fetch,
  });
}

/** The `web` module over the case's pages, search results and approved sites. */
function caseWebModule(spec: Json, recorded: Recorded): ToolModule {
  const pages = (spec.pages as Record<string, Json> | undefined) ?? {};
  const dns = (spec.dns as Record<string, string[]> | undefined) ?? {};
  const results = spec.search as Json[] | Json | undefined;
  const search: WebSearch | null = spec.model_search
    ? caseModelSearch(spec.model_search as Json, recorded)
    : results === undefined
      ? null
      : {
          search(query: string): Promise<SearchResult[]> {
            recorded.webSearches.push(query);
            if (!Array.isArray(results)) return Promise.reject(new Error(results.error as string));
            return Promise.resolve(results.map((r) => ({ ...r }) as unknown as SearchResult));
          },
        };
  const listed = spec.sites as string[] | undefined;
  if (listed) recorded.webSites.push(...listed);
  const sites: SiteApproval | null = listed
    ? {
        allowed: (_configurable, site) => recorded.webSites.includes(site),
        allow: (_configurable, site) => {
          recorded.webSites.push(site);
        },
      }
    : null;
  return webModule({
    search,
    sites,
    pageChars: (spec.page_chars as number | undefined) ?? PAGE_CHARS,
    network: {
      send: (hop) => {
        recorded.webRequests.push(hop.url);
        const page = pages[hop.url] ?? { status: 404 };
        const headers = { "content-type": "text/html; charset=utf-8", ...(page.headers as Record<string, string>) };
        return Promise.resolve(mockReply(page.status as number, headers, (page.body as string | undefined) ?? ""));
      },
      resolve: (host) => Promise.resolve([...(dns[host] ?? ["93.184.216.34"])]),
      proxyFor: () => null,
    },
  });
}

/** The case's pages as a browser (SPEC §37.4): one page, kept on its site, every action recorded. */
function caseBrowser(spec: Json, recorded: Recorded): Browser {
  type Ref = { to?: string; secret?: boolean; options?: string[] };
  type Page = {
    title?: string;
    text?: string;
    refs?: Record<string, Ref>;
    keys?: Record<string, string>;
    moved?: string;
  };
  const pages = (spec.pages as Record<string, Page> | undefined) ?? {};
  const actions = recorded.browserActions;
  const trail: string[] = [];
  let owner = (spec.owner as string | undefined) ?? null;
  let blocked = "";
  const view = (): PageView => {
    const url = trail[trail.length - 1]!;
    const page = pages[url]!;
    const stopped = blocked;
    blocked = "";
    return { url, title: page.title ?? "", text: page.text ?? "", blocked: stopped };
  };
  const open = (): Page => {
    if (!trail.length) throw new BrowserError("no_page");
    return pages[trail[trail.length - 1]!]!;
  };
  const refOf = (ref: string): Ref => {
    const refs = open().refs ?? {};
    if (!Object.hasOwn(refs, ref)) throw new BrowserError("gone");
    return refs[ref]!;
  };
  const go = (target: string | undefined): PageView => {
    if (target !== undefined) {
      if (siteOf(target) !== siteOf(trail[trail.length - 1]!)) blocked = target;
      else if (!Object.hasOwn(pages, target)) throw new BrowserError("failed", "the site answered 404");
      else trail.push(target);
    }
    return view();
  };
  const did = async <T>(action: Json, then: () => T): Promise<T> => {
    actions.push(action);
    return then();
  };
  return {
    open: (url) =>
      did(["open", url] as unknown as Json, () => {
        if (!Object.hasOwn(pages, url)) throw new BrowserError("failed", "the site answered 404");
        const target = pages[url]!.moved ?? url;
        if (siteOf(target) !== siteOf(url)) return { url: "about:blank", title: "", text: "", blocked: target };
        trail.push(target);
        return view();
      }),
    view: () => Promise.resolve(trail.length ? view() : null),
    click: (ref) => did(["click", ref] as unknown as Json, () => go(refOf(ref).to)),
    fill: (ref, text, submit) =>
      did(["fill", ref, text, submit] as unknown as Json, () => {
        const found = refOf(ref);
        if (found.secret) throw new BrowserError("secret");
        return go(submit ? found.to : undefined);
      }),
    select: (ref, option) =>
      did(["select", ref, option] as unknown as Json, () => {
        if (!(refOf(ref).options ?? []).includes(option))
          throw new BrowserError("failed", `there is no option ${option}`);
        return view();
      }),
    press: (key) => did(["press", key] as unknown as Json, () => go((open().keys ?? {})[key])),
    back: () =>
      did(["back"] as unknown as Json, () => {
        open();
        if (trail.length < 2) throw new BrowserError("failed", "there is no earlier page");
        trail.pop();
        return view();
      }),
    show: () => did(["show"] as unknown as Json, () => undefined),
    hide: () =>
      did(["hide"] as unknown as Json, () => {
        if (owner) {
          trail.push(owner);
          owner = null;
        }
        return trail.length ? view() : null;
      }),
  };
}

/** The `browser` module over the case's scripted browser and approved sites. */
function caseBrowserModule(spec: Json, recorded: Recorded): ToolModule {
  const dns = (spec.dns as Record<string, string[]> | undefined) ?? {};
  const listed = spec.sites as string[] | undefined;
  if (listed) recorded.browserSites.push(...listed);
  const sites: SiteApproval | null = listed
    ? {
        allowed: (_configurable, site) => recorded.browserSites.includes(site),
        allow: (_configurable, site) => {
          recorded.browserSites.push(site);
        },
      }
    : null;
  return browserModule(caseBrowser(spec, recorded), {
    sites,
    pageChars: (spec.page_chars as number | undefined) ?? PAGE_CHARS,
    handover: (spec.handover as boolean | undefined) ?? true,
    network: { resolve: (host) => Promise.resolve([...(dns[host] ?? ["93.184.216.34"])]), proxyFor: () => null },
  });
}

function caseMemoryScope(spec: Json): Scope {
  const scope = (spec.scope as string | undefined) ?? "s1";
  return (configurable) => ("memory_scope" in configurable ? (configurable.memory_scope as string | null) : scope);
}

function caseMemoryModule(spec: Json, recorded: Recorded) {
  recorded.memoryStore = new InMemoryMemoryStore();
  return taskMemoryModule(spec);
}

function taskMemoryModule(spec: Json) {
  return memoryModule(caseMemoryScope(spec), {
    writable: () => (spec.writable as boolean | undefined) ?? true,
    kinds: spec.kinds as Record<string, string> | undefined,
  });
}

function checked(events: Json[]): Json[] {
  return events.filter((e) => !UNCHECKED_EVENTS.has(e.type as string)).map(eventJson);
}

async function runTask(
  c: Case,
  host: ReturnType<typeof caseHost>,
  tools: Record<string, EngineTool>,
  store: unknown,
): Promise<[Json[], Json]> {
  const spec = c.task as Json;
  const memories = ((c.host as Json | undefined)?.memories as Json | undefined) ?? {};
  const extra = spec.memory ? [taskMemoryModule(memories)] : [];
  const session = new TaskSession(host, caseTask(spec, tools, extra), { threadId: THREAD_ID, store });
  const steps: Json[] = [];
  for (const step of c.steps as Json[]) {
    const captured: Json[] = [];
    const result = await withScope(
      {
        writer: (kind, payload) => {
          if (kind === "custom") captured.push(payload as Json);
        },
      },
      () => session.ask(step.ask as string),
    );
    steps.push({ events: checked([...result.events, ...captured]), text: result.text, output: result.output });
  }
  return [steps, (await session.runtime.getState({ configurable: { thread_id: THREAD_ID } })).values];
}

function matches(on: unknown, event: Json): boolean {
  if (typeof on === "string") return event.type === on;
  return Object.entries(on as Json).every(([k, v]) => event[k] === v);
}

/** The case itself didn't run as written; never recorded as the engine's behaviour. */
export class CaseError extends Error {}

async function act(
  action: Json,
  runtime: AgentRuntime,
  config: { configurable: Configurable },
  sent: string[],
  state: CaseState,
) {
  if (action.stop) await runtime.requestStop(config, config.configurable.run_id as string);
  if ("send" in action) {
    sent.push(action.send as string);
    if ((await runtime.send(config, { id: `s${sent.length}`, message: action.send })) === null) {
      throw new CaseError(`send found no live run: ${JSON.stringify(action)}`);
    }
  }
  if ("deliver" in action) {
    sent.push(action.deliver as string);
    if ((await runtime.send(config, { id: `s${sent.length}`, delivery: action.deliver })) === null) {
      throw new CaseError(`deliver found no live run: ${JSON.stringify(action)}`);
    }
  }
  if ("release" in action) {
    const name = action.release as string;
    while (!state.holds.get(name)?.length) await yieldNow();
    state.holds.get(name)!.shift()!.set();
  }
}

async function age(threads: ThreadStore, seconds: number): Promise<void> {
  const [document, version] = (await threads.load(THREAD_ID))!;
  const values = document.values as Json;
  values.last_model_call_at = (values.last_model_call_at as number) - seconds;
  await threads.save(THREAD_ID, JSON.stringify(document), version + 1);
}

async function runChat(
  c: Case,
  host: ReturnType<typeof caseHost>,
  state: CaseState,
  options: RunCaseOptions,
): Promise<[Json[], Json]> {
  const results = (c.host ?? {}).results ? (options.results ?? new MemoryResultStore()) : null;
  const threads = options.threads ?? new MemoryThreadStore();
  const runtime = createAgentRuntime(threads, { host, results, store: state.recorded.memoryStore ?? null });
  const steps: Json[] = [];
  let values: Json = {};
  const sent: string[] = [];
  let runId = "r0";
  for (const [i, step] of (c.steps as Json[]).entries()) {
    state.threads = threads;
    if (!step.continue) runId = `r${i + 1}`;
    const config = {
      configurable: {
        thread_id: THREAD_ID,
        run_id: runId,
        ...((c.configurable as Json | undefined) ?? {}),
        ...((step.configurable as Json | undefined) ?? {}),
      },
    };
    if (step.prewarm) {
      steps.push({ prewarmed: await runtime.prewarm(config) });
      continue;
    }
    let input: RunInput;
    if ("user" in step) input = { messages: [new HumanMessage(step.user as string)] };
    else if ("deliver" in step) input = { deliveries: [{ id: `d${i + 1}`, delivery: step.deliver }] };
    else if (step.continue) input = null;
    else input = new Resume(step.resume);
    if (step.after_idle) await age(threads, step.after_idle as number);
    const actions = [...((step.when as Json[] | undefined) ?? [])];
    const events: Json[] = [];
    let raised = false;
    try {
      for await (const [kind, payload] of runtime.stream(input, config)) {
        if (kind !== "custom") continue;
        const event = payload as Json;
        if (!UNCHECKED_EVENTS.has(event.type as string)) events.push(eventJson(event));
        if (actions.length && matches(actions[0]!.on, event)) await act(actions.shift()!, runtime, config, sent, state);
      }
    } catch (error) {
      if (error instanceof CaseError) throw error;
      raised = true;
    } finally {
      state.threads = null;
    }
    await runtime.settled();
    if (actions.length) throw new CaseError(`step ${i + 1}: actions never taken: ${JSON.stringify(actions)}`);
    const thread = await runtime.getState(config);
    const run = await runtime.runOf(config);
    values = thread.values;
    steps.push({
      events: c.events === false ? null : events,
      pause: thread.pending ? thread.pending.value : null,
      run: run ? run.state : null,
      ...(raised ? { raised: true } : {}),
    });
  }
  return [steps, values];
}

/** The case's voice steps through a `VoiceRelay`: each call's output, what it said, the thread's values. */
async function runVoice(
  c: Case,
  host: ReturnType<typeof caseHost>,
  state: CaseState,
  options: RunCaseOptions,
): Promise<[unknown[], Json[], Json]> {
  const results = (c.host ?? {}).results ? (options.results ?? new MemoryResultStore()) : null;
  const threads = options.threads ?? new MemoryThreadStore();
  const runtime = createAgentRuntime(threads, { host, results, store: state.recorded.memoryStore ?? null });
  state.threads = threads;
  const said: Json[] = [];
  let n = 0;
  const config = { configurable: { thread_id: THREAD_ID, ...((c.configurable as Json | undefined) ?? {}) } };
  const relay = new VoiceRelay(runtime, config, (text, speak) => said.push({ text, speak }), {
    newId: () => `v${++n}`,
  });
  const outputs: unknown[] = [];
  try {
    for (const step of c.voice as Json[]) {
      if ("release" in step) {
        await act({ release: step.release }, runtime, config, [], state);
        outputs.push(null);
      } else if ("held" in step) {
        while (!state.holds.get(step.held as string)?.length) await yieldNow();
        outputs.push(null);
        continue;
      } else if (step.history_context) {
        outputs.push(await relay.historyContext());
      } else {
        outputs.push(await relay.call(step.call as string, (step.args as Json | undefined) ?? {}));
      }
      if (step.wait ?? true) {
        await relay.idle();
        await runtime.settled();
      }
    }
  } finally {
    state.threads = null;
  }
  return [outputs, said, (await runtime.getState(config)).values];
}

/** What the engine does for `case`, in the shape of its `expect`. */
export interface RunCaseOptions {
  /** Where a chat case keeps its thread (`t`); a fresh in-memory store by default. */
  threads?: ThreadStore;
  /** The result store of a case whose host has one; a fresh in-memory store by default. */
  results?: ResultStore;
}

function caseQuestion(spec: Json): Choice | YesNo {
  if ("options" in spec) return new Choice(spec.instructions as string, spec.options as Record<string, string>);
  return new YesNo(spec.instructions as string);
}

const MCP_POLICY_KEYS: Record<string, keyof McpPolicy> = {
  public_only: "publicOnly",
  allow_loopback: "allowLoopback",
  allow_proxy: "allowProxy",
  trust_loopback_tls: "trustLoopbackTls",
  max_body_bytes: "maxBodyBytes",
  max_event_bytes: "maxEventBytes",
  call_seconds: "callSeconds",
};

function mcpPolicy(spec: Json | undefined): McpPolicy {
  const policy: McpPolicy = { ...DEFAULT_MCP_POLICY };
  for (const [key, value] of Object.entries(spec ?? {})) {
    const field = MCP_POLICY_KEYS[key];
    if (!field) throw new CaseError(`unknown MCP policy field ${key}`);
    (policy as unknown as Record<string, unknown>)[field] = value;
  }
  return policy;
}

function mcpResolve(table: Record<string, string[]>) {
  return (host: string) =>
    Object.hasOwn(table, host)
      ? Promise.resolve([...table[host]!])
      : Promise.reject(new Error(`no address for ${host}`));
}

function mcpProxyFor(hosts: string[]) {
  return (url: string) => (hosts.includes(urlHost(url)) ? "http://proxy.test:3128" : null);
}

function urlHost(url: string): string {
  try {
    return new URL(url).hostname.replace(/^\[|\]$/g, "");
  } catch {
    return "";
  }
}

async function mcpCheck(args: Json, check: Json): Promise<Json> {
  try {
    const hop = await checkHop(
      check.url as string,
      mcpPolicy({ ...((args.policy as Json | undefined) ?? {}), ...((check.policy as Json | undefined) ?? {}) }),
      {
        fromLoopback: (check.from_loopback as boolean | undefined) ?? null,
        resolve: mcpResolve((check.dns ?? args.dns ?? {}) as Record<string, string[]>),
        proxyFor: mcpProxyFor((check.proxied ?? args.proxied ?? []) as string[]),
      },
    );
    return { addresses: [...hop.addresses], proxy: Boolean(hop.proxy), verify: hop.verify, loopback: hop.loopback };
  } catch (error) {
    if (error instanceof McpUrlBlocked) return { blocked: error.message };
    throw error;
  }
}

function mockReply(status: number, headers: Record<string, string>, body = "", hang?: AbortSignal): McpReply {
  const bytes = Buffer.from(body, "utf8");
  return {
    status,
    headers,
    async *chunks() {
      for (let i = 0; i < bytes.length; i += 1024) yield bytes.subarray(i, i + 1024);
      if (hang) {
        await new Promise((_, reject) => hang.addEventListener("abort", () => reject(hang.reason as Error)));
      }
    },
    close: () => undefined,
  };
}

/** A scripted network: each URL redirects, is an MCP server, or isn't there. */
function mcpSend(routes: Record<string, Json>, sent: Json[]): McpNetwork["send"] {
  return (hop: Hop, method, headers, body, _policy, signal) => {
    const rpc = body ? (JSON.parse(body) as Json) : null;
    sent.push({
      method,
      url: hop.url,
      rpc: rpc ? (rpc.method as string) : null,
      headers,
      addresses: [...hop.addresses],
      proxy: Boolean(hop.proxy),
      verify: hop.verify,
    });
    const route = Object.hasOwn(routes, hop.url) ? routes[hop.url]! : null;
    if (!route) return Promise.resolve(mockReply(404, {}));
    if ("redirect" in route) {
      return Promise.resolve(mockReply(route.redirect as number, { location: route.location as string }));
    }
    if (method === "DELETE") return Promise.resolve(mockReply(200, {}));
    if (!rpc || !("id" in rpc)) return Promise.resolve(mockReply(202, {}));
    const extra: Record<string, string> = {};
    let found: Json;
    if (rpc.method === "initialize") {
      found = { protocolVersion: "2025-06-18", capabilities: {}, serverInfo: { name: "mock" } };
      extra["mcp-session-id"] = (route.session as string | undefined) ?? "s-1";
    } else if (rpc.method === "tools/list") {
      found = { tools: (route.tools as Json[] | undefined) ?? [] };
      if (route.pad) found.padding = "x".repeat(route.pad as number);
    } else if (route.hang_call) {
      return Promise.resolve(
        mockReply(200, { "content-type": "application/json" }, "", signal ?? new AbortController().signal),
      );
    } else {
      const params = (rpc.params as Json | undefined) ?? {};
      found = { content: [{ type: "text", text: pyJsonDumps(params.arguments ?? null, { sortKeys: true }) }] };
    }
    const text = JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result: found });
    const [count, size] = (route.pad_lines as [number, number] | undefined) ?? [0, 0];
    const padding = `data: ${" ".repeat(size)}\n`.repeat(count);
    const [kind, payload] = route.sse
      ? ["text/event-stream", `event: message\n${padding}data: ${text}\n\n`]
      : ["application/json", text];
    return Promise.resolve(mockReply(200, { "content-type": kind, ...extra }, payload));
  };
}

async function mcpWorld(args: Json): Promise<Json> {
  const policy = mcpPolicy(args.policy as Json | undefined);
  const servers = (args.servers as Json[]).map((s) => ({
    name: s.name as string,
    url: s.url as string,
    headers: (s.headers as Record<string, string> | undefined) ?? null,
  }));
  const out: Json[] = [];
  const found = new Map<string, { invoke: (input: unknown) => Promise<unknown> }>();
  for (const [slug, server] of uniqueSlugs(servers)) {
    const sent: Json[] = [];
    const network: McpNetwork = {
      send: mcpSend((args.routes ?? {}) as Record<string, Json>, sent),
      resolve: mcpResolve((args.dns ?? {}) as Record<string, string[]>),
      proxyFor: mcpProxyFor((args.proxied ?? []) as string[]),
    };
    const tools = (await discover(slug, server, policy, network)) as unknown as {
      name: string;
      invoke: (input: unknown) => Promise<unknown>;
    }[];
    for (const t of tools) found.set(t.name, t);
    out.push({ tools: tools.map((t) => t.name), sent });
  }
  const world: Json = { servers: out };
  if ("calls" in args) {
    const calls: Json[] = [];
    for (const call of args.calls as Json[]) {
      try {
        calls.push({ result: await found.get(call.tool as string)!.invoke(call.arguments) });
      } catch (error) {
        calls.push({ error: error instanceof Error ? error.message : String(error) });
      }
    }
    world.calls = calls;
  }
  return world;
}

let fixtures = join(process.cwd(), "../conformance/cases/files");
const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

function isPng(data: Uint8Array): boolean {
  return PNG.every((byte, i) => data[i] === byte);
}

function fileError(err: unknown, files: typeof FilesModule): Json {
  if (!(err instanceof files.FileError)) throw err;
  const found: Json = { error: err.code };
  if (["locked", "too_large", "empty"].includes(err.code)) found.message = err.message;
  return found;
}

function sheetJson(sheet: FilesModule.Sheet): Json {
  return {
    name: sheet.name,
    index: sheet.index,
    header: sheet.header,
    preamble: sheet.preamble,
    display: sheet.display,
    first_data_row: sheet.firstDataRow,
    column_formulas: sheet.columnFormulas,
  };
}

function cellValueJson(value: unknown, files: typeof FilesModule): unknown {
  if (value === null || ["boolean", "number", "string"].includes(typeof value)) return value;
  return { date: files.formatCell(value as never) };
}

function workbookJson(book: FilesModule.Workbook, files: typeof FilesModule): Json {
  return {
    sheets: book.sheets.map((sheet) => ({
      name: sheet.name,
      index: sheet.index,
      cells: sheet.cells.map((c) => [c.ref, cellValueJson(c.value, files), c.formula, c.format]),
    })),
    names: book.names.map((n) => [n.name, n.ref, n.sheet]),
  };
}

function payloadJson(payload: Json | null): Json | null {
  if (payload === null) return null;
  const out: Json = { ...payload };
  if (Array.isArray(out.images)) {
    out.images = (out.images as Json[]).map((i) => ({
      media_type: i.media_type,
      png: isPng(Buffer.from(i.b64 as string, "base64")),
    }));
  }
  if (typeof out.b64 === "string") {
    out.b64 = createHash("sha256").update(Buffer.from(out.b64, "base64")).digest("hex").slice(0, 16);
  }
  return out;
}

const LIMIT_KEYS: Record<string, string> = {
  pdf_pages: "pdfPages",
  rows: "rows",
  text_chars: "textChars",
  render_pages: "renderPages",
  dpi: "dpi",
  hint: "hint",
  max_bytes: "maxBytes",
  cells: "cells",
  render_bytes: "renderBytes",
  seconds: "seconds",
  memory_mb: "memoryMb",
  isolate: "isolate",
};

async function filesCheck(check: Json): Promise<unknown> {
  const files = await import("../files/index.js");
  const op = check.op as string;
  const data = "file" in check ? new Uint8Array(readFileSync(join(fixtures, check.file as string))) : null;
  const limits = files.limitsOf(
    Object.fromEntries(
      Object.entries((check.limits as Json | undefined) ?? {}).map(([k, v]) => [LIMIT_KEYS[k] ?? k, v]),
    ),
  );
  try {
    switch (op) {
      case "detect": {
        const [kind, mime] = files.detectKind(check.filename as string | null, check.mime as string | null, data);
        return { kind, mime };
      }
      case "format_cell":
        return files.formatCell(check.value as never, check.number_format as string | undefined);
      case "parse": {
        const parsed = (await files.parseFile(data!, check.kind as string, limits)) as unknown as Json;
        if (check.kind === "pdf") {
          const flat = pyCollapse(parsed.parsed_text as string);
          delete parsed.parsed_text;
          parsed.found = ((check.phrases as string[] | undefined) ?? []).map((phrase) => flat.includes(phrase));
        }
        return parsed;
      }
      case "sheets":
        return (await files.readSheets(data!, check.kind as string, limits)).map(sheetJson);
      case "cells":
        return workbookJson(await files.readCells(data!, limits, { serials: Boolean(check.serials) }), files);
      case "move_formula": {
        const { isAggregate, moveFormula } = await import("../files/formulas.js");
        const formula = check.formula as string;
        return {
          moved: moveFormula(formula, check.rows as number, check.columns as number),
          aggregate: isAggregate(formula),
        };
      }
      case "render": {
        const [pages, total] = await files.renderPdfPages(data!, check.max_pages as number | undefined, null, limits);
        return { total, pages: pages.map(isPng) };
      }
      case "scan": {
        const root = mkdtempSync(join(tmpdir(), "agentruntime-folder-"));
        try {
          for (const [path, content] of Object.entries(check.tree as Record<string, string | null>)) {
            mkdirSync(dirname(join(root, path)), { recursive: true });
            if (content === null) mkdirSync(join(root, path), { recursive: true });
            else writeFileSync(join(root, path), content);
          }
          const scan = await files.scanFolder(root, {
            maxFiles: check.max_files as number | undefined,
            maxBytes: check.max_bytes as number | undefined,
            depth: check.depth as number | undefined,
            ignore: check.ignore as string[] | undefined,
          });
          return {
            files: scan.files.map((f) => ({ path: f.path, size: f.size })),
            too_large: scan.tooLarge,
            more: scan.more,
            unread: scan.unread,
          };
        } finally {
          rmSync(root, { recursive: true, force: true });
        }
      }
      case "changes":
        return files.folderChanges(
          check.known as never,
          check.found as never,
          (check.unread as string[] | undefined) ?? [],
          check.more === true,
        );
      case "load": {
        const fetch = async (att: Json) => {
          if (att.fetch_error) throw new Error("storage down");
          return att.file ? new Uint8Array(readFileSync(join(fixtures, att.file as string))) : null;
        };
        const parsed = async (att: Json) => (att.parsed_text as string | undefined) ?? null;
        const load = files.fileLoader(fetch, { parsed: check.host_text ? parsed : undefined, limits });
        return payloadJson((await load(check.att as Json, Boolean(check.vision))) as Json | null);
      }
    }
  } catch (err) {
    return fileError(err, files);
  }
  throw new CaseError(`unknown files op ${op}`);
}

/** Each text as its counts of the letters a to z, lower-cased. */
class LetterEmbedder {
  failing = false;
  calls: string[][] = [];

  constructor(public model: string) {}

  embed = (texts: string[]): Promise<number[][]> => {
    this.calls.push([...texts]);
    if (this.failing) return Promise.reject(new Error("the embedder is down"));
    return Promise.resolve(
      texts.map((t) => {
        const lower = t.toLowerCase();
        return Array.from({ length: 26 }, (_, i) => lower.split(String.fromCharCode(97 + i)).length - 1);
      }),
    );
  };
}

function memoryJson(entry: MemoryEntry | null): Json | null {
  return entry && { key: entry.key, type: entry.type, content: entry.content };
}

/**
 * Records each call. `words` scores a candidate by how many of the query's words it has, the shorter
 * first among equals, and returns its top `topN` in the candidates' order; `failing` throws; `bad`
 * names a candidate there isn't; an object is a `ModelReranker`.
 */
class CaseReranker implements Reranker {
  calls: Json[] = [];
  private readonly model: ModelReranker | null;

  constructor(
    private readonly spec: unknown,
    aux: AuxModel,
  ) {
    this.model =
      typeof spec === "object" && spec
        ? new ModelReranker(aux, { maxChars: (spec as Json).max_chars as number | undefined })
        : null;
  }

  async rerank(query: string, candidates: readonly RerankCandidate[], topN: number): Promise<RerankResult[]> {
    this.calls.push({ query, candidates: candidates.map((c) => ({ ...c })), top_n: topN });
    if (this.model) return this.model.rerank(query, candidates, topN);
    if (this.spec === "failing") throw new Error("the reranker is down");
    if (this.spec === "bad") return [{ index: candidates.length, score: 1 }];
    const words = new Set(searchWords(query));
    const scores = candidates.map(
      (c) => searchWords(c.text).filter((w) => words.has(w)).length - pyLen(c.text) / 1_000_000,
    );
    const best = scores
      .map((_, i) => i)
      .sort((a, b) => scores[b]! - scores[a]!)
      .slice(0, topN)
      .sort((a, b) => a - b);
    return best.map((i) => ({ index: i, score: scores[i]! }));
  }
}

async function searchCase(args: Json, aux: AuxModel): Promise<unknown[]> {
  const embedder = args.embedder === false ? null : new LetterEmbedder((args.model as string | undefined) ?? "letters");
  const pages = new PageIndex(":memory:", { embedder });
  const memories = new SqliteMemoryStore(":memory:", { embedder });
  const reranker = "reranker" in args ? new CaseReranker(args.reranker, aux) : null;
  const out: unknown[] = [];
  try {
    for (const op of args.ops as Json[]) {
      switch (op.op) {
        case "fuse":
          out.push(fuseRankings(op.rankings as string[][], op.k as number | undefined));
          break;
        case "put":
          await pages.put(op.doc as string, op.title as string, op.pages as string[]);
          out.push(null);
          break;
        case "rerank":
          try {
            out.push(
              await reranker!.rerank(op.query as string, op.candidates as RerankCandidate[], op.top_n as number),
            );
          } catch (error) {
            out.push({ error: errorText(error) });
          }
          break;
        case "reranked":
          out.push([...reranker!.calls]);
          reranker!.calls = [];
          break;
        case "passages":
          out.push(pagePassages(op.text as string, op.max_chars as number | undefined));
          break;
        case "remove":
          out.push(pages.remove(op.doc as string));
          break;
        case "search":
          out.push(
            await pages.search(op.query as string, (op.limit as number | undefined) ?? 4, {
              rankings: op.rankings as PageRef[][] | undefined,
              ...(op.rerank ? { reranker } : {}),
              pool: op.pool as number | undefined,
              passages: op.passages as boolean | undefined,
              passageChars: op.passage_chars as number | undefined,
            }),
          );
          break;
        case "stale":
          out.push(pages.stale());
          break;
        case "reembed":
          out.push(await pages.reembed((op.batch as number | undefined) ?? 32));
          break;
        case "model":
          embedder!.model = op.name as string;
          out.push(null);
          break;
        case "failing":
          embedder!.failing = op.value as boolean;
          out.push(null);
          break;
        case "embedded":
          out.push([...embedder!.calls]);
          embedder!.calls = [];
          break;
        case "memory_put":
          await memories.put(op.scope as string, op.memories as NewMemory[]);
          out.push(null);
          break;
        case "memory_search": {
          const found = await memories.search(op.scope as string, op.query as string, {
            types: op.types as string[] | undefined,
            limit: op.limit as number | undefined,
          });
          out.push(found.map(memoryJson));
          break;
        }
        case "memory_list": {
          const found = await memories.list(op.scope as string, {
            limit: op.limit as number | undefined,
            offset: op.offset as number | undefined,
          });
          out.push(found.map(memoryJson));
          break;
        }
        case "memory_get":
          out.push(memoryJson(await memories.get(op.scope as string, op.key as string)));
          break;
        case "memory_delete":
          out.push(await memories.delete(op.scope as string, op.key as string));
          break;
        case "memory_delete_scope":
          out.push(await memories.deleteScope(op.scope as string));
          break;
        case "memory_stale":
          out.push(memories.stale());
          break;
        case "memory_reembed":
          out.push(await memories.reembed((op.batch as number | undefined) ?? 32));
          break;
        default:
          throw new CaseError(`unknown search op ${String(op.op)}`);
      }
    }
  } finally {
    pages.close();
    memories.close();
  }
  return out;
}

function docsOf(op: Json): string[] | null {
  return (op.docs as string[] | undefined) ?? null;
}

async function knowledgeCase(args: Json, aux: AuxModel, pool?: PgPool): Promise<unknown[]> {
  const sqlite = pool ? null : new SqliteGraphStore(":memory:");
  const postgres = pool ? new PostgresGraphStore(pool) : null;
  await postgres?.setup();
  const graph = (sqlite ?? postgres)!;
  const module = knowledgeModule(graph, {
    docs: (c) => (c.docs as string[] | null | undefined) ?? null,
    writable: (c) => (c.writable as boolean | undefined) ?? true,
    by: (c) => (c.by as string | undefined) ?? "agent",
  });
  const tools = async (op: Json) =>
    await module.build({
      configurable: (op.configurable as Json | undefined) ?? {},
      store: null,
      sources: new SourceCollector(),
      effort: "fast",
    });
  const out: unknown[] = [];
  try {
    for (const op of args.ops as Json[]) {
      switch (op.op) {
        case "extract": {
          const extractor = new GraphExtractor(aux, {
            maxEntities: op.max_entities as number | undefined,
            maxRelations: op.max_relations as number | undefined,
          });
          out.push(await extractor.extract(op.title as string, op.text as string));
          break;
        }
        case "put":
          await graph.put(op.doc as string, op.page as number, op as unknown as Extraction);
          out.push(null);
          break;
        case "add":
          try {
            await graph.add(
              { source: op.source as string, relation: op.relation as string, target: op.target as string },
              op.by as string,
            );
            out.push(null);
          } catch (error) {
            out.push({ error: (error as Error).message });
          }
          break;
        case "remove":
          out.push(await graph.remove(op.doc as string));
          break;
        case "about":
          out.push(await graph.about(op.name as string, { docs: docsOf(op), limit: op.limit as number | undefined }));
          break;
        case "overview":
          out.push(await graph.overview({ docs: docsOf(op), limit: op.limit as number | undefined }));
          break;
        case "named":
          out.push(await graph.named(op.text as string, { docs: docsOf(op) }));
          break;
        case "mentioning":
          out.push(
            await graph.mentioning(op.names as string[], { docs: docsOf(op), limit: op.limit as number | undefined }),
          );
          break;
        case "extracted":
          out.push(await graph.extracted(op.doc as string, op.page as number));
          break;
        case "pending":
          out.push(await graph.pending(op.docs as { doc: string; pages: number }[]));
          break;
        case "tools":
          out.push((await tools(op)).map((t) => t.name));
          break;
        case "call": {
          const found = (await tools(op)).find((t) => t.name === op.tool);
          try {
            out.push(await found!.invoke(op.args as Json));
          } catch (error) {
            out.push({ error: (error as Error).message });
          }
          break;
        }
        case "label":
          out.push(module.labels[op.tool as string]!(op.args));
          break;
        default:
          throw new CaseError(`unknown knowledge op ${String(op.op)}`);
      }
    }
  } finally {
    sqlite?.close();
  }
  return out;
}

function pageImage(image: Json): PageImage {
  return { page: image.page as number, data: Buffer.from(image.hex as string, "hex") };
}

async function visionCase(args: Json, aux: AuxModel, pool?: PgPool): Promise<unknown[]> {
  const reader = new PageReader(aux, {
    maxPages: args.max_pages as number | undefined,
    maxImageBytes: args.max_image_bytes as number | undefined,
  });
  const sqlite = pool ? null : new SqliteVisualStore(":memory:");
  const postgres = pool ? new PostgresVisualStore(pool) : null;
  await postgres?.setup();
  const store = (sqlite ?? postgres)!;
  const documents = (args.documents as Record<string, { title: string; pages: number }> | undefined) ?? {};
  const stored = (args.images as Record<string, Record<string, string>> | undefined) ?? {};
  const loads: { doc: string; pages: number[] }[] = [];
  const module = visionModule({
    reader,
    store,
    docs: (c) => (c.docs as string[] | null | undefined) ?? null,
    document: (_c, doc) => documents[doc] ?? null,
    images: (_c, doc, pages) => {
      loads.push({ doc, pages: [...pages] });
      return pages.flatMap((page) => {
        const hex = stored[doc]?.[String(page)];
        return hex === undefined ? [] : [pageImage({ page, hex })];
      });
    },
  });
  const tools = async (op: Json) =>
    await module.build({
      configurable: (op.configurable as Json | undefined) ?? {},
      store: null,
      sources: new SourceCollector(),
      effort: "fast",
    });
  const run = async (op: Json): Promise<unknown> => {
    switch (op.op) {
      case "transcribe":
        return await reader.transcribe(op.title as string, pageImage(op.image as Json));
      case "describe":
        return await reader.describe(op.title as string, pageImage(op.image as Json));
      case "look":
        return await reader.look(op.title as string, (op.images as Json[]).map(pageImage), op.question as string);
      case "put":
        await store.put(op.doc as string, op.page as number, {
          text: op.text as string | null | undefined,
          caption: op.caption as string | null | undefined,
          model: op.model as string,
        });
        return null;
      case "get":
        return await store.get(op.doc as string, op.page as number);
      case "pages":
        return await store.pages(op.doc as string);
      case "remove":
        return await store.remove(op.doc as string);
      case "pending":
        return await store.pending(op.docs as { doc: string; pages: number }[], op.what as "text" | "caption");
      case "loads":
        return [...loads];
      case "tools":
        return (await tools(op)).map((t) => t.name);
      case "call":
        return await (await tools(op)).find((t) => t.name === op.tool)!.invoke(op.args as Json);
      case "label":
        return module.labels[op.tool as string]!(op.args);
      default:
        throw new CaseError(`unknown vision op ${String(op.op)}`);
    }
  };
  const out: unknown[] = [];
  try {
    for (const op of args.ops as Json[]) {
      try {
        out.push(await run(op));
      } catch (error) {
        if (!(error instanceof VisionError)) throw error;
        out.push({ error: error.message });
      }
    }
  } finally {
    sqlite?.close();
  }
  return out;
}

async function draftExport(version: DraftVersion, cells = false): Promise<Json> {
  const found = await exportDraft(version);
  const out: Json = { media_type: found.mediaType, extension: found.extension };
  if (found.extension === "xlsx") {
    const files = await import("../files/index.js");
    const sheets = await files.readSheets(found.data, "xlsx", files.limitsOf({ isolate: false }));
    out.sheets = sheets.map(sheetJson);
    if (cells) out.cells = workbookJson(await files.readCells(found.data, { isolate: false }), files);
  } else out.text = new TextDecoder("utf-8", { ignoreBOM: true }).decode(found.data);
  return out;
}

async function draftingCase(args: Json, pool?: PgPool): Promise<unknown[]> {
  let ticks = 0;
  const clock = () => new Date(Date.UTC(2026, 0, 1) + 1000 * ticks++);
  const sqlite = pool ? null : new SqliteDraftStore(":memory:", { clock });
  const postgres = pool ? new PostgresDraftStore(pool, { clock }) : null;
  await postgres?.setup();
  const store = (sqlite ?? postgres)!;
  const created: DraftInfo[] = [];
  const module = draftingModule(store, {
    drafts: (c) => (c.drafts as string[] | null | undefined) ?? null,
    compose: (c) => (c.compose as Compose | null | undefined) ?? null,
    by: (c) => (c.by as string | undefined) ?? "agent",
    onCreate: (_c, info) => {
      created.push(info);
    },
    sandbox: args.sandbox
      ? {
          run: (language: string, code: string) =>
            Promise.resolve({
              status: "exited",
              exitCode: 0,
              stdout: `${language}:\n${code}`,
              stderr: "",
              truncated: false,
            }),
        }
      : null,
    workbooks: args.workbooks ? () => (args.workbooks as Json[]).map(sheetSource) : null,
  });
  const tools = async (op: Json) =>
    await module.build({
      configurable: (op.configurable as Json | undefined) ?? {},
      store: null,
      sources: new SourceCollector(),
      effort: "fast",
    });
  const edit = (op: Json) => op.edit as unknown as DraftEdit;
  const run = async (op: Json): Promise<unknown> => {
    switch (op.op) {
      case "create":
        return await store.create(
          op.title as string,
          op.content,
          op.by as string,
          (op.description as string | undefined) ?? "",
          {
            kind: (op.kind as string | undefined) ?? "document",
            language: op.language as string | undefined,
          },
        );
      case "list":
        return await store.list({ drafts: (op.drafts as string[] | undefined) ?? null });
      case "get":
        return await store.get(op.id as string, (op.version as number | undefined) ?? null);
      case "versions":
        return await store.versions(op.id as string);
      case "apply":
        return await store.apply(op.id as string, edit(op), op.by as string);
      case "propose":
        return await store.propose(op.id as string, edit(op), op.by as string);
      case "pending":
        return await store.pending(op.id as string);
      case "decide":
        return await store.decide(op.proposal as string, op.accept as boolean, op.by as string);
      case "rename":
        await store.rename(op.id as string, op.title as string);
        return null;
      case "remove":
        return await store.remove(op.id as string);
      case "apply_edit":
        return applyEdit(op.content as string, edit(op), (op.kind as string | undefined) ?? "document");
      case "created":
        return [...created];
      case "label":
        return module.labels[op.tool as string]!(op.args);
      default:
        throw new CaseError(`unknown drafting op ${String(op.op)}`);
    }
  };
  const out: unknown[] = [];
  try {
    for (const op of args.ops as Json[]) {
      if (op.op === "tools") {
        out.push((await tools(op)).map((t) => t.name));
      } else if (op.op === "call") {
        const found = (await tools(op)).find((t) => t.name === op.tool);
        try {
          out.push(await found!.invoke(op.args as Json));
        } catch (error) {
          out.push({ error: (error as Error).message });
        }
      } else if (op.op === "export") {
        const found = await store.get(op.id as string, (op.version as number | undefined) ?? null);
        out.push(found ? await draftExport(found, Boolean(op.cells)) : null);
      } else {
        try {
          out.push(await run(op));
        } catch (error) {
          if (!(error instanceof DraftError)) throw error;
          out.push({ error: error.message });
        }
      }
    }
  } finally {
    sqlite?.close();
  }
  return out;
}

function sheetSource(spec: Json): SheetSource {
  const file = spec.file as string;
  return {
    id: spec.id as string,
    title: (spec.title as string | undefined) ?? file,
    kind: ((spec.kind as string | undefined) ?? file.split(".").pop()) as SheetSource["kind"],
    data: () => new Uint8Array(readFileSync(join(fixtures, file))),
  };
}

async function spreadsheetsCase(args: Json): Promise<unknown[]> {
  const limits =
    args.limits === undefined
      ? undefined
      : Object.fromEntries(Object.entries(args.limits as Json).map(([k, v]) => [LIMIT_KEYS[k] ?? k, v]));
  const tables = new SheetTables({ limits });
  const module = spreadsheetModule(tables, {
    sources: (c) => (c.sources as string[] | null | undefined) ?? null,
    list: (c) => (c.listed as Json[] | null | undefined)?.map(sheetSource),
  });
  const tools = async (op: Json) =>
    await module.build({
      configurable: (op.configurable as Json | undefined) ?? {},
      store: null,
      sources: new SourceCollector(),
      effort: "fast",
    });
  const sources = (op: Json) => (op.sources as string[] | null | undefined) ?? null;
  const out: unknown[] = [];
  try {
    for (const op of args.ops as Json[]) {
      switch (op.op) {
        case "load":
          try {
            out.push(await tables.load(sheetSource(op)));
          } catch (error) {
            out.push({ error: (error as Error).message });
          }
          break;
        case "remove":
          tables.remove(op.id as string);
          out.push(null);
          break;
        case "tables":
          out.push(tables.tables({ sources: sources(op) }));
          break;
        case "query":
          try {
            const found = tables.query(op.sql as string, {
              sources: sources(op),
              limit: op.limit as number | undefined,
            });
            const rows = found.rows.map((row) => row.map((v) => (v instanceof Uint8Array ? showValue(v) : v)));
            out.push({ ...found, rows });
          } catch (error) {
            if (!(error instanceof SpreadsheetQueryError)) throw error;
            out.push({ error: error.message });
          }
          break;
        case "tools":
          out.push((await tools(op)).map((t) => t.name));
          break;
        case "call": {
          const found = (await tools(op)).find((t) => t.name === op.tool);
          out.push(await found!.invoke((op.args as Json | undefined) ?? {}));
          break;
        }
        case "label":
          out.push(module.labels[op.tool as string]!((op.args as Json | undefined) ?? {}));
          break;
        default:
          throw new CaseError(`unknown spreadsheets op ${String(op.op)}`);
      }
    }
  } finally {
    tables.close();
  }
  return out;
}

async function runHelper(c: Case, aux: AuxModel, pool?: PgPool): Promise<unknown> {
  const args = (c.args ?? {}) as Json;
  switch (c.helper) {
    case "classify": {
      const questions = Object.fromEntries(
        Object.entries(args.questions as Record<string, Json>).map(([k, q]) => [k, caseQuestion(q)]),
      );
      return new ModelClassifier(aux).classify(args.text as string, questions);
    }
    case "approved":
      return approved(new ModelClassifier(aux), args.question as string, args.reply as string);
    case "guard": {
      const guard = exposureGuard(
        args.config as Json,
        (id) => new AuxModel({ models: aux.models, modelId: id as string }),
      );
      return (args.checks as Json[]).map((check) => guardCheck(guard, check));
    }
    case "attachments": {
      const payloads = (args.payloads as Record<string, Json> | undefined) ?? {};
      const load = (att: Json) => {
        const found = payloads[String(att.id)];
        return Promise.resolve(found ? { ...found } : null);
      };
      const messages = (args.messages as MessageJson[]).map((m) => fromJson(m));
      const out = await new Attachments(load).inline(messages, args.attachments as Json[], Boolean(args.vision));
      return out.map(messageJson);
    }
    case "finalize_answer": {
      const known = args.known_documents as number[] | undefined;
      const citations = new CachedDocuments({
        load: () => known ?? null,
        format: new CitationFormat((args.label as string | undefined) ?? "Document"),
      });
      const [text, sources, inline] = finalizeAnswer(args.text as string, args.sources as SourceRow[], {
        citations,
        configurable: {},
      });
      return { text, sources, inline };
    }
    case "starter_prompts":
      return starterPrompts(aux, args.corpus as string, {
        count: args.count as number | undefined,
        maxChars: args.max_chars as number | undefined,
      });
    case "segment":
      return segment(aux, args.messages as Json[], (args.cached as Json | undefined) ?? null, {
        minMessages: args.min_messages as number | undefined,
        window: args.window as number | undefined,
      });
    case "mcp_check": {
      const out: Json[] = [];
      for (const check of args.checks as Json[]) out.push(await mcpCheck(args, check));
      return out;
    }
    case "mcp_tools":
      return toolMetadata(args.slug as string, args.tools as unknown[], {
        name: "server",
        url: (args.url as string | undefined) ?? "https://mcp.example/mcp",
      });
    case "mcp_world":
      return mcpWorld(args);
    case "files": {
      const out: unknown[] = [];
      for (const check of args.checks as Json[]) out.push(await filesCheck(check));
      return out;
    }
    case "search":
      return searchCase(args, aux);
    case "knowledge":
      return knowledgeCase(args, aux, pool);
    case "drafting":
      return draftingCase(args, pool);
    case "vision":
      return visionCase(args, aux, pool);
    case "spreadsheets":
      return spreadsheetsCase(args);
    case "voice_session":
      return voiceSessionConfig({
        instructions: args.instructions as string | undefined,
        tools: args.tools as VoiceToolDefinition[] | undefined,
        voice: args.voice as string | undefined,
        language: args.language as string | undefined,
        silenceMs: args.silence_ms as number | undefined,
      });
    case "guidance": {
      const guides = Object.fromEntries(
        Object.entries(args.guides as Record<string, string>).map(([name, about]) => [name, new Guide(about, "")]),
      );
      return { description: describeGuides(guides) };
    }
    case "open_tools": {
      const modules = (args.groups as { name: string; summary: string }[]).map(
        (g) => new ToolModule({ name: g.name, build: () => [], deferred: true, summary: g.summary }),
      );
      return { description: describeGroups(modules) };
    }
    case "tool_schema":
      return cleanSchema(args.schema);
    case "memory_tools": {
      const kinds = (args.kinds as Record<string, string> | undefined) ?? DEFAULT_KINDS;
      return { recall: recallDescription(kinds), store: storeDescription(kinds) };
    }
    case "plan_block":
      return {
        with_status: formatPlanBlock(args.plan),
        without_status: formatPlanBlock(args.plan, { withStatus: false }),
      };
    default:
      throw new CaseError(`unknown helper ${String(c.helper)}`);
  }
}

const STORE_HELPERS = new Set(["knowledge", "drafting", "vision"]);

async function helperOnPostgres(c: Case, state: CaseState, dsn: string): Promise<Json> {
  const pg = (await import("pg")).default;
  const schema = `agentruntime_case_${randomUUID().replace(/-/g, "")}`;
  const admin = new pg.Pool({ connectionString: dsn, max: 1 });
  await admin.query(`CREATE SCHEMA ${schema}`);
  const pool = new pg.Pool({ connectionString: dsn, options: `-c search_path=${schema}`, max: 4 });
  try {
    const main = new CaseChatModel((c.model as Json[] | undefined) ?? [], state);
    const others: Record<string, ScriptedChatModel> = Object.fromEntries(
      Object.entries((c.models as Record<string, Json[]> | undefined) ?? {}).map(([name, replies]) => [
        name,
        new CaseChatModel(replies, state),
      ]),
    );
    const aux = new AuxModel({ models: new ByModel(main, MAIN_MODEL, others), modelId: "aux" });
    const output = await runHelper(c, aux, pool);
    return JSON.parse(
      JSON.stringify({
        other_model_calls: Object.fromEntries(Object.entries(others).map(([name, m]) => [name, calls(m)])),
        output,
      }),
    ) as Json;
  } finally {
    await pool.end();
    await admin.query(`DROP SCHEMA ${schema} CASCADE`);
    await admin.end();
  }
}

export async function runCase(c: Case, options: RunCaseOptions = {}): Promise<Json> {
  const state: CaseState = {
    threads: null,
    holds: new Map(),
    built: null,
    recorded: {
      turns: [],
      memories: [],
      titles: [],
      usage: [],
      escalations: [],
      followups: [],
      codeRuns: [],
      toolmakerRuns: [],
      madeTools: [],
      madeCapabilities: null,
      transcribed: [],
      webRequests: [],
      webSearches: [],
      webSites: [],
      modelSearchRequests: [],
      webProgress: [],
      webUsage: [],
      browserActions: [],
      browserSites: [],
    },
  };
  const main = new CaseChatModel((c.model as Json[] | undefined) ?? [], state);
  const others: Record<string, ScriptedChatModel> = Object.fromEntries(
    Object.entries((c.models as Record<string, Json[]> | undefined) ?? {}).map(([name, replies]) => [
      name,
      new CaseChatModel(replies, state),
    ]),
  );
  if ("helper" in c) {
    const output = await runHelper(c, new AuxModel({ models: new ByModel(main, MAIN_MODEL, others), modelId: "aux" }));
    const helperExpect = JSON.parse(
      JSON.stringify({
        other_model_calls: Object.fromEntries(Object.entries(others).map(([name, m]) => [name, calls(m)])),
        output,
      }),
    ) as Json;
    const dsn = process.env.AGENTRUNTIME_TEST_DSN;
    if (dsn && STORE_HELPERS.has(c.helper as string)) {
      const onPostgres = await helperOnPostgres(c, state, dsn);
      if (JSON.stringify(onPostgres) !== JSON.stringify(helperExpect)) helperExpect.postgres = onPostgres;
    }
    return helperExpect;
  }
  const tools = Object.fromEntries(
    (((c.host ?? {}).tools as Json[] | undefined) ?? []).map((t) => [t.name as string, scriptedTool(t, state)]),
  );
  const host = caseHost(c, main, others, tools, state);
  const memories = ((c.host ?? {}) as Json).memories as Json | undefined;
  for (const entry of (memories?.entries as Json[] | undefined) ?? []) {
    const memory = { key: memoryKey(entry.type as string, entry.content as string), ...entry } as {
      key: string;
      type: string;
      content: string;
    };
    await state.recorded.memoryStore!.put((memories!.scope as string | undefined) ?? "s1", [memory]);
  }
  let voice: Json | null = null;
  let steps: Json[] = [];
  let values: Json;
  if ("task" in c) [steps, values] = await runTask(c, host, tools, state.recorded.memoryStore);
  else if ("voice" in c) {
    const [outputs, said, voiced] = await runVoice(c, host, state, options);
    voice = { voice: outputs, said };
    values = voiced;
  } else [steps, values] = await runChat(c, host, state, options);
  const spec = (c.host ?? {}) as Json;
  const expect: Json = { model_calls: calls(main) };
  if (Object.keys(others).length) {
    expect.other_model_calls = Object.fromEntries(Object.entries(others).map(([name, m]) => [name, calls(m)]));
  }
  expect.messages = ((values.messages as BaseMessage[] | undefined) ?? []).map(messageJson);
  if (voice) Object.assign(expect, voice);
  else expect.steps = steps;
  if (host.runs instanceof RecordingRunStore) {
    expect.tool_steps = host.runs.toolSteps.map((s) => ({ step_key: s.step_key, status: s.status }));
  }
  if (spec.summarizer || (c.task as Json | undefined)?.summarize) expect.summary = values.summary ?? null;
  if (spec.turn_hooks) expect.turn_hooks = state.recorded.turns;
  if (spec.memory_extract) expect.memories = state.recorded.memories;
  if (spec.titles) expect.titles = state.recorded.titles;
  if (spec.on_usage) expect.on_usage = state.recorded.usage;
  if (spec.escalation) expect.escalations = state.recorded.escalations;
  if (spec.code) expect.code_runs = state.recorded.codeRuns;
  if (spec.toolmaker) {
    expect.toolmaker_runs = state.recorded.toolmakerRuns;
    const { madeTools, madeCapabilities } = state.recorded;
    expect.made = madeCapabilities ? { tools: madeTools, capabilities: madeCapabilities } : { tools: madeTools };
  }
  if (spec.plan && host.runs instanceof RecordingPlanStore) expect.plan = host.runs.rows();
  if (spec.followups) expect.followups = state.recorded.followups;
  if (spec.memories) {
    const listed = await state.recorded.memoryStore!.list(
      ((spec.memories as Json).scope as string | undefined) ?? "s1",
    );
    expect.memory_store = listed.map((e) => ({ key: e.key, type: e.type, content: e.content }));
  }
  if (spec.transcription) expect.transcribed = state.recorded.transcribed;
  if (spec.deferred) expect.open_modules = values.open_modules ?? {};
  if (spec.web) {
    const web = spec.web as Json;
    expect.web_requests = state.recorded.webRequests;
    if ("search" in web) expect.web_searches = state.recorded.webSearches;
    if ("sites" in web) expect.web_sites = state.recorded.webSites;
    if ("model_search" in web) {
      expect.model_search_requests = state.recorded.modelSearchRequests;
      expect.web_progress = state.recorded.webProgress;
      expect.web_usage = state.recorded.webUsage;
    }
  }
  if (spec.browser) {
    expect.browser_actions = state.recorded.browserActions;
    if ("sites" in (spec.browser as Json)) expect.browser_sites = state.recorded.browserSites;
  }
  if ((c.steps as Json[] | undefined)?.some((step) => step.prewarm))
    expect.prewarm_calls = (host.models as ByModel).prewarms;
  return JSON.parse(JSON.stringify(expect)) as Json;
}

/** `[file name, case]` for every case in `dir`, sorted by name. */
export function loadCases(dir: string): [string, Case][] {
  fixtures = join(dir, "files");
  return readdirSync(dir)
    .filter((name) => name.endsWith(".json"))
    .sort()
    .map((name) => [name.replace(/\.json$/, ""), JSON.parse(readFileSync(join(dir, name), "utf8")) as Case]);
}

/** Deep equality of JSON values; object key order does not matter. */
export function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null || typeof a !== "object") return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    const bb = b as unknown[];
    return a.length === bb.length && a.every((v, i) => sameJson(v, bb[i]));
  }
  const ka = Object.keys(a as object).sort();
  const kb = Object.keys(b as object).sort();
  return ka.length === kb.length && ka.every((k, i) => k === kb[i] && sameJson((a as Json)[k], (b as Json)[k]));
}

function sortedJson(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortedJson);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value)
        .sort()
        .map((k) => [k, sortedJson((value as Json)[k])]),
    );
  }
  return value;
}

/** Lines that differ between `expected` and `observed`, as a small line diff of pretty JSON. */
export function diffJson(expected: unknown, observed: unknown): string {
  const a = JSON.stringify(sortedJson(expected), null, 2).split("\n");
  const b = JSON.stringify(sortedJson(observed), null, 2).split("\n");
  const n = a.length;
  const m = b.length;
  const lcs: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      lcs[i]![j] = a[i] === b[j] ? lcs[i + 1]![j + 1]! + 1 : Math.max(lcs[i + 1]![j]!, lcs[i]![j + 1]!);
    }
  }
  const out: string[] = [];
  let i = 0;
  let j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && a[i] === b[j]) {
      i++;
      j++;
    } else if (j < m && (i === n || lcs[i]![j + 1]! >= lcs[i + 1]![j]!)) {
      out.push(`+ ${b[j++]}`);
    } else {
      out.push(`- ${a[i++]}`);
    }
  }
  return out.join("\n");
}
