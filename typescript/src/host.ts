// What a host application plugs into the engine (SPEC §2).

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { BaseMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";

import { CitationFormat, DEFAULT_FORMAT, SourceCollector } from "./citations.js";
import { COMPACT_TOKEN_THRESHOLD, KEEP_TOKEN_BUDGET } from "./compaction.js";
import type { Configurable } from "./context.js";
import type { RetrievedContext } from "./retrieved-context.js";
import type { Note } from "./scratchpad.js";
import type { NarrowCallRule } from "./loops.js";
import type { Titles } from "./titles.js";
import type { Price } from "./usage.js";
import { MAX_TOOL_CALLS_PER_TURN, WRAP_UP_AFTER_SECONDS, WRAP_UP_REMAINING_STEPS } from "./state.js";

export const PLAN_TOOLS: ReadonlySet<string> = new Set(["propose_plan", "add_step", "complete_step", "cancel_step"]);

/** A tool the engine can run: any LangChain structured tool. */
export type EngineTool = StructuredToolInterface;

const POLICY_FIELDS = [
  "pausing",
  "untracked",
  "webSources",
  "trimmable",
  "repeatFree",
  "plan",
  "reasoningOwners",
  "terminal",
  "concurrent",
  "background",
] as const;

export type PolicyField = (typeof POLICY_FIELDS)[number];

export type ToolPolicyFields = Partial<Record<PolicyField, Iterable<string>>>;

/** Per-tool behaviour the engine needs to know about, by tool name (SPEC §5.1). Empty by default. */
export class ToolPolicy {
  /** May pause for the user; runs last in its batch, with no step. */
  readonly pausing: ReadonlySet<string>;
  /** No step of its own. */
  readonly untracked: ReadonlySet<string>;
  /** Output is scanned for URLs to cite. */
  readonly webSources: ReadonlySet<string>;
  /** Large, re-fetchable output the model's view may trim once consumed. */
  readonly trimmable: ReadonlySet<string>;
  /** No side effects: an exact repeat in a turn gets a note instead of running. */
  readonly repeatFree: ReadonlySet<string>;
  /** Changes plan rows; the plan is read again after the batch. */
  readonly plan: ReadonlySet<string>;
  /** Saves its own narration; the agent step doesn't. */
  readonly reasoningOwners: ReadonlySet<string>;
  /** A successful call ends the run. */
  readonly terminal: ReadonlySet<string>;
  /** Calls in one batch start together. */
  readonly concurrent: ReadonlySet<string>;
  /** Run as background jobs (SPEC §11.1). */
  readonly background: ReadonlySet<string>;

  constructor(fields: ToolPolicyFields = {}) {
    this.pausing = new Set(fields.pausing ?? []);
    this.untracked = new Set(fields.untracked ?? []);
    this.webSources = new Set(fields.webSources ?? []);
    this.trimmable = new Set(fields.trimmable ?? []);
    this.repeatFree = new Set(fields.repeatFree ?? []);
    this.plan = new Set(fields.plan ?? []);
    this.reasoningOwners = new Set(fields.reasoningOwners ?? []);
    this.terminal = new Set(fields.terminal ?? []);
    this.concurrent = new Set(fields.concurrent ?? []);
    this.background = new Set(fields.background ?? []);
    Object.freeze(this);
  }

  static readonly FIELDS = POLICY_FIELDS;

  /** The policy with `fields` replaced. */
  with(fields: ToolPolicyFields): ToolPolicy {
    const current: ToolPolicyFields = {};
    for (const name of POLICY_FIELDS) current[name] = this[name];
    return new ToolPolicy({ ...current, ...fields });
  }

  /** The union of each field. */
  static merge(...policies: ToolPolicy[]): ToolPolicy {
    const fields: ToolPolicyFields = {};
    for (const name of POLICY_FIELDS) {
      const union = new Set<string>();
      for (const policy of policies) for (const tool of policy[name]) union.add(tool);
      fields[name] = union;
    }
    return new ToolPolicy(fields);
  }
}

export interface EngineLimitsFields {
  /** Tool calls per user turn before the agent is told to finalize. */
  maxToolCalls?: number;
  /** Consecutive calls of one tool before the agent is told to stop calling it. */
  sameToolStreak?: number;
  /** Steps left at which the agent answers with tools off. */
  wrapUpRemainingSteps?: number;
  /** Seconds into a run at which the agent answers with tools off. */
  wrapUpAfterSeconds?: number;
  /** History size that triggers compaction. */
  compactThresholdTokens?: number;
  /** About how much history compaction keeps. */
  keepTokens?: number;
  /** How often a running tool re-emits its status. */
  toolHeartbeatSeconds?: number;
  /** Steps one run may take before it fails. */
  maxSteps?: number;
  /** Wall clock one run may take before it fails; null: no limit. */
  maxRunSeconds?: number | null;
  /** A tool call that shows no progress this long is stopped; null: never. */
  toolStallSeconds?: number | null;
  /** With a result store: results from this many characters on are stored. */
  storeResultsFromChars?: number;
  /** Warm turns replace results older than this many turns; null keeps them. */
  resultWindowTurns?: number | null;
  /**
   * With a result store: a tool call's text argument from this many characters on is put away at
   * the next turn (stored, a reference in its place); null keeps them (SPEC §8).
   */
  putAwayArgsFromChars?: number | null;
  /**
   * With a result store: a stored text result from this many characters on reaches the model
   * condensed, long JSON lists and repeated lines shortened (`condense.ts`); null: never.
   */
  condenseResultsFromChars?: number | null;
  /** A turn this long after the thread's last model call is cold; null: never. */
  restAfterSeconds?: number | null;
  /** A cold turn whose history is above this many tokens folds its older turns. */
  restCompactTokens?: number | null;
  restKeepTokens?: number;
  /**
   * History size from which a failed compaction neither waits nor tries again: the messages it
   * drops are put away at once (SPEC §15); null: only after failures in a row.
   */
  compactNowTokens?: number | null;
  /** Characters the scratchpad's notes may hold in all, keys included. */
  scratchpadChars?: number;
  /** Background jobs a thread may have open. */
  maxJobs?: number;
  /** Seconds one background job may run. */
  jobSeconds?: number;
  /** How long the router may take before the requested effort stands. */
  routeSeconds?: number;
  /** The model serves one request at a time (a local model): side work waits for the turns (SPEC §22). */
  sharedModel?: boolean;
  /** The turn's first model call starts while the router decides; its output waits for the answer (SPEC §18.1). */
  routeAhead?: boolean;
  /** US dollars a run may spend on model calls before it wraps up; `configurable.max_run_usd` overrides it (SPEC §7). */
  maxRunUsd?: number | null;
  /** Tries of a model call that fails in transit before any text streamed, the first included (SPEC §4). */
  modelAttempts?: number;
  /** The trailing note tells the agent how full its context window is (SPEC §4). */
  contextLine?: boolean;
}

/** Loop, wrap-up, compaction and job limits for one host (SPEC §7). */
export class EngineLimits {
  readonly maxToolCalls: number;
  readonly sameToolStreak: number;
  readonly wrapUpRemainingSteps: number;
  readonly wrapUpAfterSeconds: number;
  readonly compactThresholdTokens: number;
  readonly keepTokens: number;
  readonly toolHeartbeatSeconds: number;
  readonly maxSteps: number;
  readonly maxRunSeconds: number | null;
  readonly toolStallSeconds: number | null;
  readonly storeResultsFromChars: number;
  readonly resultWindowTurns: number | null;
  readonly putAwayArgsFromChars: number | null;
  readonly condenseResultsFromChars: number | null;
  readonly restAfterSeconds: number | null;
  readonly restCompactTokens: number | null;
  readonly restKeepTokens: number;
  readonly compactNowTokens: number | null;
  readonly scratchpadChars: number;
  readonly maxJobs: number;
  readonly jobSeconds: number;
  readonly routeSeconds: number;
  readonly sharedModel: boolean;
  readonly routeAhead: boolean;
  readonly maxRunUsd: number | null;
  readonly modelAttempts: number;
  readonly contextLine: boolean;

  constructor(fields: EngineLimitsFields = {}) {
    this.maxToolCalls = fields.maxToolCalls ?? MAX_TOOL_CALLS_PER_TURN;
    this.sameToolStreak = fields.sameToolStreak ?? 15;
    this.wrapUpRemainingSteps = fields.wrapUpRemainingSteps ?? WRAP_UP_REMAINING_STEPS;
    this.wrapUpAfterSeconds = fields.wrapUpAfterSeconds ?? WRAP_UP_AFTER_SECONDS;
    this.compactThresholdTokens = fields.compactThresholdTokens ?? COMPACT_TOKEN_THRESHOLD;
    this.keepTokens = fields.keepTokens ?? KEEP_TOKEN_BUDGET;
    this.toolHeartbeatSeconds = fields.toolHeartbeatSeconds ?? 8;
    this.maxSteps = fields.maxSteps ?? 500;
    this.maxRunSeconds = fields.maxRunSeconds === undefined ? 3600 : fields.maxRunSeconds;
    this.toolStallSeconds = fields.toolStallSeconds === undefined ? 300 : fields.toolStallSeconds;
    this.storeResultsFromChars = fields.storeResultsFromChars ?? 2000;
    this.resultWindowTurns = fields.resultWindowTurns ?? null;
    this.putAwayArgsFromChars = fields.putAwayArgsFromChars === undefined ? 8000 : fields.putAwayArgsFromChars;
    this.condenseResultsFromChars = fields.condenseResultsFromChars ?? null;
    this.restAfterSeconds = fields.restAfterSeconds === undefined ? 3600 : fields.restAfterSeconds;
    this.restCompactTokens = fields.restCompactTokens ?? null;
    this.restKeepTokens = fields.restKeepTokens ?? 15_000;
    this.compactNowTokens = fields.compactNowTokens ?? null;
    this.scratchpadChars = fields.scratchpadChars ?? 8000;
    this.maxJobs = fields.maxJobs ?? 3;
    this.jobSeconds = fields.jobSeconds ?? 1800;
    this.routeSeconds = fields.routeSeconds ?? 5;
    this.sharedModel = fields.sharedModel ?? false;
    this.routeAhead = fields.routeAhead ?? false;
    this.maxRunUsd = fields.maxRunUsd ?? null;
    this.modelAttempts = fields.modelAttempts ?? 10;
    this.contextLine = fields.contextLine ?? false;
    Object.freeze(this);
  }

  with(fields: EngineLimitsFields): EngineLimits {
    return new EngineLimits({ ...this, ...fields });
  }
}

export interface ToolSet {
  tools: EngineTool[];
  /** Tools served by a third party (e.g. MCP); the guard treats them as outbound. */
  external?: ReadonlySet<string>;
  /** Tool name to module name, for selections by module. */
  modules?: Record<string, string>;
}

export interface ToolRequest {
  configurable: Configurable;
  store: unknown;
  sources: SourceCollector;
  effort: string;
  retrievedContext?: RetrievedContext | null;
  /** The engine host the request is for; sub-agents run their tasks on it. */
  host?: EngineHost | null;
  /** The turn has read outside content: sub-agents start from that. */
  contentSeen?: boolean;
  /** The thread's notes (`scratchpad.ts`), for the `note` tool. */
  scratchpad?: readonly Note[];
  /** The deferred modules the thread has opened, with their tools (SPEC §27). */
  openModules?: Readonly<Record<string, readonly string[]>>;
}

export interface ToolProvider {
  policy: ToolPolicy;
  tools(request: ToolRequest): Promise<ToolSet> | ToolSet;
  /** Short human label for a tool call, shown while it runs. */
  label(name: string, args: unknown): string;
  /** A new user turn started in the run `configurable` belongs to. */
  newTurn(configurable: Configurable): void;
  /** The closed deferred module that offers the tool `name`, and its tools (SPEC §27). */
  deferredModule?(name: string, request: ToolRequest): Promise<[string, string[]] | null>;
}

export interface ModelProvider {
  modelId(configurable: Configurable): string;
  chatModel(modelId: string, effort: string): BaseChatModel;
  /** Last rewrite of the message list before it is sent. */
  prepare(messages: BaseMessage[]): BaseMessage[];
  addAttachments(messages: BaseMessage[], configurable: Configurable, modelId: string): Promise<BaseMessage[]>;
  /** The call died in transit and one retry (before any text streamed) is worth it. */
  isRetryable(error: unknown): boolean;
  /** How long the provider keeps a prompt prefix; null falls back to `restAfterSeconds`. */
  cacheTtlSeconds?(modelId: string): number | null | undefined;
  /** The model's context window in tokens; compaction stays within it (SPEC §7). */
  contextWindow?(modelId: string): number | null | undefined;
  /**
   * Send `messages` with `tools` so the provider caches their prefix, asking for no more than one
   * output token (`runtime.prewarm`, SPEC §22). Without it a host cannot prewarm.
   */
  prewarm?(modelId: string, effort: string, messages: BaseMessage[], tools: Record<string, unknown>[]): Promise<void>;
}

export interface PromptProvider {
  /** Byte-stable for the session; computed once per turn. */
  systemPrompt(configurable: Configurable, effort: string): string;
  attachmentManifest(configurable: Configurable): string;
  /**
   * Per-turn context for the trailing note. The engine appends the retrieved index itself;
   * `retrievedIndex` is for information. `subgraphResearch` is deprecated: nothing writes it.
   */
  memoryContext(
    configurable: Configurable,
    store: unknown,
    options: { subgraphResearch: unknown[] | null | undefined; retrievedIndex: string[] },
  ): Promise<string> | string;
  /** `formatPlanBlock` is the built-in renderer. */
  planBlock(plan: Record<string, unknown>[]): string;
  /** Optional; joined after the `EngineHost.loopRules` that fire. */
  loopWarning?(toolCalls: Record<string, unknown>[]): string | null | undefined;
}

/** A plan row: `{id, step_key, label, step_index, status}`. */
export type PlanRow = Record<string, unknown> & { id: unknown; step_key: string; label: string; step_index: number };

/** Runs `body` inside a persisted step row; it fails the row when `body` throws. */
export type ToolStep = <T>(body: () => Promise<T>) => Promise<T>;

export interface ToolStepRequest {
  runId: string;
  stepKey: string;
  messageId: string | null;
  ssePush: (event: Record<string, unknown>) => Promise<void> | void;
  parentStepId: string | null;
  label: string;
}

export interface RunStore {
  /** Plan rows `{id, step_key, label, step_index, status}`; null on a read failure. */
  loadPlan(runId: string): Promise<Record<string, unknown>[] | null>;
  appendStepReasoning(stepId: string, text: string): Promise<void>;
  appendMessageReasoning(messageId: string, text: string): Promise<void>;
  /** A step row around one tool call, or null to emit bare step events. */
  toolStep(request: ToolStepRequest): ToolStep | null;
  /** For the plan module: insert the approved steps, returning their rows. */
  createPlan?(
    runId: string,
    messageId: string | null,
    steps: { step_key: string; label: string }[],
  ): Promise<PlanRow[]>;
  addStep?(runId: string, stepKey: string, label: string): Promise<PlanRow>;
  /** `completed` with the step's notes, or `cancelled` with the reason. */
  setStep?(stepId: string, status: string, notes: string): Promise<void>;
  /** The plan's reasoning on the assistant message (idempotent). */
  setMessageReasoning?(messageId: string, text: string): Promise<void>;
}

export interface ResultDigester {
  /** A few sentences on what `content` holds for `question`, for its stored reference. */
  digest(tool: string, args: Record<string, unknown>, content: string, question: string): Promise<string | null>;
}

export interface Memory {
  /** Fold messages compaction is about to drop; false keeps them. `subgraphResearch` is deprecated. */
  absorb(
    configurable: Configurable,
    store: unknown,
    dropped: BaseMessage[],
    subgraphResearch: unknown[],
  ): Promise<boolean>;
}

export interface Summarizer {
  /** Shown above the summary in the trailing note. */
  readonly heading: string;
  /** `prior` with `dropped` folded in; null or empty keeps the messages. */
  summarize(prior: string, dropped: BaseMessage[], configurable: Configurable): Promise<string | null>;
}

/** A turn that ended with an answer, as turn hooks see it (SPEC §16). */
export interface FinishedTurn {
  threadId: string;
  runId: string;
  turn: number;
  /** The user's messages the agent answered, after an accepted enhancement. */
  question: string;
  answer: string;
  /** The turn read outside content: keep only the user's own words. */
  contentSeen: boolean;
  configurable: Configurable;
}

export interface TurnHook {
  afterTurn(turn: FinishedTurn): Promise<void>;
  /** With a shared model, a later turn of the thread starting before the hook ran drops it (SPEC §22). */
  readonly dropWhenSuperseded?: boolean;
}

/** A multiple-choice question: option name to what it covers. */
export class Choice {
  constructor(
    readonly instructions: string,
    readonly options: Readonly<Record<string, string>>,
  ) {
    Object.freeze(this);
  }
}

export class YesNo {
  constructor(readonly instructions: string) {
    Object.freeze(this);
  }
}

/** Per answered question `{choice, confidence}` or `{yes}`; a missing key is no answer. */
export type Answers = Record<string, { choice?: string; confidence?: number; yes?: number }>;

export interface Classifier {
  classify(text: string, questions: Readonly<Record<string, Choice | YesNo>>): Promise<Answers>;
}

export interface Route {
  effort: string;
  rewrite?: "no" | "maybe" | null;
}

export interface TurnRouter {
  route(text: string, requested: string, configurable: Configurable): Promise<Route | null>;
}

/** Receives `usage` events made outside any stream (turn hooks). */
export type OnUsage = (event: Record<string, unknown>, configurable: Configurable) => void;

export interface Citations {
  format: CitationFormat;
  /** Ids a citation may point at; null accepts any. */
  knownDocuments(configurable: Configurable): Set<number> | null;
}

export interface Exposure {
  tainted: boolean;
}

export interface ToolGuard {
  exposure(
    toolCalls: Record<string, unknown>[],
    configurable: Configurable,
    messages: BaseMessage[],
    options: { contentSeen: boolean },
  ): Exposure;
  gated(name: string): boolean;
  /** `[title, prompt, declinedResult]` when the call must wait for the user. */
  gate(
    name: string,
    args: Record<string, unknown>,
    exposure: Exposure,
    options: { outbound: boolean },
  ): [string, string, string] | null;
  confirm(toolCallId: string, title: string, prompt: string): Promise<[boolean, string]>;
  /** Mark outside content in a tool result. */
  wrap(
    name: string,
    result: unknown,
    options: { external: boolean; configurable: Configurable; cache: Record<string, unknown> },
  ): unknown;
  isContentTool(name: string): boolean;
}

export interface Enhancement {
  needsEnhancement: boolean;
  enhancedPrompt: string;
  rationale: string;
}

export interface PromptEnhancer {
  propose(original: string, recent: string[], configurable: Configurable): Promise<Enhancement | null>;
}

/** Wraps every model and tool call, e.g. to tag usage. */
export type CallTags = <T>(configurable: Configurable, fields: Record<string, unknown>, call: () => T) => T;

class NoRunStore implements RunStore {
  loadPlan(): Promise<Record<string, unknown>[] | null> {
    return Promise.resolve([]);
  }
  appendStepReasoning(): Promise<void> {
    return Promise.resolve();
  }
  appendMessageReasoning(): Promise<void> {
    return Promise.resolve();
  }
  toolStep(): ToolStep | null {
    return null;
  }
}

class NoMemory implements Memory {
  absorb(): Promise<boolean> {
    return Promise.resolve(true);
  }
}

class NoGuard implements ToolGuard {
  exposure(_calls: unknown, _configurable: unknown, _messages: unknown, options: { contentSeen: boolean }): Exposure {
    return { tainted: options.contentSeen };
  }
  gated(): boolean {
    return false;
  }
  gate(): [string, string, string] | null {
    return null;
  }
  confirm(): Promise<[boolean, string]> {
    return Promise.resolve([true, ""]);
  }
  wrap(_name: string, result: unknown): unknown {
    return result;
  }
  isContentTool(): boolean {
    return false;
  }
}

class AnyDocument implements Citations {
  format = DEFAULT_FORMAT;
  knownDocuments(): Set<number> | null {
    return null;
  }
}

export function noRunStore(): RunStore {
  return new NoRunStore();
}

export function noMemory(): Memory {
  return new NoMemory();
}

const passThrough: CallTags = (_configurable, _fields, call) => call();

export interface EngineHostFields {
  models: ModelProvider;
  prompts: PromptProvider;
  tools: ToolProvider;
  runs?: RunStore;
  memory?: Memory;
  citations?: Citations;
  guard?: ToolGuard;
  enhancer?: PromptEnhancer | null;
  digester?: ResultDigester | null;
  limits?: EngineLimits;
  /** Run keys saved with the thread as `host_keys`. */
  savedKeys?: Iterable<string>;
  callTags?: CallTags;
  summarizer?: Summarizer | null;
  turnHooks?: readonly TurnHook[];
  onUsage?: OnUsage | null;
  titles?: Titles | null;
  classifier?: Classifier | null;
  router?: TurnRouter | null;
  loopRules?: readonly NarrowCallRule[];
  /** Model prices for the run budget (`priceOf`). */
  prices?: Readonly<Record<string, Price>>;
  priceAliases?: Readonly<Record<string, string>>;
}

/** Everything the engine needs from its host: models, prompts, tools and optional parts. */
export class EngineHost {
  readonly models: ModelProvider;
  readonly prompts: PromptProvider;
  readonly tools: ToolProvider;
  readonly runs: RunStore;
  readonly memory: Memory;
  readonly citations: Citations;
  readonly guard: ToolGuard;
  readonly enhancer: PromptEnhancer | null;
  readonly digester: ResultDigester | null;
  readonly limits: EngineLimits;
  readonly savedKeys: ReadonlySet<string>;
  readonly callTags: CallTags;
  readonly summarizer: Summarizer | null;
  readonly turnHooks: readonly TurnHook[];
  readonly onUsage: OnUsage | null;
  readonly titles: Titles | null;
  readonly classifier: Classifier | null;
  readonly router: TurnRouter | null;
  readonly loopRules: readonly NarrowCallRule[];
  readonly prices: Readonly<Record<string, Price>>;
  readonly priceAliases: Readonly<Record<string, string>>;

  constructor(fields: EngineHostFields) {
    this.models = fields.models;
    this.prompts = fields.prompts;
    this.tools = fields.tools;
    this.runs = fields.runs ?? new NoRunStore();
    this.memory = fields.memory ?? new NoMemory();
    this.citations = fields.citations ?? new AnyDocument();
    this.guard = fields.guard ?? new NoGuard();
    this.enhancer = fields.enhancer ?? null;
    this.digester = fields.digester ?? null;
    this.limits = fields.limits ?? new EngineLimits();
    this.savedKeys = new Set(fields.savedKeys ?? []);
    this.callTags = fields.callTags ?? passThrough;
    this.summarizer = fields.summarizer ?? null;
    this.turnHooks = [...(fields.turnHooks ?? [])];
    this.onUsage = fields.onUsage ?? null;
    this.titles = fields.titles ?? null;
    this.classifier = fields.classifier ?? null;
    this.router = fields.router ?? null;
    this.loopRules = [...(fields.loopRules ?? [])];
    this.prices = fields.prices ?? {};
    this.priceAliases = fields.priceAliases ?? {};
  }

  /**
   * The limits for a run: with the model's context window, when its provider says one, compaction
   * starts at 60% of it (and keeps about two fifths), never later than the limits say (SPEC §7).
   */
  limitsFor(configurable: Configurable): EngineLimits {
    const window = this.models.contextWindow?.(this.models.modelId(configurable));
    if (!window || window <= 0) return this.limits;
    const threshold = Math.floor(window * COMPACT_WINDOW_SHARE);
    const keep = Math.floor(window * 0.4);
    return this.limits.with({
      compactThresholdTokens: Math.min(this.limits.compactThresholdTokens, threshold),
      keepTokens: Math.min(this.limits.keepTokens, keep),
      restKeepTokens: Math.min(this.limits.restKeepTokens, keep),
      compactNowTokens: this.limits.compactNowTokens ?? Math.floor(window * COMPACT_NOW_SHARE),
    });
  }

  /** The host with `fields` replaced (`dataclasses.replace`). */
  with(fields: Partial<EngineHostFields>): EngineHost {
    return new EngineHost({
      models: this.models,
      prompts: this.prompts,
      tools: this.tools,
      runs: this.runs,
      memory: this.memory,
      citations: this.citations,
      guard: this.guard,
      enhancer: this.enhancer,
      digester: this.digester,
      limits: this.limits,
      savedKeys: this.savedKeys,
      callTags: this.callTags,
      summarizer: this.summarizer,
      turnHooks: this.turnHooks,
      onUsage: this.onUsage,
      titles: this.titles,
      classifier: this.classifier,
      router: this.router,
      loopRules: this.loopRules,
      prices: this.prices,
      priceAliases: this.priceAliases,
      ...fields,
    });
  }
}

/** Share of the context window at which compaction starts (SPEC §7). */
export const COMPACT_WINDOW_SHARE = 0.6;

/** Share of the context window from which a failed compaction puts the messages away at once (SPEC §15). */
export const COMPACT_NOW_SHARE = 0.8;

export { CitationFormat, SourceCollector };
