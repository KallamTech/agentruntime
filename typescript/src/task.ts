// Task mode: the agent loop for a job with no chat behind it (SPEC §11). A `TaskSession` keeps the
// conversation so later prompts extend it and the provider's prompt cache serves the earlier ones.
// Structured output goes through a terminal `submit_result` tool whose arguments are the schema.

import { randomUUID } from "node:crypto";

import {
  type AIMessage,
  BaseMessage,
  HumanMessage,
  type MessageContent,
  type ToolMessage,
} from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import type { z } from "zod";

import { type Configurable, ENGINE_KEYS, RunContext } from "./context.js";
import { createAgentRuntime } from "./graph.js";
import {
  type EngineHost,
  type EngineLimits,
  type ModelProvider,
  noMemory,
  noRunStore,
  type PromptProvider,
  type Summarizer,
  ToolPolicy,
} from "./host.js";
import { isAI, isTool } from "./messages.js";
import { ModularTools, ToolModule } from "./modules.js";
import { pyRstrip, pyStr, pyStrip } from "./py.js";
import { FAILED } from "./repeats.js";
import { type AgentRuntime, Resume } from "./runtime.js";
import { emitEvent } from "./streaming.js";
import { reportUsage } from "./usage.js";
import { MemoryThreadStore, type ThreadStore } from "./threads.js";

export { reportUsage };

export const SUBMIT_TOOL = "submit_result";

const SUBMIT_NOTE = `When you have the result, call \`${SUBMIT_TOOL}\` with it. That call ends the task; write nothing after it.`;
const SUBMIT_NUDGE = `Call \`${SUBMIT_TOOL}\` with the result now.`;

/** `summarize(prior, dropped) -> summary`: what compaction drops, folded into a running summary. */
export type Summarize = (prior: string, dropped: BaseMessage[]) => Promise<string>;

/** A zod object schema for a task's structured output. */
export type OutputSchema = z.ZodType<Record<string, unknown>>;

export interface TaskFields {
  instructions: string;
  modules?: ToolModule[];
  /** null: the host's model provider picks, as for chat. */
  model?: string | null;
  effort?: string;
  /** The task returns its result through `submit_result` with these arguments. */
  output?: OutputSchema | null;
  limits?: EngineLimits | null;
  /** Shown in logs and usage tags. */
  name?: string;
  summarize?: Summarize | null;
  /** Each prompt's turn shows the modules' `context` for it as its memory context. */
  moduleContext?: boolean;
}

export class Task {
  readonly instructions: string;
  readonly modules: ToolModule[];
  readonly model: string | null;
  readonly effort: string;
  readonly output: OutputSchema | null;
  readonly limits: EngineLimits | null;
  readonly name: string;
  readonly summarize: Summarize | null;
  readonly moduleContext: boolean;

  constructor(fields: TaskFields) {
    this.instructions = fields.instructions;
    this.modules = [...(fields.modules ?? [])];
    this.model = fields.model ?? null;
    this.effort = fields.effort ?? "thinking";
    this.output = fields.output ?? null;
    this.limits = fields.limits ?? null;
    this.name = fields.name ?? "task";
    this.summarize = fields.summarize ?? null;
    this.moduleContext = fields.moduleContext ?? false;
  }
}

export interface TaskResult {
  text: string;
  output: Record<string, unknown> | null;
  /** The question the run paused on; answer with `session.resume`. */
  pause: unknown;
  /** Messages this ask added. */
  messages: BaseMessage[];
  events: Record<string, unknown>[];
  usage: Record<string, number>;
  /** Citable sources the thread has collected so far. */
  sources: Record<string, unknown>[];
  /** The thread has read outside content. */
  contentSeen: boolean;
}

export const FINDINGS_HEADING = "## Findings so far";

/** `Task.summarize` as the task's summarizer: the summary lives in the thread's state. */
class TaskSummarizer implements Summarizer {
  readonly heading = FINDINGS_HEADING;

  constructor(private readonly summarizeFn: Summarize) {}

  async summarize(prior: string, dropped: BaseMessage[]): Promise<string | null> {
    return await this.summarizeFn(prior, [...dropped]);
  }
}

class TaskPrompts implements PromptProvider {
  /** The text of the prompt being answered. */
  prompt = "";

  constructor(
    private readonly instructions: string,
    private readonly modules: readonly ToolModule[] = [],
  ) {}

  systemPrompt(): string {
    return this.instructions;
  }

  attachmentManifest(): string {
    return "";
  }

  async memoryContext(configurable: Configurable, store: unknown): Promise<string> {
    const parts: string[] = [];
    for (const module of this.modules) {
      if (module.context) parts.push(pyStrip(await module.context(configurable, store, this.prompt)));
    }
    return parts.filter(Boolean).join("\n\n");
  }

  planBlock(): string {
    return "";
  }

  loopWarning(): string | null {
    return null;
  }
}

/** The host's models for a task: its model when pinned, and none of the host's attachments. */
function taskModels(models: ModelProvider, modelId: string | null): ModelProvider {
  const provider: ModelProvider = {
    modelId: (configurable) => modelId || models.modelId(configurable),
    chatModel: (id, effort) => models.chatModel(id, effort),
    prepare: (messages) => models.prepare(messages),
    addAttachments: (messages) => Promise.resolve(messages),
    isRetryable: (error) => models.isRetryable(error),
  };
  if (models.cacheTtlSeconds) provider.cacheTtlSeconds = (id) => models.cacheTtlSeconds!(id);
  if (models.contextWindow) provider.contextWindow = (id) => models.contextWindow!(id);
  if (models.prewarm) provider.prewarm = (id, effort, messages, tools) => models.prewarm!(id, effort, messages, tools);
  return provider;
}

function submitModule(output: OutputSchema): ToolModule {
  const submit = tool(() => "Submitted.", {
    name: SUBMIT_TOOL,
    description: "Return the task's result. Ends the task.",
    schema: output as never,
  });
  return new ToolModule({
    name: "submit",
    build: () => [submit],
    policy: new ToolPolicy({ untracked: [SUBMIT_TOOL], terminal: [SUBMIT_TOOL] }),
  });
}

/** `host` narrowed to `task`: its instructions, modules and model; no plan, memory, turn hooks or titles. */
export function taskHost(host: EngineHost, task: Task): EngineHost {
  const modules = [...task.modules];
  let instructions = task.instructions;
  if (task.output) {
    modules.push(submitModule(task.output));
    instructions = `${pyRstrip(instructions)}\n\n${SUBMIT_NOTE}`;
  }
  return host.with({
    models: taskModels(host.models, task.model),
    prompts: new TaskPrompts(instructions, task.moduleContext ? modules : []),
    tools: new ModularTools(modules, { label: (name, args) => host.tools.label(name, args) }),
    runs: noRunStore(),
    memory: noMemory(),
    enhancer: null,
    digester: null,
    limits: task.limits ?? host.limits,
    summarizer: task.summarize ? new TaskSummarizer(task.summarize) : null,
    turnHooks: [],
    titles: null,
  });
}

function textOf(message: BaseMessage): string {
  const content: unknown = message.content;
  if (typeof content === "string") return content;
  return ((content as unknown[]) ?? [])
    .filter((p) => p && typeof p === "object" && (p as Record<string, unknown>).type === "text")
    .map((p) => String((p as Record<string, unknown>).text ?? ""))
    .join("");
}

function usageOf(messages: readonly BaseMessage[]): Record<string, number> {
  const total: Record<string, number> = {};
  for (const m of messages) {
    const meta = ((m as AIMessage).usage_metadata ?? {}) as Record<string, unknown>;
    for (const key of ["input_tokens", "output_tokens", "total_tokens"]) {
      total[key] = (total[key] ?? 0) + Math.trunc(Number(meta[key] || 0));
    }
    const cached = ((meta.input_token_details as Record<string, unknown> | undefined) ?? {}).cache_read || 0;
    total.cached_tokens = (total.cached_tokens ?? 0) + Math.trunc(Number(cached));
  }
  return total;
}

function reportCall(call: Record<string, unknown>, task: string): void {
  emitEvent({ ...Object.fromEntries(Object.entries(call).filter(([k]) => k !== "type")), type: "usage", task });
}

function submitted(messages: readonly BaseMessage[], output: OutputSchema): Record<string, unknown> | null {
  const ok = new Set(
    messages
      .filter((m): m is ToolMessage => isTool(m) && m.name === SUBMIT_TOOL && !pyStr(m.content).startsWith(FAILED))
      .map((m) => m.tool_call_id),
  );
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (!isAI(m)) continue;
    for (const call of m.tool_calls ?? []) {
      if (call.name === SUBMIT_TOOL && call.id && ok.has(call.id)) return output.parse(call.args);
    }
  }
  return null;
}

export interface TaskSessionOptions {
  store?: unknown;
  threads?: ThreadStore;
  threadId?: string;
  /** Host keys for the task's tools. */
  context?: Configurable;
  /** A run's configurable: passes on its host keys, user, session and features. */
  parent?: Configurable;
  onEvent?: (event: Record<string, unknown>) => void;
  /** Aborting it stops the task's run. */
  signal?: AbortSignal;
}

/** One task conversation; each `ask` extends it. */
export class TaskSession {
  readonly task: Task;
  readonly host: EngineHost;
  readonly runtime: AgentRuntime;
  readonly threadId: string;
  private readonly parent: Configurable;
  private readonly context: Configurable;
  private readonly onEvent: ((event: Record<string, unknown>) => void) | null;
  private readonly signal: AbortSignal | undefined;

  constructor(host: EngineHost, task: Task, options: TaskSessionOptions = {}) {
    this.task = task;
    this.host = taskHost(host, task);
    this.runtime = createAgentRuntime(options.threads ?? new MemoryThreadStore(), {
      host: this.host,
      store: options.store,
    });
    this.threadId = options.threadId ?? `task-${randomUUID()}`;
    this.parent = { ...(options.parent ?? {}) };
    this.context = {
      ...Object.fromEntries(Object.entries(this.parent).filter(([k]) => !ENGINE_KEYS.has(k))),
      ...(options.context ?? {}),
      task: task.name,
    };
    this.onEvent = options.onEvent ?? null;
    this.signal = options.signal;
  }

  private config(): { configurable: Configurable } {
    const run = new RunContext({
      threadId: this.threadId,
      runId: randomUUID(),
      sessionId: this.parent.session_id ?? null,
      userId: (this.parent.user_id as string | null | undefined) ?? null,
      effort: this.task.effort,
      model: this.task.model,
      features: (this.parent.features as Record<string, unknown> | undefined) ?? {},
    });
    return { configurable: run.configurable(this.context) };
  }

  /** `contentSeen`: the prompt may carry outside content (the caller read some). */
  async ask(
    prompt: string | MessageContent | BaseMessage,
    options: { contentSeen?: boolean } = {},
  ): Promise<TaskResult> {
    const message = prompt instanceof BaseMessage ? prompt : new HumanMessage({ content: prompt });
    if (this.host.prompts instanceof TaskPrompts) this.host.prompts.prompt = textOf(message);
    const turn: Record<string, unknown> = { messages: [message] };
    if (options.contentSeen) turn.content_seen = true;
    const result = await this.run(turn);
    if (this.task.output && result.output === null && result.pause === null) {
      const nudged = await this.run({ messages: [new HumanMessage(SUBMIT_NUDGE)] });
      nudged.messages = [...result.messages, ...nudged.messages];
      nudged.events = [...result.events, ...nudged.events];
      nudged.usage = usageOf(nudged.messages);
      nudged.contentSeen = nudged.contentSeen || result.contentSeen;
      return nudged;
    }
    return result;
  }

  resume(answer: unknown): Promise<TaskResult> {
    return this.run(new Resume(answer));
  }

  async messages(): Promise<BaseMessage[]> {
    const state = await this.runtime.getState(this.config());
    return [...((state.values.messages as BaseMessage[] | undefined) ?? [])];
  }

  private async run(input: Record<string, unknown> | Resume): Promise<TaskResult> {
    const config = this.config();
    const before = new Set((await this.messages()).map((m) => m.id));
    const events: Record<string, unknown>[] = [];
    for await (const [kind, payload] of this.runtime.stream(input, config, { signal: this.signal })) {
      if (kind !== "custom" || !payload || typeof payload !== "object") continue;
      const event = payload as Record<string, unknown>;
      events.push(event);
      if (event.type === "model_call") reportCall(event, this.task.name);
      this.onEvent?.(event);
    }
    const state = await this.runtime.getState(config);
    const added = ((state.values.messages as BaseMessage[] | undefined) ?? []).filter((m) => !before.has(m.id));
    const answer = [...added].reverse().find((m) => isAI(m));
    return {
      text: answer ? textOf(answer) : "",
      output: this.task.output ? submitted(added, this.task.output) : null,
      pause: state.pending ? state.pending.value : null,
      messages: added,
      events,
      usage: usageOf(added),
      sources: [...((state.values.sources as Record<string, unknown>[] | undefined) ?? [])],
      contentSeen: Boolean(state.values.content_seen),
    };
  }
}

/** Run `task` once on `prompt`. */
export function runTask(
  host: EngineHost,
  task: Task,
  prompt: string | MessageContent | BaseMessage,
  options: TaskSessionOptions = {},
): Promise<TaskResult> {
  return new TaskSession(host, task, options).ask(prompt);
}
