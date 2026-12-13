// Fakes for driving the engine in tests without a model provider or a host app.

import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { BaseChatModel, type BaseChatModelParams } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage } from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";
import type { Runnable } from "@langchain/core/runnables";

import type { Configurable } from "./context.js";
import { sleep, withScope, yieldNow } from "./engine-context.js";
import {
  EngineHost,
  type EngineHostFields,
  type EngineTool,
  type ModelProvider,
  PLAN_TOOLS,
  type PlanRow,
  type PromptProvider,
  type RunStore,
  type ToolProvider,
  type ToolRequest,
  type ToolSet,
  type ToolStep,
  type ToolStepRequest,
  ToolPolicy,
} from "./host.js";
import { isOpenAITransportError } from "./retry.js";

/** What `makeHost` assumes without a policy: a chat host's usual tool names. */
export const CHAT_POLICY = new ToolPolicy({
  pausing: ["ask_user"],
  untracked: ["calc", "cite_sources"],
  plan: PLAN_TOOLS,
  reasoningOwners: ["propose_plan"],
});

export interface Binding {
  tools: string[];
  tool_choice: unknown;
}

export interface ScriptedChatModelFields extends BaseChatModelParams {
  /** Replies in order: a message, or an Error the call throws. */
  responses: (AIMessage | Error)[];
  /** Seconds each call waits, standing in for provider latency; without it a call still yields to the event loop once, as a request would. */
  latency?: number;
}

/** Replies with `responses` in order and records what it was sent. */
export class ScriptedChatModel extends BaseChatModel {
  responses: (AIMessage | Error)[];
  calls: BaseMessage[][] = [];
  bindings: Binding[] = [];
  /** The binding each call was made with (no tools: empty). */
  callBindings: Binding[] = [];
  bound: Binding | null = null;
  latency: number;

  constructor(fields: ScriptedChatModelFields) {
    super(fields);
    this.responses = [...fields.responses];
    this.latency = fields.latency ?? 0;
  }

  _llmType(): string {
    return "scripted";
  }

  async _generate(
    messages: BaseMessage[],
    _options: this["ParsedCallOptions"],
    _runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    await (this.latency ? sleep(this.latency * 1000) : yieldNow());
    this.calls.push([...messages]);
    this.callBindings.push(this.bound ?? { tools: [], tool_choice: null });
    this.bound = null;
    const response = this.responses.shift();
    if (response === undefined) throw new Error(`model called ${this.calls.length} times, script exhausted`);
    if (response instanceof Error) throw response;
    const text = typeof response.content === "string" ? response.content : "";
    return { generations: [{ message: response, text }] };
  }

  override bindTools(tools: unknown[], kwargs?: { tool_choice?: unknown }): Runnable {
    const names = tools.map((t) => {
      const tool = t as { function?: { name: string }; name?: string };
      return tool.function ? tool.function.name : String(tool.name);
    });
    this.bound = { tools: names, tool_choice: kwargs?.tool_choice ?? null };
    this.bindings.push(this.bound);
    return this as unknown as Runnable;
  }
}

/** Run `fn`, collecting what it streams (custom events by default) into `events`. */
export function capturedInto<T>(events: unknown[], fn: () => T, kinds: string[] = ["custom"]): T {
  return withScope(
    {
      writer: (kind, payload) => {
        if (kinds.includes(kind)) events.push(payload);
      },
    },
    fn,
  );
}

/** An assistant message calling `name` with `args`. */
export function toolCall(name: string, callId: string, args: Record<string, unknown> = {}): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id: callId, type: "tool_call" }] });
}

export class StaticModels implements ModelProvider {
  constructor(
    readonly model: BaseChatModel,
    readonly modelName = "scripted",
  ) {}

  modelId(configurable: Configurable): string {
    return (configurable.model as string | undefined) || this.modelName;
  }

  chatModel(_modelId: string, _effort: string): BaseChatModel {
    return this.model;
  }

  prepare(messages: BaseMessage[]): BaseMessage[] {
    return messages;
  }

  addAttachments(messages: BaseMessage[]): Promise<BaseMessage[]> {
    return Promise.resolve(messages);
  }

  isRetryable(error: unknown): boolean {
    return isOpenAITransportError(error);
  }
}

export class StaticPrompts implements PromptProvider {
  system = "You are a test agent.";
  memory = "";

  constructor(fields: { system?: string; memory?: string } = {}) {
    if (fields.system !== undefined) this.system = fields.system;
    if (fields.memory !== undefined) this.memory = fields.memory;
  }

  systemPrompt(): string {
    return this.system;
  }

  attachmentManifest(): string {
    return "";
  }

  memoryContext(): string {
    return this.memory;
  }

  planBlock(plan: Record<string, unknown>[]): string {
    if (!plan.length) return "";
    return "Plan:\n" + plan.map((row) => `- [${String(row.status)}] ${String(row.label)}`).join("\n");
  }

  loopWarning(): string | null {
    return null;
  }
}

export class StaticTools implements ToolProvider {
  available: EngineTool[];
  policy: ToolPolicy;
  external: ReadonlySet<string>;
  newTurns = 0;
  requests: ToolRequest[] = [];

  constructor(fields: { available?: EngineTool[]; policy?: ToolPolicy; external?: Iterable<string> } = {}) {
    this.available = [...(fields.available ?? [])];
    this.policy = fields.policy ?? CHAT_POLICY;
    this.external = new Set(fields.external ?? []);
  }

  tools(request: ToolRequest): ToolSet {
    this.requests.push(request);
    return { tools: [...this.available], external: this.external };
  }

  label(name: string, _args?: unknown): string {
    return name;
  }

  newTurn(): void {
    this.newTurns += 1;
  }
}

export interface RecordedStep {
  run_id: string;
  step_key: string;
  parent_step_id: string | null;
  status?: string;
}

/** A run store that keeps plan rows, reasoning and tool steps in memory. */
export class RecordingRunStore implements RunStore {
  plan: Record<string, unknown>[] = [];
  stepReasoning = new Map<string, string[]>();
  messageReasoning = new Map<string, string[]>();
  toolSteps: RecordedStep[] = [];

  loadPlan(_runId?: string): Promise<Record<string, unknown>[] | null> {
    return Promise.resolve([...this.plan]);
  }

  appendStepReasoning(stepId: string, text: string): Promise<void> {
    this.stepReasoning.set(stepId, [...(this.stepReasoning.get(stepId) ?? []), text]);
    return Promise.resolve();
  }

  appendMessageReasoning(messageId: string, text: string): Promise<void> {
    this.messageReasoning.set(messageId, [...(this.messageReasoning.get(messageId) ?? []), text]);
    return Promise.resolve();
  }

  toolStep(request: ToolStepRequest): ToolStep {
    const record: RecordedStep = {
      run_id: request.runId,
      step_key: request.stepKey,
      parent_step_id: request.parentStepId,
    };
    const steps = this.toolSteps;
    return async <T>(body: () => Promise<T>): Promise<T> => {
      record.status = "running";
      steps.push(record);
      try {
        const result = await body();
        record.status = "completed";
        return result;
      } catch (error) {
        record.status = "failed";
        throw error;
      }
    };
  }
}

/** A run store that also keeps plan rows per run, with ids `p1`, `p2`, … (the plan module). */
export class RecordingPlanStore extends RecordingRunStore {
  plans = new Map<string, PlanRow[]>();
  notes = new Map<string, string>();
  reasoning = new Map<string, string>();
  created: { runId: string; row: PlanRow }[] = [];

  override loadPlan(runId: string): Promise<Record<string, unknown>[] | null> {
    return Promise.resolve((this.plans.get(runId) ?? []).map((row) => ({ ...row })));
  }

  private row(runId: string, stepKey: string, label: string): PlanRow {
    const planRows = this.plans.get(runId) ?? [];
    this.plans.set(runId, planRows);
    const row: PlanRow = {
      id: `p${this.created.length + 1}`,
      step_key: stepKey,
      label,
      step_index: planRows.length,
      status: "pending",
    };
    planRows.push(row);
    this.created.push({ runId, row });
    return { ...row };
  }

  createPlan(
    runId: string,
    _messageId: string | null,
    steps: { step_key: string; label: string }[],
  ): Promise<PlanRow[]> {
    return Promise.resolve(steps.map((s) => this.row(runId, s.step_key, s.label)));
  }

  addStep(runId: string, stepKey: string, label: string): Promise<PlanRow> {
    return Promise.resolve(this.row(runId, stepKey, label));
  }

  setStep(stepId: string, status: string, notes: string): Promise<void> {
    for (const entry of this.created) if (entry.row.id === stepId) entry.row.status = status;
    this.notes.set(stepId, notes);
    return Promise.resolve();
  }

  setMessageReasoning(messageId: string, text: string): Promise<void> {
    this.reasoning.set(messageId, text);
    return Promise.resolve();
  }

  /** Every row, in creation order, with its run and notes. */
  rows(): Record<string, unknown>[] {
    return this.created.map((e) => ({
      run_id: e.runId,
      ...e.row,
      notes: this.notes.get(String(e.row.id)) ?? "",
    }));
  }
}

export interface MakeHostOptions extends Partial<Omit<EngineHostFields, "tools" | "prompts">> {
  policy?: ToolPolicy;
  external?: Iterable<string>;
  prompts?: PromptProvider;
}

/** An `EngineHost` over `model` and `tools` (a list, or any tool provider). */
export function makeHost(
  model: BaseChatModel,
  tools?: EngineTool[] | ToolProvider | null,
  options: MakeHostOptions = {},
): EngineHost {
  const { policy, external, prompts, models, ...components } = options;
  let provider: ToolProvider;
  if (tools === undefined || tools === null || Array.isArray(tools)) {
    provider = new StaticTools({ available: tools ?? [], policy: policy ?? CHAT_POLICY, external: external ?? [] });
  } else {
    provider = tools;
    if (policy !== undefined) provider.policy = policy;
  }
  return new EngineHost({
    models: models ?? new StaticModels(model),
    prompts: prompts ?? new StaticPrompts(),
    tools: provider,
    ...components,
  });
}
