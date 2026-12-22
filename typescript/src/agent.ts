// An agent from a model and a list of tools, and the simple host it runs on.

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { BaseMessage } from "@langchain/core/messages";

import type { Configurable } from "./context.js";
import { createAgentRuntime } from "./graph.js";
import {
  EngineHost,
  type EngineHostFields,
  type EngineTool,
  type ModelProvider,
  PLAN_TOOLS,
  type PromptProvider,
  type ToolProvider,
  type ToolRequest,
  type ToolSet,
  ToolPolicy,
} from "./host.js";
import type { ResultStore } from "./results.js";
import { isOpenAITransportError } from "./retry.js";
import type { AgentRuntime } from "./runtime.js";
import { MemoryThreadStore, type ThreadStore } from "./threads.js";

export const DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant.";

/** What `makeHost` assumes without a policy: a chat host's usual tool names. */
export const CHAT_POLICY = new ToolPolicy({
  pausing: ["ask_user"],
  untracked: ["calc", "cite_sources"],
  plan: PLAN_TOOLS,
  reasoningOwners: ["propose_plan"],
});

/** One chat model for every run. */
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

/** One system prompt for every run. */
export class StaticPrompts implements PromptProvider {
  system = DEFAULT_SYSTEM_PROMPT;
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

/** The same tools for every run. */
export class StaticTools implements ToolProvider {
  available: EngineTool[];
  policy: ToolPolicy;
  external: ReadonlySet<string>;
  newTurns = 0;

  constructor(fields: { available?: EngineTool[]; policy?: ToolPolicy; external?: Iterable<string> } = {}) {
    this.available = [...(fields.available ?? [])];
    this.policy = fields.policy ?? CHAT_POLICY;
    this.external = new Set(fields.external ?? []);
  }

  tools(_request: ToolRequest): ToolSet {
    return { tools: [...this.available], external: this.external };
  }

  label(name: string, _args?: unknown): string {
    return name;
  }

  newTurn(): void {
    this.newTurns += 1;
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
    models: models ?? new StaticModels(model, modelName(model)),
    prompts: prompts ?? new StaticPrompts(),
    tools: provider,
    ...components,
  });
}

export interface CreateAgentOptions extends Omit<MakeHostOptions, "external"> {
  /** The agent's instructions; `prompts`, when given, takes its place. */
  systemPrompt?: string;
  /** Where threads are kept: in memory unless given (`PostgresThreadStore`: runs survive restarts). */
  threads?: ThreadStore;
  /** Where large tool results are kept (`PostgresResultStore`); none unless given. */
  results?: ResultStore | null;
}

/** An agent over `model` and `tools`; the other options go to the host (`EngineHost`). */
export function createAgent(
  model: BaseChatModel,
  tools?: EngineTool[] | ToolProvider | null,
  options: CreateAgentOptions = {},
): AgentRuntime {
  const { systemPrompt, prompts, threads, results, ...hostOptions } = options;
  const host = makeHost(model, tools, {
    ...hostOptions,
    prompts: prompts ?? new StaticPrompts({ system: systemPrompt ?? DEFAULT_SYSTEM_PROMPT }),
  });
  return createAgentRuntime(threads ?? new MemoryThreadStore(), { host, results });
}

/** The name `model` was made for, `"scripted"` when it names none. */
export function modelName(model: BaseChatModel): string {
  for (const attribute of ["modelName", "model"]) {
    const name = (model as unknown as Record<string, unknown>)[attribute];
    if (typeof name === "string" && name) return name;
  }
  return "scripted";
}
