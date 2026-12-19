// Hosts for the live benchmark: Kallam's wiring of the engine, with every model call on local Ollama.

import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { BaseMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { AuxModel } from "../../src/aux-model.js";
import { ModelClassifier } from "../../src/classify.js";
import type { Configurable } from "../../src/context.js";
import { DIGEST_INSTRUCTIONS, ModelDigester } from "../../src/digest.js";
import { ModelEnhancer } from "../../src/enhancer.js";
import { FollowUps } from "../../src/followups.js";
import {
  EngineHost,
  EngineLimits,
  type ModelProvider,
  type PlanRow,
  type PromptProvider,
  ToolPolicy,
  type TurnHook,
} from "../../src/host.js";
import { MemoryExtractor } from "../../src/memory-extract.js";
import { ModularTools, ToolModule } from "../../src/modules.js";
import { formatPlanBlock, planModule } from "../../src/plan.js";
import { interrupt } from "../../src/runtime.js";
import { ClassifierRouter } from "../../src/router.js";
import { ModelSummarizer } from "../../src/summary.js";
import { SubAgent, subagent } from "../../src/subagents.js";
import { Task } from "../../src/task.js";
import { RecordingRunStore } from "../../src/testing.js";
import { Titles } from "../../src/titles.js";
import { TurnNotes } from "../../src/turn-notes.js";
import { ASK_USER, CALC, JOBS, SCRATCHPAD } from "../../src/tools/index.js";

import { DOCS, docText, search } from "./corpus.js";
import { ApiChat, prewarmApi } from "./api.js";
import { OllamaChat, prewarmOllama } from "./ollama.js";

export const MODEL = process.env.AGENTRUNTIME_LIVE_MODEL ?? "gemma4:e4b-mlx";

export const SYSTEM_PROMPT = `You are Kallam, an AI assistant for lawyers working on a case. You have the case's documents and tools to search and read them.

How to work:
- Answer questions about the case from the documents, never from memory. Search first, then read the pages you need.
- Cite every fact you take from a document as [Document N, Page P], using the numbers in the tool output.
- When you need arithmetic (totals, differences, dates), use the calc tool rather than doing it in your head.
- Several independent lookups may be made in one step: call the tools together.
- If the request is ambiguous in a way that changes the answer, ask the user with ask_user; otherwise make a reasonable assumption and say what you assumed.
- Keep answers short and direct: lead with the answer, then the support. Use bullet points for lists.
- Write in the user's language.
- Do not invent documents, clauses, dates or amounts. If the documents do not say, say so.
- For long multi-document jobs you can hand work to the helper; set background when the user does not need the result in this reply.
- Never send letters or emails without the user's confirmation: the send_letter tool asks them.

The case: a commercial lease dispute between Meridian Property Holdings GmbH (landlord) and Brightline Coffee Roasters Ltd (tenant) over unpaid rent and a failing heating system at Unit 4, Harbour Point, Hamburg.`;

/** About 5k more tokens of standing guidance, the size of a production system prompt. */
const EXTRA_GUIDANCE = Array.from(
  { length: 40 },
  (_, i) =>
    `Guidance ${i + 1}: when the user asks about ${["deadlines", "payments", "notices", "obligations", "remedies", "evidence", "correspondence", "risks"][i % 8]}, check every document that could bear on it, quote the operative wording, give the date or amount exactly as written, and point out any conflict between documents, any missing document that would settle the point, and what the user could do next. Prefer primary documents (the lease, invoices, letters) over summaries such as meeting notes, and say which you relied on.`,
).join("\n");

export interface HostOptions {
  /** "kallam": titles, router, enhancer, digester, summarizer, memories and follow-ups, all on the local model. */
  builtins: "none" | "kallam";
  largePrompt?: boolean;
  /** Ollama thinking on calls made with effort "thinking". */
  think?: boolean;
  limits?: EngineLimits;
  helper?: boolean;
  plan?: boolean;
  /** Milliseconds every case tool waits, standing in for a database or search service. */
  toolLatencyMs?: number;
  /** `limits.sharedModel`: side work waits for the turns. */
  shared?: boolean;
  /** Kallam's built-ins without the router. */
  noRouter?: boolean;
  /** Every model call on the cloud API (api.ts) instead of Ollama. */
  api?: boolean;
  /** `limits.routeAhead`: the first call starts while the router decides. */
  routeAhead?: boolean;
  /** Memories and follow-ups from one call (`TurnNotes`). */
  turnNotes?: boolean;
}

export class LiveModels implements ModelProvider {
  private readonly cache = new Map<string, BaseChatModel>();

  constructor(
    private readonly think: boolean,
    private readonly api = false,
  ) {}

  modelId(configurable: Configurable): string {
    return (configurable.model as string | undefined) || "main";
  }

  chatModel(modelId: string, effort: string): BaseChatModel {
    const think = this.think && effort === "thinking" && modelId === "main";
    const key = `${modelId}:${think}`;
    let model = this.cache.get(key);
    if (!model) {
      model = (this.api
        ? new ApiChat({ label: modelId, effort: think ? "thinking" : "fast" })
        : new OllamaChat({ model: MODEL, label: modelId, think })) as unknown as BaseChatModel;
      this.cache.set(key, model);
    }
    return model;
  }

  prepare(messages: BaseMessage[]): BaseMessage[] {
    return messages;
  }

  addAttachments(messages: BaseMessage[]): Promise<BaseMessage[]> {
    return Promise.resolve(messages);
  }

  isRetryable(): boolean {
    return false;
  }

  cacheTtlSeconds(): number | null {
    return null;
  }

  contextWindow(): number {
    return this.api ? 400_000 : 32768;
  }

  prewarm(_modelId: string, _effort: string, messages: BaseMessage[], tools: Record<string, unknown>[]): Promise<void> {
    return this.api ? prewarmApi(messages, tools) : prewarmOllama(MODEL, messages, tools);
  }
}

class LivePrompts implements PromptProvider {
  constructor(private readonly system: string) {}

  /** `prompt_nonce` stands in for a model whose prompt cache was lost (restart, reload). */
  systemPrompt(configurable: Configurable): string {
    const nonce = configurable.prompt_nonce as string | undefined;
    return nonce ? `[session ${nonce}]\n${this.system}` : this.system;
  }

  attachmentManifest(): string {
    return "";
  }

  memoryContext(configurable: Configurable): string {
    const memories = (configurable.memories as string[] | undefined) ?? [];
    return memories.length ? `What you remember about this user:\n${memories.map((m) => `- ${m}`).join("\n")}` : "";
  }

  planBlock(plan: Record<string, unknown>[]): string {
    return formatPlanBlock(plan);
  }

  loopWarning(): string | null {
    return null;
  }
}

/** Plan rows in memory, for the plan module. */
class PlanRuns extends RecordingRunStore {
  rows: PlanRow[] = [];
  private seq = 0;

  override loadPlan(): Promise<Record<string, unknown>[] | null> {
    return Promise.resolve(this.rows.map((r) => ({ ...r })));
  }

  createPlan(
    _runId: string,
    _messageId: string | null,
    steps: { step_key: string; label: string }[],
  ): Promise<PlanRow[]> {
    this.rows = steps.map((s, i) => ({
      id: ++this.seq,
      step_key: s.step_key,
      label: s.label,
      step_index: i,
      status: "pending",
    }));
    return Promise.resolve(this.rows);
  }

  addStep(_runId: string, stepKey: string, label: string): Promise<PlanRow> {
    const row = { id: ++this.seq, step_key: stepKey, label, step_index: this.rows.length, status: "pending" };
    this.rows.push(row);
    return Promise.resolve(row);
  }

  setStep(stepId: string, status: string): Promise<void> {
    for (const row of this.rows) if (String(row.id) === String(stepId)) row.status = status;
    return Promise.resolve();
  }

  setMessageReasoning(): Promise<void> {
    return Promise.resolve();
  }
}

const wait = (ms: number) => (ms ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve());

export function caseTools(latencyMs = 0): ToolModule {
  return new ToolModule({
    name: "case",
    build: () => [
      tool(
        async () => {
          await wait(latencyMs);
          return DOCS.map((d) => `Document ${d.id}: ${d.title} (${d.pages.length} pages)`).join("\n");
        },
        { name: "list_documents", description: "List the case's documents with their numbers.", schema: z.object({}) },
      ),
      tool(
        async ({ query }: { query: string }) => {
          await wait(latencyMs);
          return search(query);
        },
        {
          name: "search_documents",
          description:
            "Search the case documents. Returns the best matching pages with their document and page numbers.",
          schema: z.object({ query: z.string().describe("Words to look for") }),
        },
      ),
      tool(
        async ({ document }: { document: number }) => {
          await wait(latencyMs);
          const doc = DOCS.find((d) => d.id === Number(document));
          return doc ? docText(doc) : `No document ${document}.`;
        },
        {
          name: "read_document",
          description: "Read a whole document by its number.",
          schema: z.object({ document: z.number().int().describe("Document number") }),
        },
      ),
      tool(
        ({ to, subject }: { to: string; subject: string; body: string }) => {
          const answer = interrupt({ type: "input_request", prompt: `Send "${subject}" to ${to}?` });
          return answer === "yes" ? `Sent to ${to}.` : "The user did not approve; nothing was sent.";
        },
        {
          name: "send_letter",
          description: "Send a letter or email on the user's behalf. Asks the user to confirm first.",
          schema: z.object({ to: z.string(), subject: z.string(), body: z.string() }),
        },
      ),
    ],
    policy: new ToolPolicy({
      pausing: ["send_letter"],
      untracked: ["send_letter"],
      concurrent: ["search_documents", "read_document", "list_documents"],
    }),
  });
}

const HELPER = new Task({
  name: "helper",
  instructions:
    "You do one job for another assistant, who will use your report to answer the user. Search and read the case documents the job needs, then report what you found, citing [Document N, Page P]. Keep the report as short as the job allows.",
  modules: [caseTools(), CALC],
  effort: "fast",
  limits: new EngineLimits({ maxToolCalls: 20 }),
});

export function buildHost(options: HostOptions): {
  host: EngineHost;
  runs: PlanRuns;
  saved: Record<string, unknown[]>;
} {
  const models = new LiveModels(options.think ?? false, options.api ?? false);
  const runs = new PlanRuns();
  const saved: Record<string, unknown[]> = { titles: [], memories: [], followups: [] };
  const modules: ToolModule[] = [caseTools(options.toolLatencyMs ?? 0), CALC, ASK_USER, SCRATCHPAD];
  if (options.helper !== false) {
    modules.push(
      subagent(
        new SubAgent({
          name: "helper",
          description:
            "Hand a self-contained job to a helper with the document tools. Write everything it needs into the request. It returns a cited report. Several calls in one turn run at the same time.",
          task: HELPER,
          background: true,
        }),
      ),
      JOBS,
    );
  }
  if (options.plan) modules.push(planModule({ approvalFrom: 99 }));
  const system = options.largePrompt ? `${SYSTEM_PROMPT}\n\n${EXTRA_GUIDANCE}` : SYSTEM_PROMPT;
  let host = new EngineHost({
    models,
    prompts: new LivePrompts(system),
    tools: new ModularTools(modules),
    runs,
    limits: (options.limits ?? new EngineLimits({ maxToolCalls: 25 })).with({
      sharedModel: options.shared ?? false,
      routeAhead: options.routeAhead ?? false,
    }),
  });
  if (options.builtins === "kallam") {
    const aux = new AuxModel({ models, modelId: "aux" });
    const quick = new AuxModel({ models, modelId: "aux", timeoutSeconds: 8 });
    const classifier = new ModelClassifier(quick);
    const memories = new MemoryExtractor({
      model: aux,
      save: async (_c, found) => void saved.memories!.push(...found),
    });
    const followUps = new FollowUps({ model: aux, save: async (_c, s) => void saved.followups!.push(s) });
    const hooks: TurnHook[] = options.turnNotes
      ? [new TurnNotes({ model: aux, memories, followUps })]
      : [memories, followUps];
    host = host.with({
      titles: new Titles({ model: aux, save: async (_c, title) => void saved.titles!.push(title) }),
      router: options.noRouter ? null : new ClassifierRouter({ classifier }),
      classifier,
      enhancer: new ModelEnhancer({ model: quick }),
      digester: new ModelDigester({ model: aux, instructions: DIGEST_INSTRUCTIONS }),
      summarizer: new ModelSummarizer({ model: aux }),
      turnHooks: hooks,
    });
  }
  return { host, runs, saved };
}
