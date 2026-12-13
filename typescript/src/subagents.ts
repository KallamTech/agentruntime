// Sub-agents: tasks the agent hands work to through a tool (SPEC §11). Only the answer comes back.

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { type EngineTool, ToolPolicy, type ToolRequest } from "./host.js";
import { log } from "./log.js";
import { ToolModule, type ToolModuleFields } from "./modules.js";
import { pyJsonDumps, pyStr } from "./py.js";
import { stepProgress } from "./runtime.js";
import { emitEvent } from "./streaming.js";
import { type Task, type TaskResult, TaskSession } from "./task.js";

export interface SubAgentFields {
  /** The tool name the caller sees. */
  name: string;
  /** When the caller should hand work to it, for the tool description. */
  description: string;
  task: Task;
  /** Its answer may carry outside content: the caller's guard treats it as external. */
  external?: boolean;
  /** Shown before its tools' status lines; defaults to `name`. */
  label?: string | null;
  /** The caller may run it as a background job. */
  background?: boolean;
  /** Caller tools it takes over: the caller isn't offered them while it is on. */
  takes?: Iterable<string>;
}

export class SubAgent {
  readonly name: string;
  readonly description: string;
  readonly task: Task;
  readonly external: boolean;
  readonly label: string | null;
  readonly background: boolean;
  readonly takes: ReadonlySet<string>;

  constructor(fields: SubAgentFields) {
    this.name = fields.name;
    this.description = fields.description;
    this.task = fields.task;
    this.external = fields.external ?? false;
    this.label = fields.label ?? null;
    this.background = fields.background ?? false;
    this.takes = new Set(fields.takes ?? []);
  }
}

const BACKGROUND =
  "Run it in the background: you get its answer as a message when it ends, and can " +
  "answer the user meanwhile. For work that takes a while and that the reply now " +
  "doesn't need.";

function argsSchema(agent: SubAgent) {
  const request = z.string().describe("What to do, with everything needed to do it.");
  if (!agent.background) return z.object({ request });
  return z.object({ request, background: z.boolean().default(false).describe(BACKGROUND) });
}

function answerOf(result: TaskResult): string {
  if (result.output !== null) return pyJsonDumps(result.output, { ensureAscii: false });
  if (result.pause !== null && result.pause !== undefined) {
    return `The sub-agent stopped to ask a question it cannot ask from here: ${pyStr(result.pause)}`;
  }
  return result.text || "The sub-agent returned no answer.";
}

function relay(agent: SubAgent, event: Record<string, unknown>): void {
  if (event.type === "tool_status" && event.text) {
    let text = String(event.text);
    if (text.startsWith("⏳ ")) text = text.slice(2);
    emitEvent({ type: "tool_status", text: `⏳ ${agent.label || agent.name}: ${text}` });
  }
}

function subagentTool(agent: SubAgent, request: ToolRequest): EngineTool {
  return tool(
    async (input: { request: string; background?: boolean }, config) => {
      const host = request.host;
      if (!host) throw new Error("sub-agents need ToolRequest.host");
      const parent = request.configurable;
      const toolCallId = (config as { toolCall?: { id?: string } } | undefined)?.toolCall?.id;
      const session = new TaskSession(host, agent.task, {
        store: request.store,
        parent,
        threadId: `${pyStr(parent.thread_id ?? null)}:${agent.name}:${pyStr(toolCallId ?? null)}`,
        onEvent: (event) => relay(agent, event),
      });
      const seen = Boolean(request.contentSeen) || Boolean(stepProgress().content_seen);
      const result = await session.ask(input.request, { contentSeen: seen });
      if (result.sources.length) request.sources.addExplicitSources(result.sources);
      if (result.contentSeen) stepProgress().content_seen = true;
      log.info(`subagent ${agent.name} finished: ${result.messages.length} messages`);
      return answerOf(result);
    },
    { name: agent.name, description: agent.description, schema: argsSchema(agent) },
  ) as unknown as EngineTool;
}

/** A module named after `agent` with its one tool. */
export function subagent(
  agent: SubAgent,
  options: Omit<ToolModuleFields, "name" | "build" | "policy" | "external"> = {},
): ToolModule {
  return new ToolModule({
    name: agent.name,
    build: (request) => [subagentTool(agent, request)],
    policy: new ToolPolicy({ concurrent: [agent.name], background: agent.background ? [agent.name] : [] }),
    external: agent.external,
    takes: agent.takes,
    ...options,
  });
}
