// The agent: its steps, routes and tool execution, assembled into an `AgentRuntime` (SPEC §3, §5).

import { randomUUID } from "node:crypto";

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { ToolCall } from "@langchain/core/messages/tool";

import { messageText } from "./aux-model.js";
import { RunSpend, runLimit } from "./budget.js";
import { SourceCollector } from "./citations.js";
import { condense } from "./condense.js";
import { wrappedTag } from "./guard.js";
import type { Configurable, RunConfig } from "./context.js";
import type { EngineHost, EngineLimits, EngineTool, FinishedTurn, ToolRequest, ToolStep } from "./host.js";
import { currentJobs, detached, listedJobs, STARTED } from "./jobs.js";
import { log } from "./log.js";
import { currentAssistantMessageId } from "./message-ref.js";
import { CUT_OFF_DELIVERY_NOTE, CUT_OFF_NOTE, sanitizeToolPairs, toolCallsOf } from "./message-sanitize.js";
import { isAI, isHuman, toolCalls } from "./messages.js";
import { OPEN_MODULES_KEY, type OpenModules, openedOnCall, selected } from "./modules.js";
import { agentNode, prewarmRequest } from "./nodes/agent.js";
import { compactMessages } from "./nodes/compact.js";
import { consumePending, enhancingAhead, startTurn } from "./nodes/consume-pending.js";
import { promptEnhancerAsk, promptEnhancerPropose } from "./nodes/prompt-enhancer.js";
import { segment, segmentExcluding } from "./profiling.js";
import type { SideWork } from "./side-work.js";
import { scope } from "./engine-context.js";
import { pyStr, pyStrip } from "./py.js";
import { callKey, TurnCalls } from "./repeats.js";
import {
  evictable,
  makeRecallTool,
  questionOf,
  RECALL_TOOL,
  RESULTS_MODULE,
  type ResultStore,
  storedResultOf,
} from "./results.js";
import { RetrievedContext } from "./retrieved-context.js";
import { marked, type Note } from "./scratchpad.js";
import { routeAfterAgent, routeAfterCheckPending, routeAfterConsumePending, shouldCompact } from "./routing.js";
import {
  AgentRuntime,
  buildToolset,
  checkCancelled,
  END,
  inBackground,
  isPause,
  pauseScope,
  saveProgressNow,
  stepProgress,
  watchProgress,
  withIds,
} from "./runtime.js";
import { emitEvent, usageWriter } from "./streaming.js";
import type { ThreadStore } from "./threads.js";
import { labelsOnlyInTrimmed, trimmedIndexes, trimmedPageHeaders } from "./tool-result-stubs.js";

type State = Record<string, unknown>;
type Result = [content: unknown, errored: boolean];

/** Whether a call may stop for the user; guard-gated tools may ask for a confirmation. */
export function pauses(host: EngineHost, name: string): boolean {
  return host.tools.policy.pausing.has(name) || host.guard.gated(name);
}

function answerAll(calls: ToolCall[], text: string): ToolMessage[] {
  return calls.map((c) => new ToolMessage({ content: text, name: c.name || "unknown", tool_call_id: c.id! }));
}

function invalidCallReplies(message: BaseMessage): ToolMessage[] {
  if (!isAI(message)) return [];
  return (message.invalid_tool_calls ?? [])
    .filter((c) => c.id)
    .map((c) => {
      const name = c.name || "unknown";
      return new ToolMessage({
        content:
          `Could not run \`${name}\`: its arguments were not valid JSON` +
          ` (${c.error || "parse error"}). Call it again with valid arguments.`,
        name,
        tool_call_id: c.id!,
        status: "error",
      });
    });
}

/** The tool's output: a ToolMessage's content, a list of parts as it is, anything else as text. */
function outputOf(result: unknown): unknown {
  const content = result instanceof ToolMessage ? result.content : result;
  if (Array.isArray(content)) return content;
  return typeof content === "string" ? content : pyStr(content);
}

async function invokeTool(
  fn: EngineTool,
  name: string,
  args: unknown,
  callId: string,
  signal: AbortSignal,
): Promise<unknown> {
  return fn.invoke({ name, args: args as Record<string, unknown>, id: callId, type: "tool_call" }, { signal });
}

async function withHeartbeat<T>(
  run: () => Promise<T>,
  options: { headerText: string; stepId: string | null; messageId: string | null; interval: number },
): Promise<T> {
  const beat = setInterval(() => {
    const event: Record<string, unknown> = { type: "tool_status", text: `⏳ ${options.headerText}` };
    if (options.stepId) event.stepId = options.stepId;
    if (options.messageId) event.messageId = options.messageId;
    emitEvent(event);
  }, options.interval * 1000);
  try {
    return await run();
  } finally {
    clearInterval(beat);
  }
}

class ToolFailed extends Error {}

async function storeResult(
  host: EngineHost,
  results: ResultStore,
  threadId: string,
  message: ToolMessage,
  args: Record<string, unknown>,
  question: string,
  configurable: Configurable,
): Promise<boolean> {
  if (!evictable(message, host.tools.policy.pausing, host.limits.storeResultsFromChars)) return false;
  const stored = storedResultOf(message, message.name || "?", args);
  try {
    await segment("results.save", () => results.save(threadId, stored));
  } catch (error) {
    log.error(`call_tools: storing result ${stored.ref} failed`, error);
    return false;
  }
  const digester = host.digester;
  if (digester === null) return true;
  const digest = async () => {
    try {
      const text = await digester.digest(stored.tool, stored.args, stored.content, question);
      if (text) await results.setDigest(threadId, stored.ref, text);
    } catch (error) {
      log.warn(`digest of result ${stored.ref} failed`, error);
    }
  };
  const side = scope().sideWork;
  if (side) side.add({ name: "result_digest", threadId, run: digest, writer: usageWriter(host, configurable) });
  else inBackground(digest);
  return true;
}

/** A stored text result from `condenseResultsFromChars` on, as the model gets it (SPEC §8). */
function condensed(host: EngineHost, message: ToolMessage): ToolMessage {
  const limit = host.limits.condenseResultsFromChars;
  const content = message.content;
  if (limit === null || typeof content !== "string" || content.length < limit) return message;
  if (host.tools.policy.pausing.has(message.name ?? "")) return message;
  const text = condense(content, message.tool_call_id, wrappedTag(content) !== null);
  if (text === null) return message;
  return new ToolMessage({ content: text, name: message.name, tool_call_id: message.tool_call_id });
}

/** The tools step: runs one batch (SPEC §5). */
export async function callTools(
  state: State,
  config: RunConfig,
  options: { host: EngineHost; store?: unknown; results?: ResultStore | null },
): Promise<State> {
  const { host, store } = options;
  const results = options.results ?? null;
  const policy = host.tools.policy;
  const limits = host.limits;
  const configurable = (config.configurable ?? {}) as Configurable;
  const runId = configurable.run_id;
  const sessionId = configurable.session_id;
  const assistantMessageId = currentAssistantMessageId(configurable);
  const history = (state.messages as BaseMessage[] | undefined) ?? [];
  const lastMessage = history[history.length - 1]!;
  const toolCallsLog = [...((state.tool_calls as Record<string, unknown>[] | undefined) ?? [])];
  const invalidReplies = invalidCallReplies(lastMessage);
  const pending = [...toolCalls(lastMessage)].sort(
    (a, b) => Number(pauses(host, a.name)) - Number(pauses(host, b.name)),
  );

  let loopDetected = false;
  if (toolCallsLog.length >= 30) {
    const recent = toolCallsLog.slice(-30).map((tc) => String(tc.name ?? "?"));
    const chunk = (from: number, to: number) => recent.slice(from, to).join("\u0000");
    loopDetected = chunk(20, 30) === chunk(10, 20) && chunk(10, 20) === chunk(0, 10);
  }

  if (toolCallsLog.length >= limits.sameToolStreak && pending.length) {
    const first = pending[0]!.name;
    const recent = toolCallsLog.slice(-limits.sameToolStreak).map((tc) => tc.name);
    if (first && recent.every((n) => n === first)) {
      return {
        messages: [
          ...invalidReplies,
          ...answerAll(
            toolCalls(lastMessage),
            `You have called \`${first}\` ${limits.sameToolStreak} times in a row without any other tool in between. ` +
              "Stop calling this tool. Either batch remaining work into one call (e.g. calc accepts a list of expressions) " +
              "or write the final answer now with what you already have.",
          ),
        ],
      };
    }
  }

  if (toolCallsLog.length >= limits.maxToolCalls) {
    return {
      messages: [
        ...invalidReplies,
        ...answerAll(
          toolCalls(lastMessage),
          "Tool budget exhausted for this turn. Produce a final answer with what you've already gathered " +
            "and end the turn (no more tool calls).",
        ),
      ],
    };
  }

  const fmt = host.citations.format;
  const sources = segment(
    "host.citations",
    () => new SourceCollector(host.citations.knownDocuments(configurable), fmt),
  );
  if ((state.sources as unknown[] | undefined)?.length)
    sources.addExplicitSources(state.sources as unknown[], { trusted: true });
  let retrieved = RetrievedContext.fromState(state.retrieved_context);

  const progress = stepProgress();
  const done = (progress.done ??= {}) as Record<string, { content: unknown; errored: boolean }>;
  if ((progress.sources as unknown[] | undefined)?.length) {
    sources.addExplicitSources(progress.sources as unknown[], { trusted: true });
  }
  if (progress.retrieved_context) retrieved = RetrievedContext.fromState(progress.retrieved_context);
  segment("engine.trim", () => {
    retrieved.forgetLabels(
      new Set([
        ...trimmedPageHeaders(history, policy.trimmable, fmt),
        ...labelsOnlyInTrimmed(history, policy.trimmable, fmt, retrieved.labels()),
      ]),
    );
  });

  const effort = String(state.effort || "thinking").toLowerCase();
  // Computed from the turn's earlier batches only, so a resume of this step sees the same answer.
  const exposure = segment("host.guard", () =>
    host.guard.exposure(toolCallsLog, configurable, history, { contentSeen: Boolean(state.content_seen) }),
  );
  const toolRequest: ToolRequest = {
    configurable,
    store,
    sources,
    effort,
    retrievedContext: retrieved,
    host,
    contentSeen: Boolean(exposure.tainted),
    scratchpad: (state.scratchpad as Note[] | undefined) ?? [],
    openModules: { ...((state[OPEN_MODULES_KEY] as OpenModules | undefined) ?? {}) },
  };
  const toolset = await segment("host.tools", () => buildToolset(host, toolRequest, { fresh: true }));
  const external = toolset.external ?? new Set<string>();
  let available = [...toolset.tools];
  const threadId = String(configurable.thread_id ?? "");
  if (results && threadId && !available.some((t) => t.name === RECALL_TOOL)) {
    available.push(makeRecallTool(results, threadId, fmt));
  }
  available = selected(available, { [RECALL_TOOL]: RESULTS_MODULE, ...(toolset.modules ?? {}) }, configurable);
  const toolsByName = new Map(available.map((t) => [t.name, t]));
  const question = questionOf(history);
  const guardCache: Record<string, unknown> = {};

  const planRows = (state.plan as unknown[] | undefined) ?? [];
  let parentStepId: string | null = null;
  for (const row of planRows) {
    if (!row || typeof row !== "object") continue;
    const r = row as Record<string, unknown>;
    if (String(r.status || "").toLowerCase() === "running" && r.id) parentStepId = String(r.id);
  }
  if (parentStepId === null) {
    for (const row of [...planRows].reverse()) {
      if (row && typeof row === "object" && (row as Record<string, unknown>).id) {
        parentStepId = String((row as Record<string, unknown>).id);
        break;
      }
    }
  }

  const ssePush = (event: Record<string, unknown>) => emitEvent(event);
  const messageIdField = (event: Record<string, unknown>) => {
    if (assistantMessageId) event.messageId = String(assistantMessageId);
    return event;
  };

  const repeatFree = new Set([...policy.repeatFree].filter((n) => !policy.pausing.has(n)));
  let turnCalls: TurnCalls | null = null;
  if (repeatFree.size) {
    const hidden = new Set(
      trimmedIndexes(history, policy.trimmable, fmt).map((i) => (history[i] as ToolMessage).tool_call_id),
    );
    turnCalls = TurnCalls.of(history, hidden);
  }

  const outputs: ToolMessage[] = [...invalidReplies];
  const gates: [string, [string, string, string]][] = [];
  for (const call of pending) {
    if (toolsByName.has(call.name) && (host.guard.gated(call.name) || external.has(call.name))) {
      const args = call.args && typeof call.args === "object" ? call.args : {};
      const gate = segment("host.guard", () =>
        host.guard.gate(call.name, args, exposure, { outbound: external.has(call.name) }),
      );
      if (gate) gates.push([call.id!, gate]);
    }
  }
  const declined = new Map<string, string>();
  const approvedIds = new Set<string>();
  if (gates.length) {
    let title: string;
    let prompt: string;
    if (gates.length === 1) [title, prompt] = gates[0]![1];
    else {
      title = "Allow these actions?";
      prompt = gates.map(([, gate], n) => `${n + 1}. ${gate[1]}`).join("\n\n");
    }
    const [approved, reply] = await segment("host.guard", () =>
      pauseScope("gate", () => host.guard.confirm(gates[0]![0], title, prompt)),
    );
    if (approved) for (const [callId] of gates) approvedIds.add(callId);
    else {
      for (const [callId, [, , text]] of gates) declined.set(callId, text + (reply ? ` Their answer: ${reply}` : ""));
    }
  }

  const startJob = (
    fn: EngineTool | undefined,
    name: string,
    args: unknown,
    jobId: string,
    step: ToolStep | null,
  ): Result => {
    const startedJobs = (progress.jobs ??= []) as Record<string, unknown>[];
    const openCount = ((state.jobs as unknown[] | undefined) ?? []).length + startedJobs.length;
    if (openCount >= limits.maxJobs) {
      return [
        `Not started: ${openCount} background jobs are open, the most a chat may ` +
          "have. Wait for one to end, or run this one now, not in the background.",
        true,
      ];
    }
    const body = async (signal: AbortSignal): Promise<unknown> => {
      const run = () =>
        host.callTags(
          configurable,
          { session_id: sessionId, run_id: runId, user_id: configurable.user_id, tool: name },
          () => invokeTool(fn!, name, args, jobId, signal),
        );
      const result = step === null ? await run() : await step(run);
      return outputOf(result);
    };
    currentJobs()!.start(jobId, name, body, {
      seconds: limits.jobSeconds,
      stallSeconds: limits.toolStallSeconds,
      sources: () => sources.getAll() as unknown as Record<string, unknown>[],
      tainted: external.has(name) || host.guard.isContentTool(name),
    });
    startedJobs.push({ id: jobId, name, label: host.tools.label(name, args), external: external.has(name) });
    return [STARTED.replace("{id}", jobId), false];
  };

  const closedTool = async (name: string): Promise<string> => {
    const found = host.tools.deferredModule ? await host.tools.deferredModule(name, toolRequest) : null;
    if (found === null) return `Unknown tool: ${name}`;
    const [module, offered] = found;
    progress[OPEN_MODULES_KEY] = {
      ...((progress[OPEN_MODULES_KEY] as OpenModules | undefined) ?? toolRequest.openModules ?? {}),
      [module]: offered,
    };
    return openedOnCall(name, module);
  };

  const execute = async (idx: number, call: ToolCall): Promise<[unknown, boolean, string | undefined]> => {
    const name = call.name;
    const args = call.args;
    const fn = toolsByName.get(name);
    const callId = call.id!;
    const label = host.tools.label(name, args);
    let headerText = label;
    if (loopDetected && idx === 0) headerText = `Still working: ${headerText}`;
    const status: Record<string, unknown> = { type: "tool_status", text: `⏳ ${headerText}` };
    if (parentStepId) status.stepId = parentStepId;
    ssePush(messageIdField(status));

    const runTool = async (): Promise<Result> => {
      if (!fn) return [await closedTool(name), true];
      return pauseScope(callId, async (): Promise<Result> => {
        try {
          const result = await host.callTags(
            configurable,
            { session_id: sessionId, run_id: runId, user_id: configurable.user_id, tool: name },
            () =>
              segment(`tool.${name}`, () =>
                watchProgress((signal) => invokeTool(fn, name, args, callId, signal), limits.toolStallSeconds),
              ),
          );
          checkCancelled();
          return [outputOf(result), false];
        } catch (error) {
          if (isPause(error)) throw error;
          checkCancelled();
          log.error(`tool_exec_failed tool=${name}`, error);
          return [`Error executing ${name}: ${error instanceof Error ? error.message : String(error)}`, true];
        }
      });
    };

    const gated = declined.get(callId);
    let result: unknown = "";
    let errored = false;
    if (gated !== undefined) {
      result = gated;
    } else if (detached(policy.background, fn, args)) {
      let step: ToolStep | null = null;
      if (runId && !policy.untracked.has(name)) {
        step = host.runs.toolStep({
          runId: String(runId),
          stepKey: name,
          messageId: assistantMessageId ? String(assistantMessageId) : null,
          ssePush,
          parentStepId,
          label,
        });
      }
      [result, errored] = startJob(fn, name, args, callId, step);
    } else if (policy.untracked.has(name) || policy.pausing.has(name)) {
      [result, errored] = await runTool();
    } else {
      const step = runId
        ? host.runs.toolStep({
            runId: String(runId),
            stepKey: name,
            messageId: assistantMessageId ? String(assistantMessageId) : null,
            ssePush,
            parentStepId,
            label,
          })
        : null;
      const heartbeat = {
        headerText,
        stepId: parentStepId,
        messageId: assistantMessageId,
        interval: limits.toolHeartbeatSeconds,
      };
      if (step !== null) {
        let ran = false;
        try {
          await segmentExcluding("host.runs", "tool", () =>
            step(async () => {
              [result, errored] = await withHeartbeat(runTool, heartbeat);
              ran = true;
              if (errored) throw new ToolFailed();
            }),
          );
        } catch (error) {
          if (isPause(error)) throw error;
          if (!(error instanceof ToolFailed)) {
            log.error(`tool step wrap failed for tool ${name}`, error);
            if (!ran) [result, errored] = await runTool();
          }
        }
      } else {
        const stepId = randomUUID();
        const start: Record<string, unknown> = {
          type: "step_start",
          stepId,
          stepType: "tool",
          stepKey: name,
          index: idx,
          label,
        };
        if (parentStepId) start.parentStepId = parentStepId;
        ssePush(messageIdField(start));
        [result, errored] = await withHeartbeat(runTool, heartbeat);
        ssePush(
          messageIdField({ type: "step_end", stepId, stepType: "tool", status: errored ? "failed" : "completed" }),
        );
      }
    }
    return [result, errored, gated];
  };

  const started = new Map<string, Promise<[unknown, boolean, string | undefined]>>();
  if (policy.concurrent.size && pending.length > 1) {
    const keys = new Set<string>();
    pending.forEach((call, idx) => {
      const key = callKey(call.name, call.args);
      if (
        policy.concurrent.has(call.name) &&
        toolsByName.has(call.name) &&
        !pauses(host, call.name) &&
        !(call.id! in done) &&
        !declined.has(call.id!) &&
        !keys.has(key) &&
        !(turnCalls !== null && repeatFree.has(call.name) && turnCalls.earlier(call.name, call.args))
      ) {
        const task = execute(idx, call);
        task.catch(() => undefined);
        started.set(call.id!, task);
      }
      keys.add(key);
    });
  }

  const batch = async () => {
    for (const [idx, call] of pending.entries()) {
      checkCancelled();
      const name = call.name;
      const args = call.args;
      const fn = toolsByName.get(name);
      const callId = call.id!;
      if (callId in done) {
        const finished = done[callId]!;
        toolCallsLog.push({ name, args, status: finished.errored ? "failed" : "complete" });
        outputs.push(new ToolMessage({ content: finished.content as string, name, tool_call_id: callId }));
        continue;
      }
      if (turnCalls !== null && repeatFree.has(name) && turnCalls.earlier(name, args)) {
        const note = turnCalls.note(name, args);
        toolCallsLog.push({ name, args, status: "complete" });
        outputs.push(new ToolMessage({ content: note, name, tool_call_id: callId }));
        done[callId] = { content: note, errored: false };
        continue;
      }
      const entry: Record<string, unknown> = { name, args, status: "running" };
      if (approvedIds.has(callId)) entry.approved = true;
      if (declined.has(callId)) entry.declined = true;
      toolCallsLog.push(entry);
      const task = started.get(callId);
      started.delete(callId);
      const [output, errored, gated] = await (task ?? execute(idx, call));
      let result = output;
      checkCancelled();
      const startedJob = ((progress.jobs as Record<string, unknown>[] | undefined) ?? []).some((j) => j.id === callId);
      if (fn && gated === undefined && !startedJob) {
        result = segment("host.guard", () =>
          host.guard.wrap(name, result, { external: external.has(name), configurable, cache: guardCache }),
        );
      }
      const message = new ToolMessage({ content: result as string, name, tool_call_id: callId });
      outputs.push(message);
      if (results && threadId && message.name !== RECALL_TOOL) {
        const kept = await storeResult(
          host,
          results,
          threadId,
          message,
          (args ?? {}) as Record<string, unknown>,
          question,
          configurable,
        );
        if (kept) outputs[outputs.length - 1] = condensed(host, message);
      }
      if (fn) {
        const text =
          typeof result === "string"
            ? result
            : ((result as unknown[]) ?? [])
                .filter((p) => p && typeof p === "object" && (p as Record<string, unknown>).type === "text")
                .map((p) => String((p as Record<string, unknown>).text ?? ""))
                .join("\n");
        segment("engine.citations", () => {
          sources.extractDocumentSources(text);
          if (policy.webSources.has(name)) sources.extractWebSources(text);
        });
      }
      entry.status = errored ? "failed" : "complete";
      if (turnCalls !== null && !errored) turnCalls.add(name, args, callId);
      done[callId] = { content: outputs[outputs.length - 1]!.content, errored };
      if (!errored && (host.guard.isContentTool(name) || external.has(name))) progress.content_seen = true;
      progress.sources = sources.getAll();
      progress.retrieved_context = retrieved.serialize();
      saveProgressNow();
    }
  };

  try {
    await batch();
  } finally {
    await Promise.allSettled(started.values());
  }

  const update: State = {
    messages: outputs,
    sources: sources.getAll(),
    retrieved_context: retrieved.serialize(),
    tool_calls: toolCallsLog,
    content_seen:
      exposure.tainted ||
      Boolean(progress.content_seen) ||
      toolCallsLog.some(
        (entry) =>
          entry.status === "complete" &&
          (host.guard.isContentTool(String(entry.name ?? "")) || external.has(String(entry.name))),
      ),
    needs_human_input: false,
    human_input_request: {},
    human_feedback: {},
    finished: outputs.some(
      (m) => policy.terminal.has(m.name ?? "") && !(done[m.tool_call_id] ?? { errored: false }).errored,
    ),
  };
  if ((progress.jobs as unknown[] | undefined)?.length || (progress.stopped_jobs as unknown[] | undefined)?.length) {
    update.jobs = listedJobs(state, progress);
  }
  if (progress.scratchpad !== undefined) {
    update.scratchpad = marked(
      progress.scratchpad as Note[],
      (progress.noted as string[] | undefined) ?? [],
      Boolean(update.content_seen),
    );
  }
  if (progress[OPEN_MODULES_KEY] !== undefined) update[OPEN_MODULES_KEY] = progress[OPEN_MODULES_KEY];
  return update;
}

/** Route ahead ended on a rewrite proposal: ask about it before the turn's answer. */
function enhancementPending(state: State): boolean {
  return (state.prompt_enhancement as Record<string, unknown> | undefined)?.status === "pending";
}

export interface CreateAgentRuntimeOptions {
  host: EngineHost;
  /** Handed to the host's tools, prompts and memory; the engine never reads it. */
  store?: unknown;
  /** With a result store, large results are kept there and leave the conversation as references. */
  results?: ResultStore | null;
  /** Names this runtime in run records and its lease. */
  owner?: string | null;
  leaseSeconds?: number;
  /** With `limits.sharedModel`: a side-work queue shared with other runtimes on the same model. */
  sideWork?: SideWork | null;
}

/** The agent for `host`, keeping thread state in `threads`. */
export function createAgentRuntime(threads: ThreadStore, options: CreateAgentRuntimeOptions): AgentRuntime {
  const { host, store } = options;
  const results = options.results ?? null;
  const routeLimits = (config: RunConfig): EngineLimits => {
    const limits = host.limitsFor(config.configurable ?? {});
    return results ? limits : limits.with({ compactNowTokens: null });
  };
  const pendingMessages = (state: State, config: RunConfig) =>
    consumePending(state, config, { host, results, inbox: threads });
  const spend = (configurable: Configurable, owner: Map<unknown, unknown>): RunSpend | null => {
    const limit = runLimit(configurable, host.limits.maxRunUsd);
    return limit === null ? null : new RunSpend(limit, host.prices, host.priceAliases, owner);
  };
  const runtime: AgentRuntime = new AgentRuntime({
    threads,
    steps: {
      consume_pending: pendingMessages,
      check_pending: pendingMessages,
      prompt_enhancer_propose: (state, config) =>
        enhancingAhead()
          ? Promise.resolve({})
          : promptEnhancerPropose(state, config, { enhancer: host.enhancer, classifier: host.classifier }),
      prompt_enhancer_ask: (state) => promptEnhancerAsk(state),
      compact: (state, config) => compactMessages(state, config, { host, store, results }),
      agent: (state, config) => agentNode(state, config, { host, store, results }),
      tools: (state, config) => callTools(state, config, { host, store, results }),
    },
    routes: {
      consume_pending: (state, config) => {
        const route = routeAfterConsumePending(state, config, {
          canEnhance: host.enhancer !== null,
          limits: routeLimits(config),
        });
        return route === "enhance" ? "prompt_enhancer_propose" : route;
      },
      prompt_enhancer_propose: () => "prompt_enhancer_ask",
      prompt_enhancer_ask: (state, config) => shouldCompact(state, routeLimits(config)),
      compact: () => "agent",
      agent: (state) =>
        enhancementPending(state) ? "prompt_enhancer_ask" : routeAfterAgent(state) === "tools" ? "tools" : END,
      tools: (state) => (state.finished ? END : "check_pending"),
      check_pending: (state, config) => routeAfterCheckPending(state, routeLimits(config)),
    },
    start: "consume_pending",
    maxSteps: host.limits.maxSteps,
    onNewTurn: (values, unfinished, progress, input) => {
      values.messages = startNewTurn(
        [...((values.messages as BaseMessage[] | undefined) ?? [])],
        unfinished,
        progress,
        host.tools.policy.pausing,
        (input?.deliveries as unknown[] | undefined)?.length ? CUT_OFF_DELIVERY_NOTE : CUT_OFF_NOTE,
      );
      if (unfinished === "tools" && progress.content_seen) values.content_seen = true;
      if (
        unfinished === "tools" &&
        ((progress.jobs as unknown[] | undefined)?.length || (progress.stopped_jobs as unknown[] | undefined)?.length)
      ) {
        values.jobs = listedJobs(values, progress);
      }
      if (unfinished === "tools" && progress[OPEN_MODULES_KEY] !== undefined) {
        values[OPEN_MODULES_KEY] = progress[OPEN_MODULES_KEY];
      }
      if (unfinished === "tools" && progress.scratchpad !== undefined) {
        values.scratchpad = marked(
          progress.scratchpad as Note[],
          (progress.noted as string[] | undefined) ?? [],
          Boolean(values.content_seen || progress.content_seen),
        );
      }
    },
    inboxStep: "check_pending",
    maxRunSeconds: host.limits.maxRunSeconds,
    owner: options.owner ?? null,
    leaseSeconds: options.leaseSeconds ?? 30,
    afterDone: (values, config) => {
      if (!host.turnHooks.length) return;
      const turn = finishedTurn(host, values, config);
      if (turn === null) return;
      const writer = usageWriter(host, turn.configurable);
      for (const hook of host.turnHooks) {
        if (runtime.sideWork) {
          runtime.sideWork.add({
            name: hook.constructor.name,
            threadId: turn.threadId,
            dropWhenSuperseded: Boolean(hook.dropWhenSuperseded),
            run: () => hook.afterTurn(turn),
            writer,
          });
        } else void runtime.detach(() => hook.afterTurn(turn), { writer });
      }
    },
    sharedModel: host.limits.sharedModel,
    sideWork: options.sideWork ?? null,
    prewarm: (values, config) => prewarmThread(values, config, { host, store, results }),
    spend,
  });
  return runtime;
}

/** Send the request a new turn of this thread would start with, up to its message (SPEC §22). */
async function prewarmThread(
  values: Record<string, unknown>,
  config: RunConfig,
  options: { host: EngineHost; store?: unknown; results: ResultStore | null },
): Promise<boolean> {
  const { host, results } = options;
  const prewarm = host.models.prewarm?.bind(host.models);
  if (!prewarm) return false;
  const configurable = { ...((config.configurable ?? {}) as Configurable) };
  let messages = [...((values.messages as BaseMessage[] | undefined) ?? [])];
  if (results && messages.length) {
    const next = new HumanMessage({ content: "", id: `prewarm-${randomUUID()}` });
    const update = await startTurn(values, [...messages, next], host, configurable, results);
    const replaced = new Map(((update.messages as BaseMessage[] | undefined) ?? []).map((m) => [m.id, m]));
    if (replaced.size) messages = messages.map((m) => replaced.get(m.id) ?? m);
  }
  const request = await prewarmRequest(values, messages, configurable, options);
  await prewarm(request.modelId, request.effort, request.messages, request.tools);
  return true;
}

/** The turn a run finished, for the turn hooks; null when it ended without an answer. */
export function finishedTurn(
  host: EngineHost,
  values: Record<string, unknown>,
  config: RunConfig,
): FinishedTurn | null {
  const messages = [...((values.messages as BaseMessage[] | undefined) ?? [])];
  const last = messages[messages.length - 1];
  if (!isAI(last) || last.tool_calls?.length) return null;
  let answer = messageText(last.content);
  const asked: string[] = [];
  for (let i = messages.length - 2; i >= 0; i--) {
    const message = messages[i]!;
    if (isAI(message) && !message.tool_calls?.length) break;
    if (isHuman(message)) asked.push(messageText(message.content));
    else if (isAI(message) && !pyStrip(answer)) answer = messageText(message.content);
  }
  if (!pyStrip(answer)) return null;
  const configurable = { ...((config.configurable ?? {}) as Configurable) };
  let contentSeen: boolean;
  try {
    contentSeen = Boolean(
      host.guard.exposure((values.tool_calls as Record<string, unknown>[] | undefined) ?? [], configurable, messages, {
        contentSeen: Boolean(values.content_seen),
      }).tainted,
    );
  } catch (error) {
    log.error("turn hooks: exposure failed; counting the turn as having read outside content", error);
    contentSeen = true;
  }
  return {
    threadId: String(configurable.thread_id ?? ""),
    runId: String(configurable.run_id ?? ""),
    turn: Math.trunc(Number(values.turn || 0)),
    question: asked.reverse().join("\n\n"),
    answer,
    contentSeen,
    configurable,
  };
}

/** Close out what the previous run left unfinished before a new user message lands (SPEC §3). */
export function startNewTurn(
  messages: BaseMessage[],
  unfinishedStep: string | null,
  progress: Record<string, unknown>,
  pausingTools: ReadonlySet<string>,
  cutOff: string = CUT_OFF_NOTE,
): BaseMessage[] {
  if (unfinishedStep === "tools" && messages.length) {
    const last = messages[messages.length - 1];
    const names = new Map(isAI(last) ? toolCallsOf(last).map((c) => [c.id, c.name || "unknown"] as const) : []);
    const finished = (progress.done as Record<string, { content: unknown }> | undefined) ?? {};
    for (const [callId, result] of Object.entries(finished)) {
      if (names.has(callId)) {
        messages.push(
          new ToolMessage({ content: result.content as string, name: names.get(callId)!, tool_call_id: callId }),
        );
      }
    }
  }
  let out = sanitizeToolPairs(messages, { pausingTools });
  if (unfinishedStep !== null && out.length) out = [...out, new AIMessage({ content: cutOff })];
  return withIds(out);
}
