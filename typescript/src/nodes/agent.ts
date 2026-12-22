// The agent step: one model call (SPEC §4).

import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";

import {
  BaseCallbackHandler,
  type HandleLLMNewTokenCallbackFields,
  type NewTokenIndices,
} from "@langchain/core/callbacks/base";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { type AIMessage, type BaseMessage, SystemMessage } from "@langchain/core/messages";
import type { Runnable } from "@langchain/core/runnables";

import { SourceCollector } from "../citations.js";
import { messageTokens, totalTokens } from "../compaction.js";
import type { Configurable, RunConfig } from "../context.js";
import { breakdown, providerUsage, toolDefinition, withProviderUsage } from "../context-window.js";
import { CancelledError, type EngineScope, linkedController, scope, withScope } from "../engine-context.js";
import type { EngineHost, EngineLimits, EngineTool, Route } from "../host.js";
import { log } from "../log.js";
import { loopWarning as loopWarningOf } from "../loops.js";
import { currentAssistantMessageId } from "../message-ref.js";
import { sanitizeToolPairs } from "../message-sanitize.js";
import { asAIMessage, copyMessage, isAI, isHuman, isTool } from "../messages.js";
import { OPEN_MODULES_KEY, type OpenModules, selected } from "../modules.js";
import { resolveEffort } from "../routing.js";
import { verifyResponse } from "../number-verify.js";
import { recordModelCall, segment } from "../profiling.js";
import { pySlice, pyStrip, pyThousands } from "../py.js";
import { makeRecallTool, RECALL_TOOL, RESULTS_MODULE, type ResultStore } from "../results.js";
import { formatRetrievedIndex, RetrievedContext } from "../retrieved-context.js";
import { type Note, render as renderNotes } from "../scratchpad.js";
import {
  buildToolset,
  checkCancelled,
  currentSpend,
  inBackground,
  inOrder,
  takeResumed,
  waitInOrder,
  waitUnlessStopped,
  write,
} from "../runtime.js";
import { emitEvent, usageWriter } from "../streaming.js";
import { applyRoute, type RouteAhead, takeRouteAhead } from "./consume-pending.js";
import { SUMMARY_HEADING } from "../summary.js";
import { thinkingOf, withoutThinking } from "../thinking.js";
import { trimConsumedToolResults } from "../tool-result-stubs.js";

export const WRAP_UP_INSTRUCTION =
  "[System] This turn has reached its work limit and tools are now off. Write your " +
  "final answer to the user now, in their language, from what you have already " +
  "found. Answer as fully as that allows, then say plainly which parts you did " +
  "not get to check, so the user can ask for them in a follow-up.";

/** Sent with the second try of a reply that came back empty (SPEC §4). */
export const EMPTY_REPLY_NOTE =
  "[System] Your last reply came back empty: no text and no tool call. Reply now: answer " +
  "the user, or call a tool in the exact tool-call format.";

type State = Record<string, unknown>;

/** A reply with no text and no tool calls (a call the provider could not parse counts as none). */
function isEmptyReply(reply: AIMessage): boolean {
  return !reply.tool_calls?.length && !reply.invalid_tool_calls?.length && !pyStrip(textOf(reply));
}

/** An assistant message of the current turn already has text the user saw. */
function turnHasText(history: BaseMessage[]): boolean {
  for (let i = history.length - 1; i >= 0; i--) {
    const message = history[i]!;
    if (isHuman(message)) return false;
    if (isAI(message) && pyStrip(textOf(message))) return true;
  }
  return false;
}

function lastBatchHadPlanTool(messages: BaseMessage[], planTools: ReadonlySet<string>): boolean {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]!;
    if (!isAI(message) || !message.tool_calls?.length) continue;
    return message.tool_calls.some((c) => planTools.has(c.name));
  }
  return false;
}

function isFirstAgentIteration(messages: BaseMessage[]): boolean {
  return !messages.length || isHuman(messages[messages.length - 1]);
}

/**
 * Gives a new id to every tool call (parsed or not) the provider sent without one, or with one
 * that another call of the reply or of `history` has: finished calls, answers and stored results
 * are kept by call id.
 */
function healToolCallIds(response: AIMessage, history: BaseMessage[]): AIMessage {
  const used = new Set(
    history.filter(isAI).flatMap((m) => [...(m.tool_calls ?? []), ...(m.invalid_tool_calls ?? [])].map((c) => c.id)),
  );
  let healed = false;
  const withOwnId = <T extends { id?: string }>(call: T): T => {
    const own = !call.id || used.has(call.id);
    const kept = own ? { ...call, id: `synth_${randomUUID().replace(/-/g, "").slice(0, 24)}` } : call;
    healed ||= own;
    used.add(kept.id);
    return kept;
  };
  const calls = (response.tool_calls ?? []).map(withOwnId);
  const invalid = (response.invalid_tool_calls ?? []).map(withOwnId);
  if (!healed) return response;
  log.warn("agent_node: gave new ids to tool calls without one, or with one already used");
  return copyMessage(response, { tool_calls: calls, invalid_tool_calls: invalid }) as AIMessage;
}

/** Relays the model's tokens to the stream and remembers whether any came. */
class AnswerTextSeen extends BaseCallbackHandler {
  name = "agentruntime_answer_text";
  lc_prefer_streaming = true;
  seen = false;
  replied = false;
  thinking: string[] = [];
  firstAt: number | null = null;

  constructor(private readonly runScope: EngineScope) {
    super();
    this.awaitHandlers = true;
  }

  private emit(kind: string, payload: unknown): void {
    if (kind === "custom" && this.runScope.progress) this.runScope.progress.at = performance.now();
    this.runScope.writer?.(kind, payload);
  }

  override handleLLMNewToken(
    token: string,
    _idx: NewTokenIndices,
    _runId: string,
    _parentRunId?: string,
    _tags?: string[],
    fields?: HandleLLMNewTokenCallbackFields,
  ): void {
    this.firstAt ??= performance.now();
    const chunk = fields?.chunk as { message?: BaseMessage & { tool_call_chunks?: unknown[] } } | undefined;
    const thinking = thinkingOf(chunk?.message);
    if (token || thinking || chunk?.message?.tool_call_chunks?.length) this.replied = true;
    if (thinking) {
      this.thinking.push(thinking);
      this.emit("custom", { type: "thinking", delta: thinking });
    }
    if (token) {
      this.seen = true;
      this.emit("token", token);
    }
  }
}

function textOf(response: BaseMessage): string {
  const content: unknown = response.content ?? "";
  if (Array.isArray(content)) {
    return content
      .filter((p) => p && typeof p === "object" && (p as Record<string, unknown>).type === "text")
      .map((p) => String((p as Record<string, unknown>).text ?? ""))
      .join("");
  }
  return typeof content === "string" ? content : "";
}

function withCallback(config: RunConfig, handler: BaseCallbackHandler): Record<string, unknown> {
  const callbacks = config.callbacks as unknown;
  let merged: unknown;
  if (Array.isArray(callbacks)) merged = [...(callbacks as unknown[]), handler];
  else if (callbacks && typeof (callbacks as { copy?: unknown }).copy === "function") {
    merged = (callbacks as { copy: (handlers: unknown[]) => unknown }).copy([handler]);
  } else merged = [handler];
  return { ...config, callbacks: merged };
}

function bind(model: BaseChatModel, tools: unknown[], toolChoice?: string): Runnable {
  if (typeof model.bindTools !== "function") {
    throw new Error(`${model.constructor.name} cannot bind tools (no bindTools)`);
  }
  return toolChoice === undefined
    ? (model.bindTools(tools as never) as Runnable)
    : (model.bindTools(tools as never, { tool_choice: toolChoice } as never) as Runnable);
}

interface AgentOptions {
  host: EngineHost;
  store?: unknown;
  results?: ResultStore | null;
}

/** One ReAct iteration of the agent; with a route ahead, the turn's first one starts before the router answers. */
export async function agentNode(state: State, config: RunConfig, options: AgentOptions): Promise<State> {
  const ahead = takeRouteAhead();
  return ahead ? agentAhead(ahead, state, config, options) : agentStep(state, config, options);
}

const DROPPED_FROM_CANCELLED = new Set(["thinking", "reasoning", "model_start"]);

function fromCancelledAttempt(kind: string, payload: unknown): boolean {
  if (kind === "token") return true;
  const type = (payload as { type?: unknown } | null)?.type;
  return kind === "custom" && typeof type === "string" && DROPPED_FROM_CANCELLED.has(type);
}

/**
 * Route ahead (SPEC §18.1): the step runs at the requested effort while the router (and the
 * enhancer, when it runs) decide, with what it streams held. The effort stays and no rewrite is
 * proposed: the held output goes out and the step goes on. The effort changes: the step is
 * cancelled, its answer text dropped, and it runs again at the routed effort. A rewrite is
 * proposed: the step is cancelled and the turn goes on to ask the user about it.
 */
async function agentAhead(ahead: RouteAhead, state: State, config: RunConfig, options: AgentOptions): Promise<State> {
  const configurable = (config.configurable ?? {}) as Configurable;
  const outer = scope();
  const held: [string, unknown][] = [];
  let mode: "hold" | "live" | "cancelled" = "hold";
  const writer = (kind: string, payload: unknown) => {
    if (mode === "hold") held.push([kind, payload]);
    else if (mode === "live" || !fromCancelledAttempt(kind, payload)) outer.writer?.(kind, payload);
  };
  const cancel = linkedController(outer.signal);
  let decide!: (keep: boolean) => void;
  const routeHold = new Promise<boolean>((resolve) => (decide = resolve));
  const attempt = withScope({ writer, signal: cancel.signal, routeHold }, () => agentStep(state, config, options));
  attempt.catch(() => undefined);

  let routed: Route | null;
  let enhanced: State;
  try {
    routed = await ahead.routed;
    enhanced = ahead.enhanced ? await ahead.enhanced : {};
  } catch (error) {
    mode = "cancelled";
    cancel.abort(error);
    decide(false);
    await attempt.catch(() => undefined);
    throw error;
  }
  const effort = routed ? resolveEffort({ effort: routed.effort }) : ahead.requested;
  const proposed = (enhanced.prompt_enhancement as Record<string, unknown> | undefined)?.status === "pending";
  const keep = effort === ahead.requested && !proposed;
  mode = keep ? "live" : "cancelled";
  for (const [kind, payload] of held.splice(0)) writer(kind, payload);
  if (!keep) cancel.abort(new CancelledError(proposed ? "a rewrite was proposed" : "the router changed the effort"));
  decide(keep);
  const update = { ...applyRoute(routed, ahead.requested, configurable), ...enhanced };
  if (keep) return { ...update, ...(await attempt) };
  await attempt.catch(() => undefined);
  checkCancelled();
  if (proposed) return withTarget(update, state);
  return { ...update, ...(await agentStep({ ...state, ...update }, config, options)) };
}

/** The proposal names the turn's message as it is now (consume_pending may have moved it). */
function withTarget(update: State, state: State): State {
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  const last = messages[messages.length - 1];
  const enhancement = update.prompt_enhancement as Record<string, unknown>;
  return { ...update, prompt_enhancement: { ...enhancement, target_id: isHuman(last) ? (last.id ?? null) : null } };
}

async function agentStep(state: State, config: RunConfig, options: AgentOptions): Promise<State> {
  const { host, store } = options;
  const results = options.results ?? null;
  const configurable = (config.configurable ?? {}) as Configurable;
  const runId = configurable.run_id;
  const sessionId = configurable.session_id;
  const userId = configurable.user_id;
  const policy = host.tools.policy;
  const messagesIn = (state.messages as BaseMessage[] | undefined) ?? [];
  const toolCallsLog = (state.tool_calls as Record<string, unknown>[] | undefined) ?? [];
  const toolCallsCount = toolCallsLog.length;

  const effort = String(state.effort || "thinking").toLowerCase();
  let wrapUp = wrapUpReason(state, configurable, toolCallsCount, host.limits);
  const spend = currentSpend();
  if (spend?.reached) {
    wrapUp ??= `$${spend.usd.toFixed(6)} of $${spend.limit} spent`;
    if (!spend.reported && scope().runLocal === spend.owner) {
      spend.reported = true;
      emitEvent({ type: "budget_reached", spent_usd: Math.round(spend.usd * 1e6) / 1e6, max_usd: spend.limit });
    }
  }
  const resumed = takeResumed();
  emitEvent({ type: "model_start", phase: phase(messagesIn, wrapUp, resumed, toolCallsCount) });
  const titles = host.titles;
  if (
    titles &&
    messagesIn.length &&
    isHuman(messagesIn[messagesIn.length - 1]) &&
    !toolCallsCount &&
    titles.due(Math.trunc(Number(state.turn || 0)))
  ) {
    const snapshot = [...messagesIn];
    const startTitle = () => {
      const side = scope().sideWork;
      if (side) {
        side.add({
          name: "title",
          threadId: String(configurable.thread_id ?? ""),
          run: () => titles.run(snapshot, configurable),
          writer: usageWriter(host, configurable),
        });
      } else void inBackground(() => titles.run(snapshot, configurable));
    };
    const hold = scope().routeHold;
    if (hold) void hold.then((keep) => keep && startTitle());
    else startTitle();
  }

  let plan: Record<string, unknown>[];
  let planRefreshed: boolean;
  const statePlan = (state.plan as Record<string, unknown>[] | undefined) ?? [];
  if (effort === "fast") {
    plan = [];
    planRefreshed = true;
  } else if (!(
    statePlan.length ||
    lastBatchHadPlanTool(messagesIn, policy.plan) ||
    isFirstAgentIteration(messagesIn)
  )) {
    plan = [];
    planRefreshed = true;
  } else {
    const refreshed = await loadPlan(host, runId);
    if (refreshed === null) {
      plan = [...statePlan];
      planRefreshed = false;
    } else {
      plan = refreshed;
      planRefreshed = true;
    }
  }

  const cachedSystem = state.system_prompt_stable as string | null | undefined;
  let systemPrompt: string;
  let stableToStash: string | null = null;
  if (cachedSystem) systemPrompt = cachedSystem;
  else {
    systemPrompt = segment("host.prompts", () => host.prompts.systemPrompt(configurable, effort));
    stableToStash = systemPrompt;
  }

  const contextParts: [string, string][] = [];
  const summary = state.summary as string | null | undefined;
  if (summary) contextParts.push(["summary", `${host.summarizer?.heading ?? SUMMARY_HEADING}\n${summary}`]);
  const manifest = segment("host.prompts", () => host.prompts.attachmentManifest(configurable));
  if (manifest) contextParts.push(["attachments", manifest]);

  const cachedMemory = state.memory_context_stable as string | null | undefined;
  let memoryToStash: string | null = null;
  if (cachedMemory !== null && cachedMemory !== undefined) {
    if (cachedMemory) contextParts.push(["memory", cachedMemory]);
  } else if (messagesIn.length) {
    const retrievedIndex = RetrievedContext.fromState(state.retrieved_context).indexLines();
    const memory = await segment("host.prompts", async () =>
      host.prompts.memoryContext(configurable, store, {
        subgraphResearch: state.subgraph_research as unknown[] | null | undefined,
        retrievedIndex,
      }),
    );
    const withIndex = (memory || "") + formatRetrievedIndex(retrievedIndex);
    memoryToStash = withIndex;
    if (withIndex) contextParts.push(["memory", withIndex]);
  }

  // Frozen with the memory context: notes written this turn show from the next one.
  let notesToStash: string | null = null;
  let notes = state.scratchpad_stable as string | null | undefined;
  if (notes === null || notes === undefined) {
    notes = notesToStash = renderNotes((state.scratchpad as Note[] | undefined) ?? []);
  }
  if (notes) contextParts.push(["notes", notes]);

  // Frozen like the notes: how full its window is, as the turn started (SPEC §4).
  let contextLineToStash: string | null = null;
  if (host.limits.contextLine) {
    let line = state.context_line_stable as string | null | undefined;
    if (line === null || line === undefined) {
      const limits = host.limitsFor(configurable);
      const window = host.models.contextWindow?.(host.models.modelId(configurable));
      line = contextLineToStash = contextLine(totalTokens(messagesIn), window, limits.compactThresholdTokens);
    }
    contextParts.push(["context", line]);
  }

  if (effort !== "fast") {
    const planBlock = segment("host.prompts", () => host.prompts.planBlock(plan));
    if (planBlock) contextParts.push(["plan", planBlock]);
  }
  const loopWarning = segment("host.prompts", () => loopWarningOf(host.loopRules, host.prompts, toolCallsLog));
  if (loopWarning) contextParts.push(["loop_warning", loopWarning]);

  const modelId = host.models.modelId(configurable);
  const sources = new SourceCollector(host.citations.knownDocuments(configurable), host.citations.format);
  if ((state.sources as unknown[] | undefined)?.length)
    sources.addExplicitSources(state.sources as unknown[], { trusted: true });

  const tools = await turnTools(host, state, configurable, { store, results, sources, effort });

  const history = segment("engine.sanitize", () =>
    sanitizeToolPairs([...messagesIn], { pausingTools: policy.pausing }),
  );
  let messages: BaseMessage[] = [new SystemMessage(systemPrompt), ...history];
  messages = await segment("host.models", () => host.models.addAttachments(messages, configurable, modelId));

  const thought: string[] = [];
  const runScope = scope();
  const signal = runScope.signal;

  const invokeModel = async (msgs: BaseMessage[], retryNote = false): Promise<AIMessage> => {
    const model = host.models.chatModel(modelId, effort);
    const bound = tools.map((t) => toolDefinition(t) ?? t);
    let modelWithTools: Runnable;
    if (tools.length && wrapUp) modelWithTools = bind(model, bound, "none");
    else modelWithTools = tools.length ? bind(model, bound) : model;
    const trimmed = segment("engine.trim", () =>
      trimConsumedToolResults(msgs, policy.trimmable, host.citations.format),
    );
    let modelMsgs = segment("host.models", () => host.models.prepare(trimmed));
    const noteParts: [string, string][] = [...contextParts];
    if (wrapUp) noteParts.push(["wrap_up", WRAP_UP_INSTRUCTION]);
    if (retryNote) noteParts.push(["empty_reply", EMPTY_REPLY_NOTE]);
    if (noteParts.length) {
      modelMsgs = [...modelMsgs, new SystemMessage(noteParts.map(([, text]) => pyStrip(text)).join("\n\n"))];
    }
    const window = measureContext(modelMsgs, noteParts, msgs, tools);
    let response: AIMessage | undefined;
    let started = performance.now();
    let streamed = new AnswerTextSeen(runScope);
    const attempts = Math.max(1, host.limits.modelAttempts);
    for (let attempt = 0; attempt < attempts; attempt++) {
      streamed = new AnswerTextSeen(runScope);
      try {
        started = performance.now();
        const call = (s: AbortSignal | undefined) => {
          streamed = new AnswerTextSeen(runScope);
          return modelWithTools.invoke(modelMsgs, { ...withCallback(config, streamed), ...(s ? { signal: s } : {}) });
        };
        const gate = runScope.gate;
        const raw = (await segment("model", () =>
          !gate
            ? call(signal)
            : runScope.inJob
              ? gate.asBackground(call, signal)
              : gate.asForeground(() => call(signal)),
        )) as BaseMessage;
        if (runScope.routeHold && !(await runScope.routeHold))
          throw new CancelledError("the router changed the effort");
        let reply = asAIMessage(raw);
        if (!streamed.thinking.length && thinkingOf(reply)) {
          streamed.thinking.push(thinkingOf(reply));
          write("custom", { type: "thinking", delta: streamed.thinking[0] });
        }
        thought.push(...streamed.thinking);
        if (!streamed.seen && textOf(reply)) write("token", textOf(reply));
        reply = withoutThinking(reply);
        response = reply;
        break;
      } catch (error) {
        if (attempt === attempts - 1 || streamed.replied || !host.models.isRetryable(error)) throw error;
        const seconds = retryDelay(attempt + 1);
        const said = pySlice(errorText(error), 0, 300);
        log.warn(
          `agent_node: model call failed (attempt ${attempt + 1}/${attempts}), retrying in ${seconds}s: ${said}`,
        );
        emitEvent({ type: "model_retry", attempt: attempt + 1, attempts, seconds, error: said });
        await segment("model.retry_wait", () => waitUnlessStopped(seconds, signal));
      }
    }
    checkCancelled();
    const reply = response!;
    const modelMs = performance.now() - started;
    const firstTokenMs = streamed.firstAt !== null ? streamed.firstAt - started : null;
    recordModelCall(modelMs, firstTokenMs);
    const meta = (reply.response_metadata ?? {}) as Record<string, unknown>;
    const served = meta.model_name || meta.model;
    const usage = providerUsage(reply);
    emitEvent({
      type: "model_call",
      model: String(served || modelId),
      input_tokens: Math.trunc(usage.input ?? 0),
      output_tokens: Math.trunc(usage.output ?? 0),
      cached_tokens: Math.trunc(usage.cached ?? 0),
      reasoning_tokens: Math.trunc(usage.reasoning ?? 0),
    });
    if (window !== null) {
      Object.assign(window, {
        call: callIndex(history),
        model: String(served || modelId),
        duration_ms: Math.trunc(modelMs),
        first_token_ms: firstTokenMs === null ? null : Math.trunc(firstTokenMs),
      });
      if (isFirstAgentIteration(history)) {
        window.idle_seconds = state.turn_idle_seconds ?? null;
        window.evicted = state.turn_evicted || 0;
      }
      withProviderUsage(window, reply);
      emitEvent({ type: "context_window", ...window });
    }
    return reply;
  };

  const tags = {
    session_id: sessionId,
    run_id: runId,
    user_id: userId,
    effort,
    call: callIndex(history),
    new_tool_results: newToolResults(history),
  };
  let response = await host.callTags(configurable, tags, () => invokeModel(messages));
  if (isEmptyReply(response) && !turnHasText(history)) {
    log.warn("agent_node: the reply was empty; asking once more");
    response = await host.callTags(configurable, tags, () => invokeModel(messages, true));
  }

  response = healToolCallIds(response, (state.messages as BaseMessage[] | undefined) ?? []);

  const narration = showNarration(host, response, plan, configurable);
  const thinking = thought.join("");
  if (thinking.trim() || narration) {
    await inOrder("reasoning", () => saveReasoning(host, configurable, thinking, narration));
  }
  if ((response.tool_calls ?? []).some((c) => policy.reasoningOwners.has(c.name))) await waitInOrder("reasoning");

  if (wrapUp && response.tool_calls?.length) {
    log.warn(`agent_node: model called tools while wrapping up (${wrapUp}), stripping tool_calls`);
    response = copyMessage(response, { tool_calls: [] }) as AIMessage;
  }

  try {
    const unverified = segment("engine.number_verify", () => verifyResponse(response, messages));
    if (unverified.length) {
      emitEvent({
        type: "number_verify",
        unverified: unverified.slice(0, 20).map((u) => u.token),
        total: unverified.length,
      });
    }
  } catch (error) {
    log.error("agent_node: number-verify failed", error);
  }

  const result: State = { messages: [response], last_model_call_at: Date.now() / 1000, last_model_id: modelId };
  if (planRefreshed) result.plan = plan;
  if (stableToStash !== null) result.system_prompt_stable = stableToStash;
  if (memoryToStash !== null) result.memory_context_stable = memoryToStash;
  if (notesToStash !== null) result.scratchpad_stable = notesToStash;
  if (contextLineToStash !== null) result.context_line_stable = contextLineToStash;
  return result;
}

/** The tools a call of this turn is offered. */
async function turnTools(
  host: EngineHost,
  state: State,
  configurable: Configurable,
  options: { store: unknown; results: ResultStore | null; sources: SourceCollector; effort: string },
): Promise<EngineTool[]> {
  const { store, results, sources, effort } = options;
  const toolset = await segment("host.tools", () =>
    buildToolset(
      host,
      {
        configurable,
        store,
        sources,
        effort,
        host,
        contentSeen: Boolean(state.content_seen),
        scratchpad: (state.scratchpad as Note[] | undefined) ?? [],
        openModules: { ...((state[OPEN_MODULES_KEY] as OpenModules | undefined) ?? {}) },
      },
      { fresh: false },
    ),
  );
  const tools: EngineTool[] = [...toolset.tools];
  const threadId = configurable.thread_id;
  if (results && threadId && !tools.some((t) => t.name === RECALL_TOOL)) {
    tools.push(makeRecallTool(results, String(threadId), host.citations.format));
  }
  return selected(tools, { [RECALL_TOOL]: RESULTS_MODULE, ...(toolset.modules ?? {}) }, configurable);
}

/**
 * The request a new turn's first call would start with, up to the new message: the system
 * prompt, the history and the tools (SPEC §22). `messages` is the history as that turn sees it.
 */
export async function prewarmRequest(
  state: State,
  messages: BaseMessage[],
  configurable: Configurable,
  options: { host: EngineHost; store?: unknown; results?: ResultStore | null },
): Promise<{ modelId: string; effort: string; messages: BaseMessage[]; tools: Record<string, unknown>[] }> {
  const { host } = options;
  const effort = resolveEffort(configurable);
  const modelId = host.models.modelId(configurable);
  const sources = new SourceCollector(host.citations.knownDocuments(configurable), host.citations.format);
  const tools = await turnTools(host, state, configurable, {
    store: options.store,
    results: options.results ?? null,
    sources,
    effort,
  });
  const history = sanitizeToolPairs([...messages], { pausingTools: host.tools.policy.pausing });
  let request: BaseMessage[] = [new SystemMessage(host.prompts.systemPrompt(configurable, effort)), ...history];
  request = await host.models.addAttachments(request, configurable, modelId);
  request = host.models.prepare(trimConsumedToolResults(request, host.tools.policy.trimmable, host.citations.format));
  const definitions = tools.map((t) => toolDefinition(t)).filter((d): d is NonNullable<typeof d> => d !== null);
  return { modelId, effort, messages: request, tools: definitions as unknown as Record<string, unknown>[] };
}

function measureContext(
  modelMsgs: BaseMessage[],
  noteParts: [string, string][],
  untrimmed: BaseMessage[],
  tools: EngineTool[],
): Record<string, unknown> | null {
  try {
    return segment("engine.context_window", () => breakdown(modelMsgs, { noteParts, untrimmed, tools }));
  } catch (error) {
    log.error("agent_node: context window breakdown failed", error);
    return null;
  }
}

async function loadPlan(host: EngineHost, runId: unknown): Promise<Record<string, unknown>[] | null> {
  if (!runId) return [];
  try {
    return await segment("host.runs", () => host.runs.loadPlan(String(runId)));
  } catch (error) {
    log.error("agent_node: failed to refresh plan", error);
    return null;
  }
}

/** 1-based position of this model call within the current user turn. */
function callIndex(history: BaseMessage[]): number {
  let calls = 1;
  for (let i = history.length - 1; i >= 0; i--) {
    if (isHuman(history[i])) break;
    if (isAI(history[i])) calls += 1;
  }
  return calls;
}

/** `name:tokens` for each tool result added since the previous model call. */
function newToolResults(history: BaseMessage[]): string {
  const out: string[] = [];
  for (let i = history.length - 1; i >= 0; i--) {
    const message = history[i]!;
    if (!isTool(message)) break;
    out.push(`${message.name || "?"}:${messageTokens(message)}`);
  }
  return out.reverse().join(",");
}

/** Why this agent call must be the turn's last, or null to carry on. */
export function wrapUpReason(
  state: State,
  configurable: Configurable,
  toolCallsCount: number,
  limits: EngineLimits,
): string | null {
  const remaining = state.remaining_steps as number | undefined;
  if (remaining !== undefined && remaining !== null && remaining <= limits.wrapUpRemainingSteps) {
    return `${remaining} graph steps left`;
  }
  const started = configurable.run_started_at;
  if (started && Date.now() / 1000 - Number(started) >= limits.wrapUpAfterSeconds) {
    return `${Math.trunc(Date.now() / 1000 - Number(started))}s elapsed`;
  }
  if (toolCallsCount >= limits.maxToolCalls) return `${toolCallsCount} tool calls`;
  return null;
}

/** What the coming model call works from, for the client's status line. */
export function phase(
  messages: BaseMessage[],
  wrapUp: string | null,
  resumed: boolean,
  toolCallsCount: number,
): string {
  if (wrapUp) return "wrap_up";
  const last = messages[messages.length - 1];
  if (isHuman(last)) return toolCallsCount ? "message" : "question";
  if (resumed) return "user_answer";
  if (isTool(last) && (last.additional_kwargs as Record<string, unknown> | undefined)?.job_id) return "job";
  if (isTool(last) && (last.additional_kwargs as Record<string, unknown> | undefined)?.delivery_id) return "delivery";
  return "results";
}

function showNarration(
  host: EngineHost,
  response: AIMessage,
  plan: Record<string, unknown>[],
  configurable: Configurable,
): [string, string | null] | null {
  const calls = response.tool_calls ?? [];
  if (!calls.length) return null;
  if (calls.some((c) => host.tools.policy.reasoningOwners.has(c.name))) return null;
  let raw: unknown = response.content;
  if (Array.isArray(raw)) {
    raw = raw
      .map((part) =>
        part && typeof part === "object" ? String((part as Record<string, unknown>).text ?? "") : String(part),
      )
      .join("");
  }
  const text = pyStrip(String(raw || ""));
  if (!text) return null;
  const messageId = currentAssistantMessageId(configurable);
  if (!messageId) return null;
  const status = (row: Record<string, unknown>) => String(row.status || "").toLowerCase();
  let target = [...plan].reverse().find((row) => row && typeof row === "object" && status(row) === "running");
  target ??= [...plan].reverse().find((row) => row && typeof row === "object" && status(row) === "pending");
  const stepId = target && target.id && configurable.run_id ? String(target.id) : null;
  const event: Record<string, unknown> = { type: "reasoning", content: text, messageId: String(messageId) };
  if (stepId) event.stepId = stepId;
  emitEvent(event);
  return [text, stepId];
}

async function saveReasoning(
  host: EngineHost,
  configurable: Configurable,
  thinking: string,
  narration: [string, string | null] | null,
): Promise<void> {
  const messageId = currentAssistantMessageId(configurable);
  if (!messageId) return;
  if (thinking.trim()) {
    try {
      await host.runs.appendMessageReasoning(messageId, thinking.trim());
    } catch (error) {
      log.error(`agent_node: failed to save thinking for ${messageId}`, error);
    }
  }
  if (narration === null) return;
  const [text, stepId] = narration;
  if (stepId) {
    try {
      await host.runs.appendStepReasoning(stepId, text);
    } catch (error) {
      log.error(`agent_node: failed to persist step reasoning for ${stepId}`, error);
    }
  }
  try {
    await host.runs.appendMessageReasoning(messageId, text);
  } catch (error) {
    log.error(`agent_node: failed to persist message reasoning for ${messageId}`, error);
  }
}

/** Seconds before the next try after failed attempt `n` (1-based): 2, 4, 8, 16, 32, then 60 (SPEC §4). */
export function retryDelay(n: number): number {
  return Math.min(60, 2 ** n);
}

/** An error as one line: its message, and its cause's when it has one. */
function errorText(error: unknown): string {
  if (!(error instanceof Error)) return String(error);
  const cause = (error as { cause?: unknown }).cause;
  const inner = cause instanceof Error ? cause.message : cause ? String(cause) : "";
  return inner && !error.message.includes(inner) ? `${error.message} (${inner})` : error.message;
}

/**
 * The trailing note's context line (SPEC §4): how much of its window the conversation fills, and
 * where compaction starts, so the agent can keep its calls small and recall rather than re-read.
 */
export function contextLine(tokens: number, window: number | null | undefined, compactAt: number): string {
  const size =
    window && window > 0
      ? `about ${pyThousands(tokens)} tokens of your ${pyThousands(window)}-token context window`
      : `about ${pyThousands(tokens)} tokens`;
  return (
    `[Context] This conversation is ${size}; from ${pyThousands(compactAt)} tokens, its earlier ` +
    "messages are folded into a summary. Keep tool calls lean: edit rather than rewrite, and recall_result " +
    "what was put away rather than fetching it again."
  );
}
