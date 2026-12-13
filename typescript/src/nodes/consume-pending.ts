// `consume_pending` / `check_pending`: start a turn, deliver the inbox and ended jobs (SPEC §3, §6.2).

import { AIMessage, type BaseMessage, HumanMessage, RemoveMessage, ToolMessage } from "@langchain/core/messages";

import { messageText } from "../aux-model.js";
import { SourceCollector } from "../citations.js";
import { totalTokens } from "../compaction.js";
import { type Configurable, ENGINE_KEYS, type RunConfig } from "../context.js";
import type { EngineHost, Route } from "../host.js";
import { currentJobs, deliveredMessage } from "../jobs.js";
import { log } from "../log.js";
import { pyStr } from "../py.js";
import { promptEnhancerPropose } from "./prompt-enhancer.js";
import { copyMessage, isHuman, isTool } from "../messages.js";
import { evict, putAwayArgs, type ResultStore, textOf } from "../results.js";
import { RetrievedContext } from "../retrieved-context.js";
import { resolveEffort } from "../routing.js";
import { scope } from "../engine-context.js";
import { currentOwner, forgetToolsets, inboxTaken, inboxWaiting } from "../runtime.js";
import { emitEvent, usageTagged } from "../streaming.js";
import type { ThreadStore } from "../threads.js";
import { labelsGone } from "../tool-result-stubs.js";

type State = Record<string, unknown>;

/** Per-turn state cleared when a new user turn starts. */
const NEW_TURN_RESET: State = {
  tool_calls: [],
  system_prompt_stable: null,
  memory_context_stable: null,
  scratchpad_stable: null,
  context_line_stable: null,
  prompt_enhancement: {},
  cold_fold: false,
  routed_effort: null,
};

/** The router's answer for the turn's message, or null when it gave none in time (SPEC §18.1). */
async function askRouter(
  host: EngineHost,
  message: BaseMessage,
  requested: string,
  configurable: Configurable,
): Promise<Route | null> {
  const router = host.router!;
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      usageTagged("turn_router", () => router.route(messageText(message.content), requested, configurable)),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("the router took too long")), host.limits.routeSeconds * 1000);
      }),
    ]);
  } catch (error) {
    log.warn(`consume_pending: router failed; the requested effort stands: ${String(error)}`);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** Take the router's answer: the turn's effort, and the state keys it sets. */
export function applyRoute(routed: Route | null, requested: string, configurable: Configurable): State {
  if (!routed) return {};
  const effort = resolveEffort({ effort: routed.effort });
  configurable.effort = effort;
  if (effort !== requested) emitEvent({ type: "effort_routed", requested, effort });
  const update: State = { routed_effort: effort, effort };
  if (routed.rewrite === "no" || routed.rewrite === "maybe") update.prompt_enhancement = { gate: routed.rewrite };
  return update;
}

/** What the turn's first model call is waiting on (route ahead): the router, then the enhancer. */
export interface RouteAhead {
  requested: string;
  routed: Promise<Route | null>;
  /** The enhancer's step, run once the router has answered; null when it doesn't run this turn. */
  enhanced: Promise<State> | null;
}

/** The enhancer's step on the turn's message, with the router's rewrite answer as its gate. */
async function enhanceAhead(
  host: EngineHost,
  state: State,
  config: RunConfig,
  routed: Promise<Route | null>,
): Promise<State> {
  const route = await routed;
  const gate = route?.rewrite === "no" || route?.rewrite === "maybe" ? { gate: route.rewrite } : {};
  return promptEnhancerPropose({ ...state, prompt_enhancement: gate }, config, {
    enhancer: host.enhancer,
    classifier: host.classifier,
  });
}

/** The enhancer's step runs ahead with the router: the graph's own step leaves it alone. */
export function enhancingAhead(): boolean {
  const ahead = scope().runLocal?.get("route_ahead") as RouteAhead | undefined;
  return Boolean(ahead?.enhanced);
}

/** The run's pending route, once: the agent step that holds its first call for it takes it. */
export function takeRouteAhead(): RouteAhead | null {
  const local = scope().runLocal;
  const ahead = (local?.get("route_ahead") as RouteAhead | undefined) ?? null;
  local?.delete("route_ahead");
  return ahead;
}

function cacheTtl(host: EngineHost, modelId: string): number | null {
  const ttl = host.models.cacheTtlSeconds?.(modelId);
  return ttl === null || ttl === undefined ? host.limits.restAfterSeconds : ttl;
}

/** The prompt cache of the previous call is gone (expired, or another model now). */
function isCold(state: State, host: EngineHost, configurable: Configurable, idle: number | null): boolean {
  if (idle === null) return false;
  const modelId = host.models.modelId(configurable);
  const switched = Boolean(state.last_model_id) && state.last_model_id !== modelId;
  const ttl = cacheTtl(host, modelId);
  return switched || (ttl !== null && idle >= ttl);
}

/**
 * At a new turn: put away the long arguments of earlier turns' calls; on a cold turn (or past a set
 * window), replace earlier results by references (SPEC §8).
 */
export async function startTurn(
  state: State,
  messages: BaseMessage[],
  host: EngineHost,
  configurable: Configurable,
  results: ResultStore | null,
): Promise<State> {
  const lastCall = state.last_model_call_at as number | undefined;
  const idle = lastCall ? Date.now() / 1000 - lastCall : null;
  const update: State = { turn_idle_seconds: idle, turn_evicted: 0 };
  const threadId = configurable.thread_id;
  if (results === null || !threadId || messages.length < 2) return update;
  const limits = host.limits;
  let calls: BaseMessage[] = [];
  if (limits.putAwayArgsFromChars !== null) {
    try {
      calls = await putAwayArgs(messages, {
        results,
        threadId: String(threadId),
        minChars: limits.putAwayArgsFromChars,
      });
    } catch (error) {
      log.error("consume_pending: putting away calls' arguments failed; keeping them in the conversation", error);
      calls = [];
    }
  }
  const withCalls = calls.length ? replaceById(messages, calls) : messages;
  const evicted = await evictResults(state, withCalls, host, configurable, results, String(threadId), idle);
  if (!calls.length && !evicted) return update;
  const after = evicted ? replaceById(withCalls, evicted.replaced) : withCalls;
  return {
    ...update,
    messages: [...calls.filter((m) => !evicted?.replaced.some((r) => r.id === m.id)), ...(evicted?.replaced ?? [])],
    ...(evicted
      ? {
          retrieved_context: evicted.context,
          turn_evicted: evicted.replaced.length,
          cold_fold: evicted.cold && limits.restCompactTokens !== null && totalTokens(after) > limits.restCompactTokens,
        }
      : {}),
  };
}

function replaceById(messages: BaseMessage[], replaced: readonly BaseMessage[]): BaseMessage[] {
  const byId = new Map(replaced.map((m) => [m.id, m]));
  return messages.map((m) => byId.get(m.id) ?? m);
}

/** On a cold turn (or past a set window), earlier results' references; null when none are replaced. */
async function evictResults(
  state: State,
  messages: BaseMessage[],
  host: EngineHost,
  configurable: Configurable,
  results: ResultStore,
  threadId: string,
  idle: number | null,
): Promise<{ replaced: ToolMessage[]; context: unknown; cold: boolean } | null> {
  const cold = isCold(state, host, configurable, idle);
  const limits = host.limits;
  const fmt = host.citations.format;
  const turns = cold ? 1 : limits.resultWindowTurns;
  if (turns === null) return null;
  let replaced: ToolMessage[];
  let goneHeaders: Set<string>;
  try {
    [replaced, goneHeaders] = await evict(messages, {
      results,
      threadId,
      turns,
      keep: host.tools.policy.pausing,
      minChars: limits.storeResultsFromChars,
      fmt,
      preview: host.digester === null,
    });
  } catch (error) {
    log.error("consume_pending: storing results failed; keeping them in the conversation", error);
    return null;
  }
  if (!replaced.length) return null;
  const byId = new Map(replaced.map((m) => [m.id, m]));
  const after = messages.map((m) => byId.get(m.id) ?? m);
  const context = RetrievedContext.fromState(state.retrieved_context);
  const visible = after.filter((m) => isTool(m) && !byId.has(m.id)).map((m) => textOf(m.content));
  const gone = messages.filter((m) => byId.has(m.id)).map((m) => textOf(m.content));
  context.forgetLabels(new Set([...goneHeaders, ...labelsGone(context.labels(), gone, visible)]));
  return { replaced, context: context.serialize(), cold };
}

/** Deliver the thread's inbox (and ended jobs) into the messages; at a new turn, reset per-turn state. */
export async function consumePending(
  state: State,
  config: RunConfig,
  options: { host: EngineHost; results?: ResultStore | null; inbox?: ThreadStore | null },
): Promise<State> {
  const { host } = options;
  const configurable = (config.configurable ?? {}) as Configurable;
  const runId = configurable.run_id;
  const messages = (state.messages as BaseMessage[] | undefined) ?? [];
  const startedWith = [...((state.deliveries as Record<string, unknown>[] | undefined) ?? [])];
  const newTurn = startedWith.length > 0 || (messages.length > 0 && isHuman(messages[messages.length - 1]));
  let routed: State = {};
  if (newTurn && !startedWith.length && host.router) {
    const requested = resolveEffort(configurable);
    const message = messages[messages.length - 1]!;
    const local = scope().runLocal;
    if (local && host.limits.routeAhead) {
      const features = (configurable.features as Record<string, unknown> | undefined) ?? {};
      const asked = askRouter(host, message, requested, configurable);
      const enhanced = host.enhancer && features.prompt_enhancer ? enhanceAhead(host, state, config, asked) : null;
      enhanced?.catch(() => undefined);
      local.set("route_ahead", { requested, routed: asked, enhanced } satisfies RouteAhead);
    } else routed = applyRoute(await askRouter(host, message, requested, configurable), requested, configurable);
  } else if (!newTurn && state.routed_effort) configurable.effort = state.routed_effort;
  let base: State = { effort: resolveEffort(configurable) };
  if (startedWith.length) base.deliveries = [];
  if (newTurn) {
    base = { ...base, ...NEW_TURN_RESET, ...routed };
    if (!startedWith.length) base.turn = Math.trunc(Number(state.turn || 0)) + 1;
    host.tools.newTurn(configurable);
    base = { ...base, ...(await startTurn(state, messages, host, configurable, options.results ?? null)) };
  }

  const newMessages: BaseMessage[] = await finishedJobs(state, host, configurable, base);
  if (newMessages.length) {
    const jobs = newMessages.filter(isTool).map((m) => {
      const extra = m.additional_kwargs as Record<string, unknown>;
      return { id: extra.job_id as string, ok: !extra.job_failed };
    });
    emitEvent({ type: "job_delivered", runId: runId ?? null, jobs });
  }

  const threadId = configurable.thread_id;
  let items: Record<string, unknown>[] = [];
  if (options.inbox && threadId && inboxWaiting()) {
    items = await options.inbox.take(String(threadId), runId ? String(runId) : null, currentOwner());
    inboxTaken();
  }

  const delivered: Record<string, unknown>[] = [];
  const handedIn: Record<string, unknown>[] = [];
  const seenDeliveries = new Set<unknown>(
    messages
      .map((m) => (m.additional_kwargs as Record<string, unknown> | undefined)?.delivery_id)
      .filter((id) => id !== undefined && id !== null),
  );
  for (const entry of [...startedWith, ...items]) {
    const delivery = entry.delivery as Record<string, unknown> | undefined;
    if (delivery && typeof delivery === "object" && !Array.isArray(delivery)) {
      if (seenDeliveries.has(entry.id)) continue;
      seenDeliveries.add(entry.id);
      newMessages.push(...deliveryPair(entry, delivery, host, configurable, base));
      handedIn.push({ id: entry.id ?? null, name: String(delivery.name) });
      continue;
    }
    const text = entry.message;
    if (typeof text !== "string" || !text.trim()) continue;
    const hostKeys = Object.fromEntries(
      Object.entries((entry.configurable as Record<string, unknown> | undefined) ?? {}).filter(
        ([k]) => !ENGINE_KEYS.has(k),
      ),
    );
    if (Object.keys(hostKeys).length) {
      Object.assign(configurable, hostKeys);
      forgetToolsets();
    }
    const messageId = entry.chat_message_id;
    newMessages.push(
      new HumanMessage({
        content: text,
        additional_kwargs: messageId ? { message_id: String(messageId) } : {},
      }),
    );
    delivered.push({ interruptId: entry.id ?? null, chatMessageId: entry.chat_message_id ?? null });
  }

  if (host.savedKeys.size) {
    base.host_keys = Object.fromEntries(
      [...host.savedKeys].filter((k) => k in configurable).map((k) => [k, configurable[k]]),
    );
  }

  if (!newMessages.length) return base;

  if (handedIn.length) emitEvent({ type: "delivered", runId: runId ?? null, deliveries: handedIn });
  if (delivered.length) emitEvent({ type: "user_message_delivered", runId: runId ?? null, delivered });

  const earlier = [...((base.messages as BaseMessage[] | undefined) ?? [])];
  if (newTurn && !startedWith.length) {
    const turn = messages[messages.length - 1]!;
    const moved = copyMessage(turn, { id: undefined });
    return { ...base, messages: [...earlier, new RemoveMessage({ id: turn.id! }), ...newMessages, moved] };
  }
  return { ...base, messages: [...earlier, ...newMessages] };
}

async function finishedJobs(
  state: State,
  host: EngineHost,
  configurable: Configurable,
  update: State,
): Promise<BaseMessage[]> {
  const listed = (state.jobs as Record<string, unknown>[] | undefined) ?? [];
  const jobs = currentJobs();
  const ended = jobs ? jobs.take(listed) : [];
  if (!ended.length) return [];
  const endedIds = new Set(ended.map((f) => f.id));
  update.jobs = listed.filter((job) => !endedIds.has(job.id as string));
  const external = new Set(listed.filter((job) => job.external).map((job) => job.id as string));
  const labels = new Map(listed.map((job) => [job.id as string, job.label as string | null | undefined]));
  const policy = host.tools.policy;
  const sources = new SourceCollector(host.citations.knownDocuments(configurable), host.citations.format);
  sources.addExplicitSources((state.sources as unknown[] | undefined) ?? [], { trusted: true });
  const messages: BaseMessage[] = [];
  for (const done of ended) {
    sources.addExplicitSources(done.sources, { trusted: true });
    let content = done.content;
    if (typeof content === "string" && !done.errored) {
      sources.extractDocumentSources(content);
      if (policy.webSources.has(done.name)) sources.extractWebSources(content);
    }
    content = wrapped(host, done.name, content, external.has(done.id), configurable);
    if (done.contentSeen) update.content_seen = true;
    const callId = `${done.id}_result`;
    messages.push(
      new AIMessage({
        content: "",
        tool_calls: [{ id: callId, name: done.name, args: { job: done.id }, type: "tool_call" }],
        additional_kwargs: { job_id: done.id },
      }),
      new ToolMessage({
        content: deliveredMessage({ ...done, content }, labels.get(done.id)) as string,
        name: done.name,
        tool_call_id: callId,
        additional_kwargs: { job_id: done.id, job_failed: done.errored },
      }),
    );
  }
  update.sources = sources.getAll();
  return messages;
}

/** A `delivery` entry as a call/result pair in its tool's name, through the guard. */
function deliveryPair(
  entry: Record<string, unknown>,
  delivery: Record<string, unknown>,
  host: EngineHost,
  configurable: Configurable,
  update: State,
): BaseMessage[] {
  const name = String(delivery.name);
  const external = Boolean(delivery.external);
  const content = wrapped(host, name, delivery.content ?? "", external, configurable);
  if (external) update.content_seen = true;
  const callId = `${pyStr(entry.id ?? null)}_delivery`;
  const meta = { delivery_id: entry.id ?? null };
  return [
    new AIMessage({
      content: "",
      tool_calls: [
        {
          id: callId,
          name,
          args: { ...((delivery.args as Record<string, unknown> | undefined) ?? {}) },
          type: "tool_call",
        },
      ],
      additional_kwargs: meta,
    }),
    new ToolMessage({ content: content as string, name, tool_call_id: callId, additional_kwargs: meta }),
  ];
}

/** `content` through the guard as that tool's output; the text parts of a list each. */
function wrapped(
  host: EngineHost,
  name: string,
  content: unknown,
  external: boolean,
  configurable: Configurable,
): unknown {
  const wrap = (text: string) => host.guard.wrap(name, text, { external, configurable, cache: {} });
  if (typeof content === "string") return wrap(content);
  if (Array.isArray(content)) {
    return content.map((part: unknown) =>
      part && typeof part === "object" && (part as Record<string, unknown>).type === "text"
        ? { ...(part as Record<string, unknown>), text: wrap(String((part as Record<string, unknown>).text)) }
        : part,
    );
  }
  return content;
}
