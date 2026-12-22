// The agent's own runtime: steps a turn, saves after every step, pauses and resumes exactly.
//
// A run is a sequence of named steps; each step reads the thread's values and returns an update,
// and a route picks the next step. After every step the values are saved, so a run that dies
// loses at most the step it was in. A step (a tool inside it) pauses with `interrupt`; the
// thread is saved with the pause pending, and `Resume(answer)` runs the step again, where the
// same `interrupt` call now returns the answer. Answers are kept per scope (the tool call that
// paused) and a step keeps its own progress, so a resumed tools step re-runs only that call.

import { randomUUID } from "node:crypto";
import { hostname } from "node:os";
import { performance } from "node:perf_hooks";

import type { BaseMessage } from "@langchain/core/messages";

import type { RunSpend } from "./budget.js";
import type { Configurable, RunConfig } from "./context.js";
import {
  abortable,
  abortReason,
  after,
  type Canceller,
  CancelledError,
  type InboxHint,
  isCancelled,
  linkedController,
  scope,
  sleep,
  type StepRun,
  withScope,
  type Writer,
} from "./engine-context.js";
import type { EngineHost, ToolRequest, ToolSet } from "./host.js";
import { Jobs, listedJobs, STOP_REASONS, STOPPED_WITH_RUN } from "./jobs.js";
import { log } from "./log.js";
import { copyMessage, FORMAT, isRemove } from "./messages.js";
import { recordStep, TurnProfile } from "./profiling.js";
import { ModelGate, Preempted, SideWork } from "./side-work.js";
import { errorName, errorText } from "./py.js";
import {
  checkFormat,
  decode,
  DONE,
  encode,
  FAILED,
  type InboxEntry,
  type MessageCache,
  PAUSED,
  RUNNING,
  RunInfo,
  type RunSignals,
  STOPPED,
  type ThreadStore,
} from "./threads.js";

export const END = "end";

/** Thrown by `interrupt`; carries what to show the user. */
export class Pause extends Error {
  constructor(
    readonly value: unknown,
    readonly scope: string,
  ) {
    super("paused");
    this.name = "Pause";
  }
}

export function isPause(error: unknown): error is Pause {
  return error instanceof Pause;
}

export class NothingToResume extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NothingToResume";
  }
}

export class NothingToContinue extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NothingToContinue";
  }
}

/** The run took more steps than `EngineLimits.maxSteps`. */
export class StepLimitReached extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StepLimitReached";
  }
}

/** The thread waits for the user's answer to a pause: deliveries can't start a run on it. */
export class ThreadPaused extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ThreadPaused";
  }
}

export class InvalidDelivery extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InvalidDelivery";
  }
}

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** A `delivery` entry is well-formed (SPEC §6.2), or `InvalidDelivery`. */
export function checkDelivery(entry: Record<string, unknown>): void {
  const delivery = entry.delivery;
  if (!isPlainObject(delivery)) throw new InvalidDelivery("delivery must be an object");
  if (typeof delivery.name !== "string" || !delivery.name) {
    throw new InvalidDelivery("delivery.name must be a non-empty string");
  }
  const content = delivery.content ?? "";
  if (typeof content !== "string" && !Array.isArray(content)) {
    throw new InvalidDelivery("delivery.content must be a string or a list of parts");
  }
  if (!isPlainObject(delivery.args ?? {})) throw new InvalidDelivery("delivery.args must be an object");
  if (typeof (delivery.external ?? false) !== "boolean") {
    throw new InvalidDelivery("delivery.external must be a boolean");
  }
}

/** Another run, still alive, holds the thread. Send to its inbox instead. */
export class ThreadBusy extends Error {
  constructor(readonly run: RunInfo | null) {
    super(`thread is held by run ${run ? run.id : "?"}`);
    this.name = "ThreadBusy";
  }
}

/** How often a wait inside a step checks whether its run was asked to stop. */
const STOP_POLL_MS = 1000;

/** Wait `seconds`, ending early with `RunStopRequested` when the run is asked to stop (SPEC §4). */
export async function waitUnlessStopped(seconds: number, signal?: AbortSignal): Promise<void> {
  const check = scope().stopCheck;
  if (!check) return sleep(seconds * 1000, signal);
  for (let left = seconds * 1000; left > 0; left -= STOP_POLL_MS) {
    await sleep(Math.min(left, STOP_POLL_MS), signal);
    try {
      await check();
    } catch (error) {
      if (error instanceof RunStopRequested) throw error;
      log.warn("a stop check failed", error);
    }
  }
}

/** Someone asked the run to stop (`requestStop`), possibly from another process. */
export class RunStopRequested extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RunStopRequested";
  }
}

/** Another run took the thread over; this one stops without writing more. */
export class RunLost extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RunLost";
  }
}

/** The run passed `EngineLimits.maxRunSeconds`. */
export class RunTimedOut extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RunTimedOut";
  }
}

/** A tool call showed no progress for `EngineLimits.toolStallSeconds`. */
export class ToolStalled extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ToolStalled";
  }
}

/** The answer to the pause a thread waits on. */
export class Resume {
  constructor(readonly value: unknown) {}
}

export type RunInput = Record<string, unknown> | Resume | null;

/** What the run is waiting for: the question, and the answers given so far per scope. */
export interface PendingPause {
  step: string;
  scope: string;
  value: unknown;
  answers: Record<string, unknown[]>;
  progress: Record<string, unknown>;
}

/** A thread's state values: its messages and the other keys, all plain JSON. */
export type ThreadValues = Record<string, unknown> & { messages: BaseMessage[] };

export interface ThreadState {
  values: ThreadValues;
  pending: PendingPause | null;
  version: number;
  /** The step to run if the run continues; `end` once a run finished. */
  next: string | null;
  progress: Record<string, unknown>;
  answers: Record<string, unknown[]>;
}

function threadState(fields: Partial<ThreadState> & { values: Record<string, unknown> }): ThreadState {
  return { pending: null, version: 0, next: null, progress: {}, answers: {}, ...fields };
}

// ------------------------------------------------------------------ inside a step

/** `host.tools.tools(request)`, reused within the run unless `fresh`. */
export async function buildToolset(
  host: EngineHost,
  request: ToolRequest,
  options: { fresh: boolean },
): Promise<ToolSet> {
  const local = scope().runLocal;
  let cache = local?.get("toolsets") as Map<string, ToolSet> | undefined;
  if (local && !cache) {
    cache = new Map();
    local.set("toolsets", cache);
  }
  const key = JSON.stringify([request.effort, Boolean(request.contentSeen), Object.keys(request.openModules ?? {})]);
  if (!options.fresh && cache?.has(key)) return cache.get(key)!;
  const toolset = await host.tools.tools(request);
  cache?.set(key, toolset);
  return toolset;
}

/** The run resumed with an answer and this is its first ask; true once per run. */
export function takeResumed(): boolean {
  const local = scope().runLocal;
  if (!local) return false;
  const resumed = Boolean(local.get("resumed"));
  local.delete("resumed");
  return resumed;
}

/** The run builds its tools again at its next step (its host keys changed). */
export function forgetToolsets(): void {
  scope().runLocal?.delete("toolsets");
}

/** `make()`, once per run for `key`; outside a run, every call. */
export function perRun<T>(key: string, make: () => T): T {
  const local = scope().runLocal;
  if (!local) return make();
  const slot = `per_run:${key}`;
  if (!local.has(slot)) local.set(slot, make());
  return local.get(slot) as T;
}

/** Run `job` in the background after the run's previous `key` job; outside a run, now. */
export async function inOrder(key: string, job: () => Promise<unknown>): Promise<void> {
  const local = scope().runLocal;
  if (!local || !scope().background) {
    await job();
    return;
  }
  const slot = `in_order:${key}`;
  const previous = local.get(slot) as Promise<unknown> | undefined;
  local.set(
    slot,
    inBackground(async () => {
      if (previous) await previous.catch(() => undefined);
      await job();
    }),
  );
}

/** Wait for the jobs `inOrder` queued under `key` in this run. */
export async function waitInOrder(key: string): Promise<void> {
  const last = scope().runLocal?.get(`in_order:${key}`) as Promise<unknown> | undefined;
  if (last) await last.catch(() => undefined);
}

/** The run's inbox may hold messages (outside a run: always). */
export function inboxWaiting(): boolean {
  const hint = scope().inbox;
  return !hint || hint.waiting;
}

/** The runtime the current run belongs to (null outside a run). */
export function currentOwner(): string | null {
  return scope().inbox?.owner ?? null;
}

/**
 * The messages waiting for the run, in order. They leave the inbox once the step that reads them
 * is saved; with a store that can't do that, and outside a run, now (SPEC §6.2).
 */
export async function readInbox(inbox: ThreadStore, threadId: string, runId: string | null): Promise<InboxEntry[]> {
  const hint = scope().inbox;
  let entries: InboxEntry[];
  if (hint && inbox.peekInbox && inbox.dropFromInbox) {
    const waiting = await inbox.peekInbox(threadId, runId, currentOwner());
    hint.read = waiting.map(([key]) => key);
    entries = waiting.map(([, entry]) => entry);
  } else entries = await inbox.take(threadId, runId, currentOwner());
  if (hint) hint.waiting = false;
  return entries;
}

/** The running tool call is still making progress (events it emits count too). */
export function reportProgress(): void {
  const clock = scope().progress;
  if (clock) clock.at = performance.now();
}

function pyFixed0(x: number): string {
  const floor = Math.floor(x);
  const rest = x - floor;
  if (rest === 0.5) return String(floor % 2 === 0 ? floor : floor + 1);
  return String(Math.round(x));
}

export { pyFixed0 };

/**
 * `job(signal)`, stopped once it shows no progress for `stallSeconds`: its signal aborts and
 * `ToolStalled` is thrown. Progress is any event the job emits, or `reportProgress()`.
 */
export async function watchProgress<T>(
  job: (signal: AbortSignal) => Promise<T>,
  stallSeconds: number | null | undefined,
): Promise<T> {
  const parent = scope().signal;
  const controller = linkedController(parent);
  if (!stallSeconds) {
    return withScope({ signal: controller.signal }, () => abortable(job(controller.signal), parent));
  }
  const clock = { at: performance.now() };
  const task = withScope({ progress: clock, signal: controller.signal }, () => job(controller.signal));
  let settled = false;
  task.then(
    () => (settled = true),
    () => (settled = true),
  );
  let onAbort: (() => void) | undefined;
  const aborted = parent
    ? new Promise<never>((_, reject) => {
        onAbort = () => reject(abortReason(parent));
        if (parent.aborted) onAbort();
        else parent.addEventListener("abort", onAbort, { once: true });
      })
    : null;
  aborted?.catch(() => undefined);
  const outcome = task.then(
    (value) => ({ value }),
    (error: unknown) => ({ error }),
  );
  try {
    for (;;) {
      const left = clock.at + stallSeconds * 1000 - performance.now();
      if (left <= 0) {
        throw new ToolStalled(
          `it showed no progress for ${pyFixed0(stallSeconds)} s and was stopped; try a narrower request or another way`,
        );
      }
      let timer: ReturnType<typeof setTimeout> | undefined;
      const waited = new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), left);
      });
      const result = await Promise.race([outcome, waited, ...(aborted ? [aborted] : [])]).finally(() =>
        clearTimeout(timer),
      );
      if (result === null) continue;
      if ("error" in result) throw result.error;
      return result.value;
    }
  } finally {
    if (parent && onAbort) parent.removeEventListener("abort", onAbort);
    if (!settled) {
      controller.abort(new CancelledError("stopped"));
      task.catch(() => undefined);
    }
  }
}

/** Ask the user: pauses the run the first time, returns their answer once resumed. */
export function interrupt(value: unknown): unknown {
  const run = scope().step;
  if (!run) throw new Error("interrupt() called outside an agent run");
  const key = scope().scope ?? run.name;
  const index = run.asked[key] ?? 0;
  run.asked[key] = index + 1;
  const answers = run.answers[key] ?? [];
  if (index < answers.length) return answers[index];
  throw new Pause(value, key);
}

/** Answers to pauses raised inside `fn` are kept under `key` (e.g. a tool call id). */
/** The id of the tool call running now (null outside one). */
export function currentToolCallId(): string | null {
  return scope().scope ?? null;
}

export function pauseScope<T>(key: string, fn: () => T): T {
  return withScope({ scope: key }, fn);
}

/** The current step's progress record, saved with a pause and handed back on resume. */
export function stepProgress(): Record<string, unknown> {
  return scope().step?.progress ?? {};
}

/** Save the current step's progress now, so a run that dies keeps what the step finished. */
export function saveProgressNow(): void {
  scope().step?.saveProgress();
}

/** Start `job` alongside the run; the run waits for it before it returns. */
export function inBackground<T>(job: () => Promise<T>): Promise<T> {
  const task = job();
  task.catch(() => undefined);
  scope().background?.add(task);
  return task;
}

async function awaitBackground(jobs: Set<Promise<unknown>>, signal?: AbortSignal): Promise<void> {
  while (jobs.size) {
    const pending = [...jobs];
    for (const job of pending) jobs.delete(job);
    await abortable(Promise.allSettled(pending), signal);
  }
}

/** Send `[kind, payload]` to whoever streams this run; dropped otherwise. */
export function write(kind: string, payload: unknown): void {
  if (kind === "custom") {
    reportProgress();
    countSpend(payload);
  }
  scope().writer?.(kind, payload);
}

/** The budget the current run spends from (its own, or the run that started it). */
export function currentSpend(): RunSpend | null {
  return scope().spend ?? null;
}

function countSpend(payload: unknown): void {
  const { spend, runLocal } = scope();
  if (!spend || runLocal !== spend.owner || !payload || typeof payload !== "object") return;
  const type = (payload as Record<string, unknown>).type;
  if (type === "model_call" || type === "usage") spend.add(payload as Record<string, unknown>);
}

/** Stop here when the run was cancelled. */
export function checkCancelled(): void {
  const signal = scope().signal;
  if (signal?.aborted) throw signal.reason instanceof Error ? signal.reason : new CancelledError();
}

// ------------------------------------------------------------------- merging

let uuid: () => string = randomUUID;

/** Same id replaces in place, a removal deletes, the rest appends; ids are assigned. */
export function mergeMessages(current: BaseMessage[], updates: BaseMessage[]): BaseMessage[] {
  const merged = [...current];
  const index = new Map<string, number>();
  merged.forEach((m, i) => {
    if (m.id) index.set(m.id, i);
  });
  const removed = new Set<string>();
  for (let message of updates) {
    if (isRemove(message)) {
      if (!message.id || !index.has(message.id)) {
        throw new Error(`cannot remove message '${message.id}': not in the thread`);
      }
      removed.add(message.id);
      continue;
    }
    if (!message.id) message = copyMessage(message, { id: uuid() });
    const at = index.get(message.id!);
    if (at !== undefined) {
      merged[at] = message;
      removed.delete(message.id!);
    } else {
      index.set(message.id!, merged.length);
      merged.push(message);
    }
  }
  return merged.filter((m) => !m.id || !removed.has(m.id));
}

export function applyUpdate(values: Record<string, unknown>, update: Record<string, unknown>): void {
  for (const [key, value] of Object.entries(update)) {
    if (key === "messages")
      values.messages = mergeMessages((values.messages as BaseMessage[]) ?? [], [...(value as BaseMessage[])]);
    else values[key] = value;
  }
}

export function withIds(messages: BaseMessage[]): BaseMessage[] {
  return mergeMessages([], messages);
}

// ------------------------------------------------------------------- the run

export type Step = (
  state: Record<string, unknown>,
  config: RunConfig,
) => Promise<Record<string, unknown> | null | undefined>;
export type Route = (state: Record<string, unknown>, config: RunConfig) => string;

const WAIT_POLL_SECONDS = 3.0;
const HOLD_CHECK_SECONDS = 30.0;
/** A run whose end can't be recorded tries again after a wait that doubles up to this. */
const END_RETRY_MAX_SECONDS = 5.0;
/** In the saved progress: the inbox entries the saved step read, until they leave the inbox. */
const INBOX_READ_KEY = "inbox_read";

/** An owner id for this runtime: the host name and a fresh suffix. */
export function processOwnerId(): string {
  return `${hostname()}/${randomUUID().replace(/-/g, "").slice(0, 12)}`;
}

const DRAIN = Symbol("drain");
type Input = RunInput | typeof DRAIN;

function now(): number {
  return Date.now() / 1000;
}

function monotonic(): number {
  return performance.now() / 1000;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null || typeof a !== "object") return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    const bb = b as unknown[];
    return a.length === bb.length && a.every((v, i) => deepEqual(v, bb[i]));
  }
  const ka = Object.keys(a as object);
  const kb = Object.keys(b as object);
  return (
    ka.length === kb.length &&
    ka.every(
      (k) => k in (b as object) && deepEqual((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]),
    )
  );
}

function truthy(value: unknown): boolean {
  if (Array.isArray(value)) return value.length > 0;
  if (value && typeof value === "object") return Object.keys(value).length > 0;
  return Boolean(value);
}

/** `update` would change `values`. */
function changes(values: Record<string, unknown>, update: Record<string, unknown>): boolean {
  return Object.entries(update).some(([k, v]) =>
    k === "messages" ? truthy(v) : !(k in values) || !deepEqual(values[k] ?? null, v ?? null),
  );
}

function kindOf(input: Input): string {
  if (input instanceof Resume) return "resume";
  return input === null ? "continue" : "turn";
}

export function threadIdOf(config: RunConfig | null | undefined): string {
  const threadId = config?.configurable?.thread_id;
  if (!threadId) throw new Error("config.configurable.thread_id is required");
  return String(threadId);
}

/** Writes the thread in the background, newest state wins (SPEC §6.1 saves). */
class Saver {
  version: number;
  private full: [string, number] | null = null;
  private progressSave: [string, string, number] | null = null;
  private running = false;
  private done: Promise<void> = Promise.resolve();
  private error: unknown = null;
  private readonly encoded: MessageCache = new Map();
  closed = false;
  refused = false;
  stop = false;
  written = 0;
  readonly inbox = scope().inbox;

  constructor(
    private readonly threads: ThreadStore,
    private readonly threadId: string,
    version: number,
    private readonly runId: string | null = null,
    private readonly owner: string | null = null,
  ) {
    this.version = version;
  }

  save(
    values: Record<string, unknown>,
    nextStep: string,
    progress: Record<string, unknown>,
    pending: PendingPause | null = null,
    answers: Record<string, unknown[]> | null = null,
  ): void {
    if (this.closed) return;
    this.version += 1;
    const document = JSON.stringify({
      format: FORMAT,
      values: encode(values, this.encoded),
      next: nextStep,
      progress,
      answers: answers ?? {},
      pending: pending ? { scope: pending.scope, value: pending.value, answers: pending.answers } : null,
    });
    this.full = [document, this.version];
    this.progressSave = null;
    this.start();
  }

  saveProgress(nextStep: string, progress: Record<string, unknown>): void {
    if (this.closed) return;
    this.version += 1;
    this.progressSave = [JSON.stringify(progress), nextStep, this.version];
    this.start();
  }

  private start(): void {
    if (this.running) return;
    this.running = true;
    this.done = this.writeLoop();
  }

  private async writeLoop(): Promise<void> {
    try {
      while (this.full || this.progressSave) {
        let signals: RunSignals | null;
        if (this.full) {
          const [document, version] = this.full;
          this.full = null;
          signals = await this.threads.save(this.threadId, document, version, this.runId, this.owner);
        } else {
          const [progress, nextStep, version] = this.progressSave!;
          this.progressSave = null;
          signals = await this.threads.saveProgress(this.threadId, progress, nextStep, version, this.runId, this.owner);
        }
        this.note(signals);
      }
    } catch (error) {
      this.error = error;
    } finally {
      this.running = false;
    }
  }

  private note(signals: RunSignals | null): void {
    this.written += 1;
    this.refused = signals === null;
    if (signals !== null) {
      this.stop = this.stop || signals.stop;
      if (signals.inbox && this.inbox) this.inbox.waiting = true;
    }
  }

  /** Wait until everything queued is written; a failed write is thrown. */
  async flush(): Promise<void> {
    if ((this.full || this.progressSave) && this.error === null) this.start();
    while (this.running) await this.done;
    if (this.error !== null) throw this.error;
  }
}

/** The run's time limit: aborts the run when it passes, and can be moved. */
class RunLimit {
  expired = false;
  private cancelTimer = () => {};
  private generation = 0;

  constructor(
    private readonly controller: Canceller,
    seconds: number | null,
  ) {
    if (seconds !== null) this.reschedule(seconds);
  }

  /** A limit already passed takes effect at the run's next await, as `asyncio.timeout(0)` does. */
  reschedule(seconds: number): void {
    this.clear();
    const generation = this.generation;
    const expire = () => {
      if (generation !== this.generation) return;
      this.expired = true;
      this.controller.abort(new RunLimitExpired());
    };
    if (seconds <= 0) queueMicrotask(expire);
    else this.cancelTimer = after(seconds * 1000, expire);
  }

  clear(): void {
    this.generation += 1;
    this.cancelTimer();
  }
}

class RunLimitExpired extends Error {
  constructor() {
    super("the run's time limit passed");
    this.name = "TimeoutError";
  }
}

interface Where {
  step: string | null;
  run: RunInfo;
  checked: number;
  writesSeen: number;
}

/** Items pushed by a run, read by its stream; closing ends the stream. */
class AsyncQueue<T> implements AsyncIterable<T> {
  private items: T[] = [];
  private waiting: ((result: IteratorResult<T>) => void) | null = null;
  private closed = false;

  push(item: T): void {
    if (this.closed) return;
    if (this.waiting) {
      const wake = this.waiting;
      this.waiting = null;
      wake({ value: item, done: false });
    } else {
      this.items.push(item);
    }
  }

  close(): void {
    this.closed = true;
    if (this.waiting) {
      const wake = this.waiting;
      this.waiting = null;
      wake({ value: undefined as never, done: true });
    }
  }

  [Symbol.asyncIterator](): AsyncIterator<T> {
    return {
      next: () => {
        if (this.items.length) return Promise.resolve({ value: this.items.shift()!, done: false });
        if (this.closed) return Promise.resolve({ value: undefined as never, done: true });
        return new Promise((resolve) => (this.waiting = resolve));
      },
    };
  }
}

export interface AgentRuntimeOptions {
  threads: ThreadStore;
  steps: Record<string, Step>;
  routes: Record<string, Route>;
  start: string;
  maxSteps: number;
  onNewTurn: (
    values: Record<string, unknown>,
    unfinishedStep: string | null,
    progress: Record<string, unknown>,
    input: Record<string, unknown> | null,
  ) => void;
  inboxStep?: string | null;
  maxRunSeconds?: number | null;
  owner?: string | null;
  leaseSeconds?: number;
  /** After a run recorded `done`: start the turn hooks. */
  afterDone?: ((values: Record<string, unknown>, config: RunConfig) => void) | null;
  /** The model serves one request at a time: side work waits for the runs (SPEC §22). */
  sharedModel?: boolean;
  /** A side-work queue shared with other runtimes on the same model; default: this runtime's own. */
  sideWork?: SideWork | null;
  /** Sends a thread's next-turn prefix to the model (`prewarm`); false when it could not. */
  prewarm?: ((values: Record<string, unknown>, config: RunConfig) => Promise<boolean>) | null;
  /** The run's budget from its run keys and run-local values; null: none (SPEC §7). */
  spend?: ((configurable: Configurable, owner: Map<unknown, unknown>) => RunSpend | null) | null;
}

export interface RunOptions {
  /** Aborting it cancels the run: it ends `stopped` (or is handed off while shutting down). */
  signal?: AbortSignal;
}

export type StreamItem = [kind: "token" | "custom" | string, payload: unknown];

/**
 * Runs turns over a thread store; built by `createAgentRuntime`.
 *
 * Inputs: `{messages: [...]}` starts a new turn (closing out whatever the previous run left
 * unfinished); `new Resume(answer)` answers the pending pause; `null` continues a run that
 * failed, was stopped, died or was handed off, from the step it was in.
 */
export class AgentRuntime {
  readonly threads: ThreadStore;
  readonly ownerId: string;
  private readonly steps: Record<string, Step>;
  private readonly routes: Record<string, Route>;
  private readonly startStep: string;
  private readonly maxSteps: number;
  private readonly onNewTurn: AgentRuntimeOptions["onNewTurn"];
  private readonly inboxStep: string | null;
  private readonly maxRunSeconds: number | null;
  private readonly leaseSeconds: number;
  private leaseTimer: ReturnType<typeof setInterval> | null = null;
  private shuttingDown = false;
  private readonly active = new Set<string>();
  private readonly running = new Set<string>();
  private leaseOk = 0;
  private readonly jobsByThread = new Map<string, Jobs>();
  private readonly afterDone: AgentRuntimeOptions["afterDone"];
  /** Turn hooks still running (`detach`), with the controllers that cancel them. */
  private readonly detached = new Map<Promise<void>, AbortController>();
  /** With a shared model: the side-work queue, and the gate background jobs' model calls pass. */
  readonly sideWork: SideWork | null;
  readonly gate: ModelGate | null;
  private readonly prewarmer: AgentRuntimeOptions["prewarm"];
  private readonly spender: AgentRuntimeOptions["spend"];

  constructor(options: AgentRuntimeOptions) {
    this.threads = options.threads;
    this.steps = options.steps;
    this.routes = options.routes;
    this.startStep = options.start;
    this.maxSteps = options.maxSteps;
    this.onNewTurn = options.onNewTurn;
    this.inboxStep = options.inboxStep ?? null;
    this.maxRunSeconds = options.maxRunSeconds ?? null;
    this.ownerId = options.owner || processOwnerId();
    this.leaseSeconds = options.leaseSeconds ?? 30;
    this.afterDone = options.afterDone ?? null;
    this.sideWork = options.sharedModel
      ? (options.sideWork ?? new SideWork((job, controller, writer) => this.detach(job, { controller, writer })))
      : null;
    this.gate = options.sharedModel ? new ModelGate() : null;
    this.prewarmer = options.prewarm ?? null;
    this.spender = options.spend ?? null;
  }

  /**
   * Have the model cache the thread's prompt up to its next message, while the user writes it
   * (SPEC §22). False when the host can't prewarm, the thread is busy or waits for an answer.
   */
  async prewarm(config: RunConfig): Promise<boolean> {
    if (!this.prewarmer) return false;
    const threadId = threadIdOf(config);
    const run = await this.threads.runOf(threadId);
    if (run && run.state === RUNNING && (await this.alive(run))) return false;
    const thread = await this.getState(config);
    if (thread.pending !== null) return false;
    this.sideWork?.enter(threadId, { turn: false });
    try {
      return await this.prewarmer(thread.values, config);
    } catch (error) {
      log.warn(`prewarm thread=${threadId} failed: ${String(error)}`);
      return false;
    } finally {
      this.sideWork?.leave();
    }
  }

  get stepNames(): ReadonlySet<string> {
    return new Set(Object.keys(this.steps));
  }

  /** Hold this runtime's lease, renewed every third of `leaseSeconds`. */
  async start(): Promise<void> {
    await this.renewOnce();
    this.leaseTimer = setInterval(
      () => {
        this.renewOnce().catch((error: unknown) => log.error(`lease: renewing ${this.ownerId} failed`, error));
      },
      (this.leaseSeconds / 3) * 1000,
    );
    this.leaseTimer.unref?.();
  }

  /** End the lease. */
  async stop(): Promise<void> {
    if (this.leaseTimer !== null) clearInterval(this.leaseTimer);
    this.leaseTimer = null;
    try {
      await this.threads.endLease(this.ownerId);
    } catch (error) {
      log.error(`lease: ending ${this.ownerId} failed`, error);
    }
  }

  private async renewOnce(): Promise<void> {
    const started = monotonic();
    await this.threads.renewLease(this.ownerId, this.leaseSeconds);
    this.leaseOk = started;
  }

  private async freshLease(): Promise<void> {
    if (this.leaseTimer === null) return;
    if (monotonic() - this.leaseOk > this.leaseSeconds / 2) await this.renewOnce();
  }

  /** Other runtimes' running runs whose lease is gone: `[threadId, run]`. */
  async orphans(limit = 100): Promise<[string, RunInfo][]> {
    return (await this.threads.orphans(limit)).filter(([, run]) => run.owner !== this.ownerId);
  }

  /**
   * Hold the thread of `run` (gone with its runtime) here, as a takeover. Running it with input
   * `null` and the same run id continues it from its step.
   */
  async adopt(threadId: string, run: RunInfo): Promise<RunInfo> {
    if (run.owner === this.ownerId || this.running.has(run.id) || this.active.has(run.id)) throw new ThreadBusy(run);
    this.active.add(run.id);
    try {
      return await this.adoptReserved(threadId, run);
    } catch (error) {
      this.active.delete(run.id);
      throw error;
    }
  }

  private async adoptReserved(threadId: string, run: RunInfo): Promise<RunInfo> {
    await this.freshLease();
    const adopted = new RunInfo({
      id: run.id,
      owner: this.ownerId,
      state: RUNNING,
      startedAt: run.handedOff ? run.startedAt : now(),
      step: run.step,
      takeovers: run.handedOff ? run.takeovers : run.takeovers + 1,
      began: run.began,
    });
    const current = await this.threads.runOf(threadId);
    if (
      current === null ||
      current.id !== run.id ||
      current.owner !== run.owner ||
      current.state !== RUNNING ||
      !(await this.threads.claim(threadId, adopted, { replacing: run }))
    ) {
      throw new ThreadBusy(current);
    }
    log.warn(`run.adopt thread=${threadId} run=${run.id} from=${run.owner} takeovers=${adopted.takeovers}`);
    return adopted;
  }

  get stopping(): boolean {
    return this.shuttingDown;
  }

  /**
   * Runs cancelled from now on are handed off, not ended, for another runtime to adopt. The
   * promise gives the turn hooks still running up to `waitSeconds`, then cancels the rest.
   */
  shutdown(waitSeconds = 10): Promise<void> {
    this.shuttingDown = true;
    return this.settled(waitSeconds).then((all) => {
      if (all) return;
      log.warn(`shutdown: cancelling ${this.detached.size} turn hook(s) still running`);
      this.sideWork?.cancel(new CancelledError("shutdown"));
      for (const controller of this.detached.values()) controller.abort(new CancelledError("shutdown"));
    });
  }

  /** Run `job()` outside any run, tracked for `settled` and `shutdown`; what it streams goes to `writer`. */
  detach(
    job: () => Promise<unknown>,
    options: { writer?: Writer | null; controller?: AbortController } = {},
  ): Promise<void> {
    const controller = options.controller ?? new AbortController();
    const task = withScope(
      {
        writer: options.writer ?? undefined,
        background: undefined,
        runLocal: undefined,
        inbox: undefined,
        step: undefined,
        jobs: undefined,
        progress: undefined,
        profile: undefined,
        signal: controller.signal,
        sideWork: undefined,
        gate: undefined,
        inJob: undefined,
        stopCheck: undefined,
        spend: undefined,
      },
      async () => {
        try {
          await job();
        } catch (error) {
          if (!(controller.signal.reason instanceof Preempted)) log.error("turn hook failed", error);
        }
      },
    );
    this.detached.set(task, controller);
    void task.finally(() => this.detached.delete(task));
    return task;
  }

  /** Wait for the turn hooks still running; false when `timeoutSeconds` passed first. */
  async settled(timeoutSeconds?: number): Promise<boolean> {
    const deadline = timeoutSeconds === undefined ? null : performance.now() + timeoutSeconds * 1000;
    while (this.detached.size || this.sideWork?.pending) {
      const pending: Promise<unknown>[] = [...this.detached.keys()];
      if (this.sideWork?.pending) pending.push(this.sideWork.drained());
      if (deadline === null) {
        await Promise.allSettled(pending);
      } else {
        const left = deadline - performance.now();
        if (left <= 0) return false;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const expired = await Promise.race([
          Promise.allSettled(pending).then(() => false),
          new Promise<boolean>((resolve) => (timer = setTimeout(() => resolve(true), left))),
        ]);
        clearTimeout(timer);
        if (expired) return false;
      }
      for (const task of pending) this.detached.delete(task as Promise<void>);
    }
    return true;
  }

  async getState(config: RunConfig): Promise<ThreadState> {
    const row = await this.threads.load(threadIdOf(config));
    if (row === null) return threadState({ values: { messages: [] } });
    const [document, version] = row;
    checkFormat(document);
    const pending = document.pending as { scope: string; value: unknown; answers: Record<string, unknown[]> } | null;
    const next = (document.next as string | null | undefined) ?? null;
    const progress = (document.progress as Record<string, unknown> | null | undefined) ?? {};
    return threadState({
      values: decode(document.values as Record<string, unknown>) as ThreadValues,
      pending: pending
        ? { step: next!, scope: pending.scope, value: pending.value, answers: pending.answers ?? {}, progress }
        : null,
      version,
      next,
      progress,
      answers: (document.answers as Record<string, unknown[]> | null | undefined) ?? {},
    });
  }

  /** The run holding the thread, or how the last one ended. */
  runOf(config: RunConfig): Promise<RunInfo | null> {
    return this.threads.runOf(threadIdOf(config));
  }

  /** The background jobs the thread's live run waits for after its reply. */
  async waitingFor(config: RunConfig): Promise<Record<string, unknown>[]> {
    if (!(await this.alive(await this.runOf(config)))) return [];
    const thread = await this.getState(config);
    if (thread.next && thread.next !== END) return [];
    return [...((thread.values.jobs as Record<string, unknown>[] | undefined) ?? [])];
  }

  /** `run` started longer ago than the time limit allows (plus a minute). */
  pastTimeLimit(run: RunInfo): boolean {
    return Boolean(this.maxRunSeconds && now() - run.startedAt > this.maxRunSeconds + 60);
  }

  /** `run` is running in a process that still exists, within the time limit. */
  async alive(run: RunInfo | null): Promise<boolean> {
    if (run === null || run.state !== RUNNING) return false;
    if (this.pastTimeLimit(run)) return false;
    if (run.owner === this.ownerId) return this.active.has(run.id);
    return this.threads.leaseAlive(run.owner);
  }

  /**
   * End `runId`'s hold on the thread if its record is in `fromStates`: for a run claimed ahead
   * that never ran, or (`fromStates: [PAUSED]`) one that waits for an answer.
   */
  async release(
    config: RunConfig,
    runId: string,
    options: { state?: string; error?: string | null; fromStates?: string[]; owner?: string | null } = {},
  ): Promise<boolean> {
    if (this.running.has(runId)) return false;
    const threadId = threadIdOf(config);
    this.active.delete(runId);
    const current = await this.threads.runOf(threadId);
    const fromStates = options.fromStates ?? [RUNNING];
    if (current === null || current.id !== runId || !fromStates.includes(current.state)) return false;
    if (current.state === RUNNING && current.owner !== (options.owner || this.ownerId)) return false;
    log.warn(`run.release thread=${threadId} run=${runId} state=${options.state ?? STOPPED}`);
    return this.end(threadId, current, options.state ?? STOPPED, { step: current.step, error: options.error ?? null });
  }

  /** Ask `runId` to stop, wherever it runs; it stops before its next step. */
  async requestStop(config: RunConfig, runId: string): Promise<boolean> {
    const threadId = threadIdOf(config);
    const asked = await this.threads.requestStop(threadId, runId);
    this.wake(threadId);
    return asked;
  }

  /** Put a user message in the inbox of the live run; null when no live run holds the thread. */
  async send(config: RunConfig, entry: InboxEntry): Promise<RunInfo | null> {
    if ("delivery" in entry) checkDelivery(entry as Record<string, unknown>);
    const threadId = threadIdOf(config);
    const run = await this.threads.runOf(threadId);
    if (!(await this.alive(run))) return null;
    const queued = await this.threads.enqueue(threadId, entry, run!.id);
    this.wake(threadId);
    return queued;
  }

  private wake(threadId: string): void {
    this.jobsByThread.get(threadId)?.changed.set();
  }

  /** Run a turn, resume or continue one, to its end or its next pause; returns the values. */
  async invoke(input: RunInput, config: RunConfig, options: RunOptions = {}): Promise<ThreadValues> {
    const parent = scope();
    const profile = new TurnProfile();
    try {
      return await withScope({ profile }, async () => {
        const [run, thread] = await this.begin(input, config);
        if (run === null) return thread.values;
        const controller = linkedController(options.signal, parent.signal);
        const result = await withScope({ signal: controller.signal }, () =>
          this.timedRun(input, config, run, thread, profile, controller),
        );
        return result.values;
      });
    } finally {
      profile.ended = monotonic();
      parent.profile?.absorb(profile);
    }
  }

  /** Run like `invoke`, yielding `["token", text]` and `["custom", event]`. */
  async *stream(input: RunInput, config: RunConfig, options: RunOptions = {}): AsyncGenerator<StreamItem> {
    const parent = scope();
    const profile = new TurnProfile();
    try {
      let begun: [RunInfo | null, ThreadState];
      try {
        begun = await withScope({ profile }, () => this.begin(input, config));
      } catch (error) {
        if (!(error instanceof ThreadBusy) && error && typeof error === "object") {
          (error as { beforeRun?: boolean }).beforeRun = true;
        }
        throw error;
      }
      const [run, thread] = begun;
      if (run === null) return;
      const queue = new AsyncQueue<StreamItem>();
      const controller = linkedController(options.signal, parent.signal);
      const writer: Writer = (kind, payload) => queue.push([kind, payload]);
      let settled = false;
      const task = withScope({ profile, writer, signal: controller.signal }, () =>
        this.timedRun(input, config, run, thread, profile, controller),
      ).finally(() => queue.close());
      task.then(
        () => (settled = true),
        () => (settled = true),
      );
      try {
        for await (const item of queue) yield item;
        await task;
      } finally {
        if (!settled) {
          controller.abort(new CancelledError("the stream was closed"));
          await task.catch(() => undefined);
        }
      }
    } finally {
      profile.ended = monotonic();
      parent.profile?.absorb(profile);
    }
  }

  /** Hold the thread for `runId` ahead of running it; running it later with that id keeps the claim. */
  async claim(config: RunConfig, runId: string): Promise<RunInfo> {
    if (this.running.has(runId) || this.active.has(runId)) {
      throw new ThreadBusy(await this.threads.runOf(threadIdOf(config)));
    }
    return this.claimRun(config, runId);
  }

  private async claimRun(
    config: RunConfig,
    runId: string,
    options: { began?: boolean; startedAt?: number | null } = {},
  ): Promise<RunInfo> {
    const threadId = threadIdOf(config);
    await this.freshLease();
    const run = new RunInfo({
      id: runId,
      owner: this.ownerId,
      state: RUNNING,
      startedAt: options.startedAt || now(),
      began: options.began ?? false,
    });
    this.active.add(run.id);
    try {
      if (!(await this.threads.claim(threadId, run))) await this.takeOver(threadId, run);
    } catch (error) {
      this.active.delete(run.id);
      throw error;
    }
    return run;
  }

  /** Claim the thread for `run` from a run that is gone; ThreadBusy when it is alive. */
  private async takeOver(threadId: string, run: RunInfo): Promise<void> {
    const current = await this.threads.runOf(threadId);
    let replacing: RunInfo | null = null;
    if (current && current.state === RUNNING) {
      if (await this.alive(current)) throw new ThreadBusy(current);
      replacing = current;
      log.warn(`run.takeover thread=${threadId} run=${run.id} from=${current.id} owner=${current.owner}`);
    }
    if (!(await this.threads.claim(threadId, run, { replacing }))) {
      throw new ThreadBusy(await this.threads.runOf(threadId));
    }
  }

  private async begin(input: RunInput, config: RunConfig): Promise<[RunInfo | null, ThreadState]> {
    const threadId = threadIdOf(config);
    const configurable = config.configurable ?? {};
    const runId = String(configurable.run_id || randomUUID());
    if (input instanceof Resume || input === null) {
      const thread = await this.getState(config);
      if (input instanceof Resume && thread.pending === null) {
        throw new NothingToResume(`thread ${threadId} has no pending pause`);
      }
      if (input === null && thread.pending !== null) {
        const held = await this.heldHere(threadId, runId);
        if (held) {
          await this.end(threadId, held, PAUSED, { step: thread.next });
          this.active.delete(runId);
        }
        throw new NothingToContinue(`thread ${threadId} is waiting for an answer`);
      }
      if (
        input === null &&
        (!thread.next || thread.next === END) &&
        !truthy(thread.values.jobs) &&
        !(await this.heldHere(threadId, runId))
      ) {
        return [null, thread];
      }
    } else if ("deliveries" in input) {
      for (const entry of (input.deliveries as Record<string, unknown>[] | undefined) ?? []) checkDelivery(entry);
      if ((await this.getState(config)).pending !== null) {
        throw new ThreadPaused(`thread ${threadId} is waiting for an answer`);
      }
    }
    if (this.running.has(runId)) throw new ThreadBusy(await this.threads.runOf(threadId));
    this.running.add(runId);
    let run: RunInfo;
    try {
      const held = await this.recordedHere(threadId, runId);
      run = await this.claimRun(config, runId, { began: true, startedAt: held?.startedAt });
    } catch (error) {
      this.running.delete(runId);
      throw error;
    }
    let thread: ThreadState;
    try {
      thread = await this.getState(config);
    } catch (error) {
      this.active.delete(run.id);
      this.running.delete(run.id);
      await this.end(threadId, run, FAILED, { error: "loading the thread failed" });
      throw error;
    }
    log.info(`run.start thread=${threadId} run=${run.id} kind=${kindOf(input)} next=${thread.next}`);
    return [run, thread];
  }

  /** The thread's record, when it says `runId` is running in this runtime. */
  private async recordedHere(threadId: string, runId: string): Promise<RunInfo | null> {
    const run = await this.threads.runOf(threadId);
    return run && run.id === runId && run.owner === this.ownerId && run.state === RUNNING ? run : null;
  }

  /** The record of `runId`, claimed or adopted by this runtime and not being driven. */
  private async heldHere(threadId: string, runId: string): Promise<RunInfo | null> {
    return this.running.has(runId) ? null : this.recordedHere(threadId, runId);
  }

  private async end(
    threadId: string,
    run: RunInfo,
    state: string,
    options: { step?: string | null; error?: string | null } = {},
  ): Promise<boolean> {
    const ended = run.with({ state, endedAt: now(), step: options.step ?? null, error: options.error ?? null });
    try {
      return await this.threads.end(threadId, ended);
    } catch (error) {
      log.error(`run.end thread=${threadId} run=${run.id}: recording ${state} failed`, error);
      return false;
    }
  }

  private async handOff(threadId: string, run: RunInfo, step: string | null): Promise<void> {
    try {
      await this.threads.end(threadId, run.with({ step, handedOff: true }));
    } catch (error) {
      log.error(`run.handoff thread=${threadId} run=${run.id}: recording it failed`, error);
    }
  }

  private async timedRun(
    input: RunInput,
    config: RunConfig,
    run: RunInfo,
    thread: ThreadState,
    profile: TurnProfile,
    controller: Canceller,
  ): Promise<ThreadState> {
    const threadId = threadIdOf(config);
    const where: Where = { step: null, run, checked: -Infinity, writesSeen: 0 };
    let outcome = "error";
    const background = new Set<Promise<unknown>>();
    const inbox: InboxHint = { waiting: true, owner: run.owner, read: [] };
    const runLocal = new Map<unknown, unknown>([["resumed", input instanceof Resume]]);
    this.forgetOldJobs();
    let openJobs = this.jobsByThread.get(threadId);
    if (!openJobs) {
      openJobs = new Jobs();
      this.jobsByThread.set(threadId, openJobs);
    }
    const jobs = openJobs;
    jobs.endedAt = null;
    jobs.adopt(listedJobs(thread.values, thread.progress));
    jobs.attach(scope().writer ?? null);
    this.sideWork?.enter(threadId);
    const limit = new RunLimit(
      controller,
      this.maxRunSeconds ? Math.max(0, run.startedAt + this.maxRunSeconds - now()) : null,
    );
    // A task's runtime inside a run keeps the caller's gate: the model is the same.
    const outer = scope();
    const shared = {
      sideWork: outer.sideWork ?? this.sideWork ?? undefined,
      gate: outer.gate ?? this.gate ?? undefined,
    };
    const spend = this.spender && !outer.spend ? this.spender(config.configurable ?? {}, runLocal) : null;
    const outerCheck = outer.stopCheck;
    const stopCheck = async () => {
      await outerCheck?.();
      const [current] = await this.threads.watch(threadId);
      if (current?.id === run.id && current.stop) throw new RunStopRequested(`run ${run.id} was asked to stop`);
    };
    return withScope(
      { background, inbox, runLocal, jobs, stopCheck, ...shared, ...(spend ? { spend } : {}) },
      async () => {
        let retryIn = 0;
        try {
          let result = await this.runSteps(input, config, thread, where);
          while (!result.pending) {
            await awaitBackground(background, controller.signal);
            if (truthy(result.values.jobs)) {
              await this.waitForNews(threadId, config, run, result.values, jobs, limit);
              inbox.waiting = true;
              result = await this.runSteps(DRAIN, config, result, where);
              continue;
            }
            if (await this.end(threadId, run, DONE)) {
              this.done(result.values, config);
              break;
            }
            await this.stillHeld(threadId, run);
            inbox.waiting = true;
            const answered = result.version;
            result = await this.runSteps(DRAIN, config, result, where);
            if (result.version > answered) retryIn = 0;
            else {
              retryIn = Math.min(END_RETRY_MAX_SECONDS, retryIn * 2 || 0.05);
              await waitUnlessStopped(retryIn, controller.signal);
            }
          }
          if (result.pending) {
            limit.clear();
            await awaitBackground(background, controller.signal);
            await this.end(threadId, run, PAUSED, { step: result.next });
          }
          outcome = result.pending ? "paused" : "finished";
          log.info(`run.end thread=${threadId} run=${run.id} state=${outcome}`);
          return result;
        } catch (caught) {
          if (caught instanceof RunStopRequested) {
            outcome = STOPPED;
            await this.end(threadId, run, STOPPED, { step: where.step });
            throw caught;
          }
          if (caught instanceof RunLost) {
            outcome = "lost";
            log.error(`run.lost thread=${threadId} run=${run.id}: another run took the thread`);
            throw caught;
          }
          const timedOut = limit.expired && (caught instanceof RunLimitExpired || isCancelled(caught));
          if (!timedOut && isCancelled(caught)) {
            if (this.shuttingDown) {
              outcome = "handed_off";
              await this.handOff(threadId, run, where.step);
              throw caught;
            }
            outcome = STOPPED;
            await this.end(threadId, run, STOPPED, { step: where.step });
            throw caught;
          }
          const exc = timedOut ? new RunTimedOut(`the run took longer than ${this.maxRunSeconds} s`) : caught;
          const text = errorText(exc);
          const error = text ? `${errorName(exc)}: ${text}` : errorName(exc);
          await this.end(threadId, run, FAILED, { step: where.step, error: error.slice(0, 500) });
          log.error(
            `run.end thread=${threadId} run=${run.id} state=failed step=${where.step} error=${error.slice(0, 500)}`,
          );
          throw exc;
        } finally {
          limit.clear();
          this.active.delete(run.id);
          this.running.delete(run.id);
          jobs.stop(STOP_REASONS[outcome] ?? STOPPED_WITH_RUN);
          jobs.attach(null);
          jobs.endedAt = monotonic();
          if (
            (outcome === "finished" || outcome === "lost" || !jobs.finished.length) &&
            this.jobsByThread.get(threadId) === jobs
          ) {
            this.jobsByThread.delete(threadId);
          }
          await awaitBackground(background);
          write("custom", { type: "run_timing", kind: kindOf(input), outcome, ...profile.report() });
          this.sideWork?.leave();
        }
      },
    );
  }

  private done(values: Record<string, unknown>, config: RunConfig): void {
    if (!this.afterDone) return;
    try {
      this.afterDone(values, config);
    } catch (error) {
      log.error("starting the turn hooks failed", error);
    }
  }

  private async runSteps(input: Input, config: RunConfig, thread: ThreadState, where: Where): Promise<ThreadState> {
    const threadId = threadIdOf(config);
    const values = thread.values;
    let unsaved = false;
    const holder = where.run;
    const saver = new Saver(this.threads, threadId, thread.version, holder.id, holder.owner);
    const signal = scope().signal;
    const inbox = scope().inbox;
    const jobs = scope().jobs;
    const alreadyRead = thread.progress[INBOX_READ_KEY] as string[] | undefined;
    delete thread.progress[INBOX_READ_KEY];
    await this.dropFromInbox(threadId, holder, alreadyRead);
    let step: string;
    let answers: Record<string, unknown[]>;
    let progress: Record<string, unknown>;
    if (input instanceof Resume) {
      const pending = thread.pending;
      if (pending === null) throw new NothingToResume(`thread ${threadId} has no pending pause`);
      (pending.answers[pending.scope] ??= []).push(input.value);
      step = pending.step;
      answers = pending.answers;
      progress = pending.progress;
      unsaved = true;
    } else if (input === null) {
      if (thread.pending !== null) throw new NothingToContinue(`thread ${threadId} is waiting for an answer`);
      if (!thread.next || thread.next === END) return thread;
      step = thread.next;
      answers = thread.answers;
      progress = thread.progress;
    } else if (input === DRAIN) {
      step = this.inboxStep ?? this.startStep;
      answers = {};
      progress = {};
    } else {
      const unfinished = thread.next !== null && thread.next !== END ? thread.next : null;
      this.onNewTurn(values, unfinished, thread.progress, input as Record<string, unknown>);
      applyUpdate(values, input);
      step = this.startStep;
      answers = {};
      progress = {};
      unsaved = true;
    }
    let taken = 0;
    try {
      if (unsaved) {
        saver.save(values, step, progress, null, answers);
        await saver.flush();
        unsaved = false;
      }
      while (step !== END) {
        if (taken >= this.maxSteps) throw new StepLimitReached(`run stopped after ${taken} steps`);
        if (step === this.inboxStep) await saver.flush();
        await this.checkHold(threadId, where, saver);
        where.step = step;
        if (inbox) inbox.read = [];
        const current: StepRun = {
          name: step,
          answers,
          progress,
          asked: {},
          saveProgress: () => {
            if (!signal?.aborted) saver.saveProgress(current.name, current.progress);
          },
        };
        const started = performance.now();
        let update: Record<string, unknown> | null | undefined;
        try {
          const run = this.steps[step]!;
          const state = { ...values, remaining_steps: this.maxSteps - taken };
          update = await withScope({ step: current }, () => abortable(run(state, config), signal));
        } catch (error) {
          if (error instanceof Pause) {
            const pending: PendingPause = {
              step,
              scope: error.scope,
              value: error.value,
              answers,
              progress: current.progress,
            };
            saver.save(values, step, current.progress, pending);
            await saver.flush();
            return threadState({ values, pending, version: saver.version, next: step, progress: current.progress });
          }
          throw error;
        } finally {
          recordStep(step, (performance.now() - started) / 1000);
        }
        const read = inbox?.read ?? [];
        const handed = Boolean(jobs?.handed.length);
        const changed =
          changes(values, update ?? {}) || truthy(current.progress) || truthy(answers) || read.length > 0 || handed;
        answers = {};
        progress = {};
        applyUpdate(values, update ?? {});
        taken += 1;
        step = this.routes[step]!(values, config);
        if (changed) saver.save(values, step, read.length ? { [INBOX_READ_KEY]: read } : {});
        if (read.length || handed) {
          await saver.flush();
          jobs?.settle();
          await this.dropFromInbox(threadId, holder, read);
        }
      }
      await saver.flush();
      return threadState({ values, pending: null, version: saver.version, next: END });
    } catch (error) {
      jobs?.takeBack();
      try {
        if (unsaved) saver.save(values, step, progress, null, answers);
        await saver.flush();
      } catch (saveError) {
        log.error(`run thread=${threadId}: saving after a failure failed`, saveError);
      }
      saver.closed = true;
      throw error;
    }
  }

  /** Take saved messages out of the inbox. */
  private async dropFromInbox(threadId: string, run: RunInfo, keys: string[] | undefined): Promise<void> {
    if (!keys?.length || !this.threads.dropFromInbox) return;
    const waiting = await this.threads.dropFromInbox(threadId, keys, run.id, run.owner);
    const inbox = scope().inbox;
    if (waiting && inbox) inbox.waiting = true;
  }

  private forgetOldJobs(): void {
    const at = monotonic();
    for (const [threadId, jobs] of [...this.jobsByThread]) {
      if (jobs.endedAt !== null && jobs.stale(at)) this.jobsByThread.delete(threadId);
    }
  }

  private async waitForNews(
    threadId: string,
    config: RunConfig,
    run: RunInfo,
    values: Record<string, unknown>,
    jobs: Jobs,
    limit: RunLimit,
  ): Promise<void> {
    const listed = ((values.jobs as Record<string, unknown>[] | undefined) ?? []).map((j) => ({
      id: j.id as string,
      name: j.name as string,
    }));
    const ids = new Set(listed.map((j) => j.id));
    jobs.adopt(listed);
    const anyEnded = () => jobs.finished.some((f) => ids.has(f.id));
    if (!anyEnded()) write("custom", { type: "jobs_waiting", jobs: listed });
    let renewed = await this.renew(threadId, run, limit);
    let poll = WAIT_POLL_SECONDS;
    if (this.maxRunSeconds) poll = Math.min(poll, this.maxRunSeconds / 4);
    const signal = scope().signal;
    while (!anyEnded()) {
      await abortable(jobs.changed.wait(poll * 1000), signal);
      jobs.changed.clear();
      const [current, inbox] = await this.threads.watch(threadId);
      if (current === null || current.id !== run.id || current.owner !== run.owner) {
        throw new RunLost(`thread ${threadId} is now held by another run`);
      }
      if (current.stop) throw new RunStopRequested(`run ${current.id} was asked to stop`);
      if (inbox) break;
      if (this.maxRunSeconds && now() - renewed > this.maxRunSeconds / 2)
        renewed = await this.renew(threadId, run, limit);
    }
    const at = await this.renew(threadId, run, limit);
    const configurable = config.configurable ?? {};
    if ("run_started_at" in configurable) configurable.run_started_at = at;
  }

  private async renew(threadId: string, run: RunInfo, limit: RunLimit): Promise<number> {
    const at = now();
    if (!(await this.threads.renewRun(threadId, run.with({ startedAt: at })))) {
      throw new RunLost(`thread ${threadId} is now held by another run`);
    }
    run.startedAt = at;
    if (this.maxRunSeconds) limit.reschedule(this.maxRunSeconds);
    return at;
  }

  private async stillHeld(threadId: string, run: RunInfo): Promise<RunInfo> {
    const current = await this.threads.runOf(threadId);
    if (current === null || current.id !== run.id || current.owner !== run.owner) {
      throw new RunLost(`thread ${threadId} is now held by ${current ? current.owner : null}`);
    }
    return current;
  }

  private async checkHold(threadId: string, where: Where, saver: Saver): Promise<void> {
    const run = where.run;
    if (saver.stop) throw new RunStopRequested(`run ${run.id} was asked to stop`);
    if (saver.written > where.writesSeen) {
      where.writesSeen = saver.written;
      where.checked = monotonic();
    }
    const stale = monotonic() - where.checked >= HOLD_CHECK_SECONDS;
    if (!(saver.refused || stale)) return;
    where.checked = monotonic();
    const current = await this.stillHeld(threadId, run);
    if (current.stop) throw new RunStopRequested(`run ${run.id} was asked to stop`);
  }
}

/** For tests: replace the id generator `mergeMessages` uses. */
export function setMessageIds(make: () => string): () => string {
  const previous = uuid;
  uuid = make;
  return previous;
}

export type { Configurable, RunConfig };
