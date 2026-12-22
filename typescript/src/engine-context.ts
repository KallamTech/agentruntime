import { AsyncLocalStorage } from "node:async_hooks";

import type { RunSpend } from "./budget.js";
import type { Jobs } from "./jobs.js";
import type { TurnProfile } from "./profiling.js";
import type { ModelGate, SideWork } from "./side-work.js";

export type Writer = (kind: string, payload: unknown) => void;

export interface StepRun {
  name: string;
  answers: Record<string, unknown[]>;
  progress: Record<string, unknown>;
  saveProgress: () => void;
  asked: Record<string, number>;
}

export interface InboxHint {
  waiting: boolean;
  owner?: string;
  /** Keys of the entries the running step read and that are still in the inbox. */
  read?: string[];
}

/** What Python keeps in context variables: one immutable record per async scope. */
export interface EngineScope {
  step?: StepRun;
  scope?: string;
  writer?: Writer;
  background?: Set<Promise<unknown>>;
  inbox?: InboxHint;
  runLocal?: Map<unknown, unknown>;
  progress?: { at: number };
  jobs?: Jobs;
  profile?: TurnProfile;
  signal?: AbortSignal;
  /** With a shared model (SPEC §22): where side work queues, and the gate jobs' model calls pass. */
  sideWork?: SideWork;
  gate?: ModelGate;
  /** Inside a background job: its model calls give way to the turn's. */
  inJob?: boolean;
  /** Route ahead: the model call's reply waits for this; false means the router changed the effort. */
  routeHold?: Promise<boolean>;
  /** The budget the run spends from: its own, or the run that started it (SPEC §7). */
  spend?: RunSpend;
  /** Throws `RunStopRequested` when the run was asked to stop, wherever that was asked. */
  stopCheck?: () => Promise<void>;
}

const storage = new AsyncLocalStorage<EngineScope>();
const EMPTY: EngineScope = {};

export function scope(): EngineScope {
  return storage.getStore() ?? EMPTY;
}

/** Run `fn` with `patch` over the current scope; keys set to undefined are cleared. */
export function withScope<T>(patch: EngineScope, fn: () => T): T {
  return storage.run({ ...scope(), ...patch }, fn);
}

export class CancelledError extends Error {
  constructor(message = "cancelled") {
    super(message);
    this.name = "CancelledError";
  }
}

export function isCancelled(error: unknown): boolean {
  return error instanceof CancelledError || (error instanceof Error && error.name === "AbortError");
}

/** The reason `signal` was aborted, as an Error. */
export function abortReason(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  if (reason instanceof Error) return reason;
  return new CancelledError(reason === undefined ? "cancelled" : String(reason));
}

/** `promise`, or the abort reason as soon as `signal` aborts. */
export function abortable<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    promise.catch(() => undefined);
    return Promise.reject(abortReason(signal));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(abortReason(signal));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(error instanceof Error ? error : new Error(String(error)));
      },
    );
  });
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(abortReason(signal));
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortReason(signal!));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

const LONGEST_TIMEOUT_MS = 2 ** 31 - 1;

/** Runs `fn` after `ms`, however long, as `setTimeout` can't; the result cancels it. */
export function after(ms: number, fn: () => void): () => void {
  let timer: ReturnType<typeof setTimeout>;
  const wait = (left: number) => {
    const now = Math.min(left, LONGEST_TIMEOUT_MS);
    timer = setTimeout(() => (left > now ? wait(left - now) : fn()), now);
  };
  wait(ms);
  return () => clearTimeout(timer);
}

/** One turn of the event loop, like `asyncio.sleep(0)`. */
export function yieldNow(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

export interface Canceller {
  readonly signal: AbortSignal;
  abort(reason?: unknown): void;
}

/** A signal aborted by `abort()` or when any of `parents` aborts. */
export function linkedController(...parents: (AbortSignal | undefined)[]): Canceller {
  const own = new AbortController();
  const linked = parents.filter((p): p is AbortSignal => !!p);
  const signal = linked.length ? AbortSignal.any([own.signal, ...linked]) : own.signal;
  return { signal, abort: (reason?: unknown) => own.abort(reason) };
}

/** `asyncio.Event`. */
export class Signal {
  private flag = false;
  private waiters: (() => void)[] = [];

  isSet(): boolean {
    return this.flag;
  }

  set(): void {
    this.flag = true;
    const waiters = this.waiters;
    this.waiters = [];
    for (const wake of waiters) wake();
  }

  clear(): void {
    this.flag = false;
  }

  /** Resolves once set; with `ms`, also after that long (true when set). */
  wait(ms?: number): Promise<boolean> {
    if (this.flag) return Promise.resolve(true);
    return new Promise((resolve) => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      const wake = () => {
        clearTimeout(timer);
        resolve(true);
      };
      this.waiters.push(wake);
      if (ms !== undefined) {
        timer = setTimeout(() => {
          this.waiters = this.waiters.filter((w) => w !== wake);
          resolve(false);
        }, ms);
      }
    });
  }
}
