// Side work on a model the turns share (SPEC §22): titles, digests and turn hooks wait until no
// run is going, run one at a time, and give way when a run starts.

import { CancelledError, type Writer } from "./engine-context.js";
import { log } from "./log.js";

/** The reason a side job or a background job's model call was stopped: a turn needs the model. */
export class Preempted extends CancelledError {
  constructor() {
    super("preempted by a turn");
    this.name = "Preempted";
  }
}

export interface SideJob {
  /** What it is, for logs: `title`, `result_digest` or a hook's name. */
  name: string;
  threadId: string;
  /** Dropped when a later turn of its thread starts before it has finished (follow-ups). */
  dropWhenSuperseded?: boolean;
  run: (signal: AbortSignal) => Promise<unknown>;
  /** Where what it streams goes (its `usage` events to `EngineHost.on_usage`). */
  writer?: Writer | null;
}

interface Queued extends SideJob {
  /** A later turn of its thread has started. */
  superseded: boolean;
}

/** Runs side jobs one at a time while no run is going; a run starting stops the one running and puts it back. */
export class SideWork {
  private readonly queue: Queued[] = [];
  private current: { job: Queued; controller: AbortController } | null = null;
  private runs = 0;
  private idle: (() => void)[] = [];

  /**
   * `spawn(job)` starts one job outside any run and resolves when it ends: the runtime's
   * `detach`, so `settled()` and `shutdown()` cover it.
   */
  constructor(
    private readonly spawn: (
      job: () => Promise<void>,
      controller: AbortController,
      writer: Writer | null,
    ) => Promise<void>,
  ) {}

  get pending(): number {
    return this.queue.length + (this.current ? 1 : 0);
  }

  /**
   * A run starts on `threadId`: side work waits, and the job running now stops and goes back to
   * the queue. `turn: false` (a prewarm) holds side work without counting a new turn.
   */
  enter(threadId: string, options: { turn?: boolean } = {}): void {
    this.runs += 1;
    if (options.turn !== false) {
      for (const job of [...this.queue, ...(this.current ? [this.current.job] : [])]) {
        if (job.threadId === threadId) job.superseded = true;
      }
    }
    if (this.current) this.current.controller.abort(new Preempted());
  }

  leave(): void {
    this.runs = Math.max(0, this.runs - 1);
    this.pump();
  }

  add(job: SideJob): void {
    this.queue.push({ ...job, superseded: false });
    this.pump();
  }

  /** Resolves when nothing is queued or running. */
  drained(): Promise<void> {
    if (!this.pending) return Promise.resolve();
    return new Promise((resolve) => this.idle.push(resolve));
  }

  /** Forget what is queued and stop what runs. */
  cancel(reason: unknown): void {
    this.queue.length = 0;
    this.current?.controller.abort(reason);
  }

  private superseded(job: Queued): boolean {
    return Boolean(job.dropWhenSuperseded) && job.superseded;
  }

  private pump(): void {
    if (this.current || this.runs > 0) return;
    let job = this.queue.shift();
    while (job && this.superseded(job)) {
      log.info(`side work: dropped ${job.name} for thread ${job.threadId}, a later turn started`);
      job = this.queue.shift();
    }
    if (!job) {
      const waiting = this.idle;
      this.idle = [];
      for (const resolve of waiting) resolve();
      return;
    }
    const controller = new AbortController();
    const running = { job, controller };
    this.current = running;
    void this.spawn(
      async () => {
        await job.run(controller.signal);
      },
      controller,
      job.writer ?? null,
    ).finally(() => {
      this.current = null;
      if (controller.signal.reason instanceof Preempted && !this.superseded(job)) {
        log.info(`side work: ${job.name} for thread ${job.threadId} gave way to a turn; it runs again later`);
        this.queue.unshift(job);
      }
      this.pump();
    });
  }
}

/**
 * Model calls of background jobs give way to the turn's own calls (SPEC §22): a job's call waits
 * while a foreground call runs, and one in flight when a foreground call starts is stopped and
 * made again after.
 */
export class ModelGate {
  private foreground = 0;
  private readonly background = new Set<AbortController>();
  private waiters: (() => void)[] = [];

  async asForeground<T>(call: () => Promise<T>): Promise<T> {
    this.foreground += 1;
    for (const controller of this.background) controller.abort(new Preempted());
    try {
      return await call();
    } finally {
      this.foreground -= 1;
      if (!this.foreground) {
        const waiting = this.waiters;
        this.waiters = [];
        for (const resolve of waiting) resolve();
      }
    }
  }

  /** `call(signal)` once no foreground call runs; again from the start each time one interrupts it. */
  async asBackground<T>(call: (signal: AbortSignal) => Promise<T>, parent?: AbortSignal): Promise<T> {
    for (;;) {
      while (this.foreground) {
        await new Promise<void>((resolve) => this.waiters.push(resolve));
        parent?.throwIfAborted();
      }
      const controller = new AbortController();
      const signal = parent ? AbortSignal.any([parent, controller.signal]) : controller.signal;
      this.background.add(controller);
      try {
        return await call(signal);
      } catch (error) {
        if (!(controller.signal.reason instanceof Preempted) || parent?.aborted) throw error;
      } finally {
        this.background.delete(controller);
      }
    }
  }
}
