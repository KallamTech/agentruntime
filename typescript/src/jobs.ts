// Background jobs: tool calls that run while the agent carries on (SPEC §11.1). A job lives
// inside its run: a run that ends without it stops it, and the next run reports how it ended.

import {
  after,
  CancelledError,
  type Canceller,
  linkedController,
  scope,
  Signal,
  type StepRun,
  withScope,
  type Writer,
} from "./engine-context.js";
import type { EngineTool } from "./host.js";
import { log } from "./log.js";
import { errorText } from "./py.js";
import { isPause, pyFixed0, ToolStalled, watchProgress } from "./runtime.js";

export const STARTED =
  "Started as background job {id}. Its result will arrive as a message when it ends; " +
  "carry on meanwhile. Tell the user it is running. Don't call it again or wait for it.";

export const STOPPED_WITH_RUN =
  "It stopped before it finished, when the run it belonged to ended. Start it again if it is still needed.";

/** Why a run's jobs stop when the run ends without them, by how it ended. */
export const STOP_REASONS: Record<string, string> = {
  paused: "It stopped when the chat paused for the user's answer. Start it again if it is still needed.",
  stopped: "The user stopped it.",
};

const KEEP_SECONDS = 3600;

export interface Finished {
  id: string;
  name: string;
  content: unknown;
  errored: boolean;
  sources: Record<string, unknown>[];
  contentSeen: boolean;
}

function finished(
  id: string,
  name: string,
  content: unknown,
  errored: boolean,
  sources: Record<string, unknown>[] = [],
  contentSeen = false,
): Finished {
  return { id, name, content, errored, sources, contentSeen };
}

interface Running {
  name: string;
  controller: Canceller;
  task: Promise<void>;
}

class JobTimeout extends Error {
  constructor() {
    super("the job ran out of time");
    this.name = "TimeoutError";
  }
}

export interface JobOptions {
  seconds: number;
  stallSeconds: number | null;
  sources: () => Record<string, unknown>[];
  tainted: boolean;
}

/** The jobs of one thread in this process. */
export class Jobs {
  running = new Map<string, Running>();
  finished: Finished[] = [];
  /** Taken by the running step, whose result isn't saved yet. */
  handed: Finished[] = [];
  /** Set when a job ends or a message arrives here for the thread's run. */
  readonly changed = new Signal();
  endedAt: number | null = null;
  private writer: Writer | null = null;

  start(jobId: string, name: string, run: (signal: AbortSignal) => Promise<unknown>, options: JobOptions): void {
    const controller = linkedController();
    const step: StepRun = { name: "job", answers: {}, progress: {}, asked: {}, saveProgress: () => undefined };
    const task = withScope(
      {
        writer: (kind, payload) => this.forward(kind, payload),
        background: undefined,
        step,
        signal: controller.signal,
        progress: undefined,
        inJob: true,
      },
      () => this.runJob(jobId, name, run, options, controller, step),
    );
    this.running.set(jobId, { name, controller, task });
  }

  private async runJob(
    jobId: string,
    name: string,
    run: (signal: AbortSignal) => Promise<unknown>,
    options: JobOptions,
    controller: Canceller,
    step: StepRun,
  ): Promise<void> {
    let content: unknown;
    let errored = false;
    let timedOut = false;
    let cancelTimeout = () => {};
    const timeout = new Promise<never>((_, reject) => {
      cancelTimeout = after(options.seconds * 1000, () => {
        timedOut = true;
        const error = new JobTimeout();
        controller.abort(error);
        reject(error);
      });
    });
    try {
      content = await Promise.race([watchProgress(run, options.stallSeconds), timeout]);
    } catch (error) {
      if (!timedOut && controller.signal.aborted) return;
      errored = true;
      if (isPause(error)) content = "It needed to ask the user, which a background job cannot.";
      else if (error instanceof ToolStalled) {
        content = `It showed no progress for ${pyFixed0((options.stallSeconds ?? 0) / 60)} minutes and was stopped.`;
      } else if (timedOut) content = `It ran longer than ${pyFixed0(options.seconds / 60)} minutes and was stopped.`;
      else {
        log.error(`job ${jobId} (${name}) failed`, error);
        content = `Error executing ${name}: ${errorText(error)}`;
      }
    } finally {
      cancelTimeout();
    }
    this.finish(
      finished(
        jobId,
        name,
        content,
        errored,
        options.sources(),
        options.tainted || Boolean(step.progress.content_seen),
      ),
    );
  }

  private finish(done: Finished): void {
    if (!this.running.delete(done.id)) return;
    this.finished.push(done);
    this.changed.set();
    log.info(`job ${done.id} (${done.name}) ended errored=${done.errored}`);
  }

  private forward(kind: string, payload: unknown): void {
    if (kind !== "custom" || !payload || typeof payload !== "object") return;
    if ((payload as Record<string, unknown>).type !== "usage") return;
    this.writer?.(kind, payload);
  }

  /** Usage of jobs reaches `writer`, the stream of the run they belong to. */
  attach(writer: Writer | null): void {
    this.writer = writer;
  }

  /** Jobs the thread lists that this process doesn't hold stopped with their run. */
  adopt(listed: Record<string, unknown>[]): void {
    const known = new Set([...this.running.keys(), ...this.finished.map((f) => f.id)]);
    for (const job of listed) {
      const id = job.id as string;
      if (!known.has(id))
        this.finished.push(finished(id, (job.name as string | undefined) ?? "?", STOPPED_WITH_RUN, true));
    }
  }

  /** The ended jobs the thread lists; ended jobs it doesn't list are dropped. */
  take(listed: Record<string, unknown>[]): Finished[] {
    const ids = new Set(listed.map((job) => job.id));
    const mine = this.finished.filter((f) => ids.has(f.id));
    this.finished = [];
    this.handed = mine;
    this.changed.clear();
    return mine;
  }

  /** The step that took jobs is saved. */
  settle(): void {
    this.handed = [];
  }

  /** The step that took jobs wasn't saved: they wait to be taken again. */
  takeBack(): void {
    this.finished = [...this.handed, ...this.finished];
    this.handed = [];
  }

  /** Stop the job without reporting it; whether it was open here. */
  drop(jobId: string): boolean {
    const job = this.running.get(jobId);
    if (job) {
      this.running.delete(jobId);
      job.controller.abort(new CancelledError("job dropped"));
      return true;
    }
    const kept = this.finished.filter((f) => f.id !== jobId);
    const dropped = kept.length < this.finished.length;
    this.finished = kept;
    return dropped;
  }

  /** Stop the running jobs; each ends as failed with `reason`. */
  stop(reason: string): void {
    for (const [jobId, job] of [...this.running]) {
      job.controller.abort(new CancelledError("job stopped"));
      this.finish(finished(jobId, job.name, reason, true));
    }
  }

  /** Nothing runs, and the reasons kept for the next run are old. */
  stale(now: number): boolean {
    return (
      !this.running.size && (!this.finished.length || (this.endedAt !== null && now - this.endedAt > KEEP_SECONDS))
    );
  }
}

/** The jobs of the thread the current run works on. */
export function currentJobs(): Jobs | null {
  return scope().jobs ?? null;
}

/** The argument names a tool's schema declares. */
export function toolArgNames(tool: EngineTool): Set<string> {
  const schema = tool.schema as unknown as Record<string, unknown> | undefined;
  if (!schema) return new Set();
  const shape = (schema as { shape?: Record<string, unknown> }).shape;
  if (shape && typeof shape === "object") return new Set(Object.keys(shape));
  const properties = (schema as { properties?: Record<string, unknown> }).properties;
  if (properties && typeof properties === "object") return new Set(Object.keys(properties));
  return new Set();
}

/** This call runs as a background job: always, unless the tool takes a `background` argument. */
export function detached(background: ReadonlySet<string>, tool: EngineTool | undefined, args: unknown): boolean {
  if (!tool || !background.has(tool.name) || currentJobs() === null) return false;
  if (toolArgNames(tool).has("background")) {
    return !!args && typeof args === "object" && (args as Record<string, unknown>).background === true;
  }
  return true;
}

/** The thread's open jobs, with those its unfinished step started, less those it stopped. */
export function listedJobs(
  values: Record<string, unknown>,
  progress: Record<string, unknown> | null | undefined,
): Record<string, unknown>[] {
  const p = progress ?? {};
  const stopped = new Set((p.stopped_jobs as string[] | undefined) ?? []);
  return [
    ...((values.jobs as Record<string, unknown>[] | undefined) ?? []),
    ...((p.jobs as Record<string, unknown>[] | undefined) ?? []),
  ].filter((job) => !stopped.has(job.id as string));
}

/** The content of the result that hands `done` to the agent; `label` says what it did. */
export function deliveredMessage(done: Finished, label?: string | null): unknown {
  const head = [
    `[Background job ${done.id} (${done.name}) ${done.errored ? "failed" : "finished"}]`,
    label ? `The job: ${label}` : "",
    "The user can't see this result. Reply to them now with what they asked of this " +
      "job; don't point them to it. Use it as it is: search or read again only for what " +
      "it says is missing or what looks wrong.",
  ]
    .filter(Boolean)
    .join("\n");
  if (Array.isArray(done.content)) return [{ type: "text", text: head }, ...done.content];
  return `${head}\n\n${done.content as string}`;
}
