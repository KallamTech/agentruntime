// The engine's output contract: custom stream events and pause payloads (SPEC §9).

export interface ToolStatus {
  type: "tool_status";
  text: string;
  stepId?: string;
  messageId?: string;
}

export interface StepStart {
  type: "step_start";
  stepId: string;
  stepType: "tool";
  stepKey: string;
  index: number;
  label?: string;
  parentStepId?: string;
  messageId?: string;
}

export interface StepEnd {
  type: "step_end";
  stepId: string;
  stepType: "tool";
  status: "completed" | "failed";
  messageId?: string;
}

export interface Reasoning {
  type: "reasoning";
  content: string;
  messageId: string;
  stepId?: string;
}

export interface ModelStart {
  type: "model_start";
  phase: "question" | "message" | "results" | "user_answer" | "job" | "delivery" | "wrap_up";
  messageId?: string;
}

export interface Thinking {
  type: "thinking";
  delta: string;
  messageId?: string;
}

export interface Usage {
  type: "usage";
  task: string;
  model: string;
  input_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  reasoning_tokens: number;
  messageId?: string;
}

export interface ModelCall {
  type: "model_call";
  model: string;
  input_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  reasoning_tokens: number;
}

export interface NumberVerify {
  type: "number_verify";
  unverified: string[];
  total: number;
}

export interface ContextWindow {
  type: "context_window";
  [key: string]: unknown;
}

export interface RunTiming {
  type: "run_timing";
  kind: "turn" | "resume" | "continue";
  outcome: "finished" | "paused" | "error" | "stopped" | "failed" | "lost" | "handed_off";
  [key: string]: unknown;
}

export interface UserMessageDelivered {
  type: "user_message_delivered";
  runId: unknown;
  delivered: { interruptId: unknown; chatMessageId: unknown }[];
}

export interface JobsWaiting {
  type: "jobs_waiting";
  jobs: { id: string; name?: string }[];
  messageId?: string;
}

export interface JobDelivered {
  type: "job_delivered";
  runId: unknown;
  jobs: { id: string; ok: boolean }[];
  messageId?: string;
}

export interface Deliveries {
  type: "delivered";
  runId: unknown;
  deliveries: { id: unknown; name: string }[];
}

export interface LiveProgress {
  type: "live_progress";
  current: number;
  total: number;
  text: string;
  canCancel: boolean;
}

/** The conversation's title, from the first turns (`titles.ts`). */
export interface Title {
  type: "title";
  title: string;
  messageId?: string;
}

export interface EffortRouted {
  type: "effort_routed";
  requested: string;
  effort: string;
  messageId?: string;
}

export interface Escalation {
  type: "escalation";
  reason: string;
  messageId?: string;
}

/** A model call failed in transit before any text streamed; it is tried again in `seconds` (SPEC §4). */
export interface ModelRetry {
  type: "model_retry";
  /** The attempt that failed, from 1. */
  attempt: number;
  attempts: number;
  seconds: number;
  error: string;
  messageId?: string;
}

export interface BudgetReached {
  type: "budget_reached";
  spent_usd: number;
  max_usd: number;
  messageId?: string;
}

export interface PlanCreated {
  type: "plan_created";
  steps: { id: string; step_key: string; label: string; index: number; stepType: string }[];
  messageId?: string;
}

export interface LiveProgressDone {
  type: "live_progress_done";
}

export type EngineEvent =
  | ToolStatus
  | StepStart
  | StepEnd
  | Reasoning
  | ModelStart
  | Thinking
  | Usage
  | ModelCall
  | NumberVerify
  | ContextWindow
  | RunTiming
  | UserMessageDelivered
  | JobsWaiting
  | JobDelivered
  | Deliveries
  | LiveProgress
  | LiveProgressDone
  | Title
  | EffortRouted
  | Escalation
  | BudgetReached
  | ModelRetry
  | PlanCreated;

export interface EventShape {
  required: readonly string[];
  optional: readonly string[];
}

/** Each event's keys, for `conforms`. */
export const EVENT_TYPES: Record<string, EventShape> = {
  tool_status: { required: ["type", "text"], optional: ["stepId", "messageId"] },
  step_start: {
    required: ["type", "stepId", "stepType", "stepKey", "index"],
    optional: ["label", "parentStepId", "messageId"],
  },
  step_end: { required: ["type", "stepId", "stepType", "status"], optional: ["messageId"] },
  reasoning: { required: ["type", "content", "messageId"], optional: ["stepId"] },
  model_start: { required: ["type", "phase"], optional: ["messageId"] },
  thinking: { required: ["type", "delta"], optional: ["messageId"] },
  usage: {
    required: ["type", "task", "model", "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens"],
    optional: ["messageId"],
  },
  number_verify: { required: ["type", "unverified", "total"], optional: [] },
  context_window: {
    required: [
      "type",
      "call",
      "model",
      "estimated_tokens",
      "messages",
      "parts",
      "media_blocks",
      "trimmed_saved",
      "largest_tool_results",
      "largest_tool_schemas",
      "provider",
      "duration_ms",
      "first_token_ms",
    ],
    optional: ["idle_seconds", "evicted"],
  },
  model_call: {
    required: ["type", "model", "input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens"],
    optional: [],
  },
  run_timing: {
    required: [
      "type",
      "kind",
      "outcome",
      "wall_ms",
      "model_ms",
      "tool_ms",
      "host_ms",
      "engine_ms",
      "checkpoint_ms",
      "unattributed_ms",
      "model_calls",
      "tools",
      "steps",
      "segments",
    ],
    optional: [],
  },
  user_message_delivered: { required: ["type", "runId", "delivered"], optional: [] },
  jobs_waiting: { required: ["type", "jobs"], optional: ["messageId"] },
  job_delivered: { required: ["type", "runId", "jobs"], optional: ["messageId"] },
  delivered: { required: ["type", "runId", "deliveries"], optional: [] },
  live_progress: { required: ["type", "current", "total", "text", "canCancel"], optional: [] },
  live_progress_done: { required: ["type"], optional: [] },
  title: { required: ["type", "title"], optional: ["messageId"] },
  effort_routed: { required: ["type", "requested", "effort"], optional: ["messageId"] },
  escalation: { required: ["type", "reason"], optional: ["messageId"] },
  budget_reached: { required: ["type", "spent_usd", "max_usd"], optional: ["messageId"] },
  model_retry: { required: ["type", "attempt", "attempts", "seconds", "error"], optional: ["messageId"] },
  plan_created: { required: ["type", "steps"], optional: ["messageId"] },
};

export interface InputRequestSpec {
  type: "text" | "confirm" | "approve_action";
  field: string;
  prompt?: string;
  confirmLabel?: string;
  modifyLabel?: string;
  modifyPlaceholder?: string;
  defaultText?: string;
}

/** The value of every pause the engine raises (`ask_user`, the enhancer, the guard). */
export interface InputRequest {
  type: "input_request";
  title?: string;
  prompt: string;
  tool_call_id?: string;
  inputRequest?: InputRequestSpec;
}

/** Problems with `event` against `shape` (keys only); empty when it fits. */
export function conforms(event: Record<string, unknown>, shape: EventShape): string[] {
  const keys = new Set(Object.keys(event));
  const missing = shape.required.filter((k) => !keys.has(k)).sort();
  const known = new Set([...shape.required, ...shape.optional]);
  const unknown = [...keys].filter((k) => !known.has(k)).sort();
  return [...missing.map((k) => `missing ${k}`), ...unknown.map((k) => `unknown ${k}`)];
}
