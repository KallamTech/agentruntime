// The plan module: propose, extend, complete and cancel plan steps (SPEC §19).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { approved } from "./confirm.js";
import type { Configurable } from "./context.js";
import { type Classifier, type EngineTool, PLAN_TOOLS, type PlanRow, type ToolRequest, ToolPolicy } from "./host.js";
import { log } from "./log.js";
import { currentAssistantMessageId } from "./message-ref.js";
import { ToolModule } from "./modules.js";
import { pyLen, pyRepr, pyRstrip, pySlice, pyStr, pyStrip } from "./py.js";
import { currentToolCallId, interrupt } from "./runtime.js";
import { emitEvent } from "./streaming.js";

export const PLAN_MODULE = "plan";
export const APPROVAL_PROMPT = "Approve this plan before I run it, or tell me what to change.";

export const PLAN_GUIDANCE =
  '### Managing the plan\n\n- ``propose_plan(steps, reasoning, requires_approval)`` declares the\n  plan and inserts the rail rows. The ``reasoning`` field appears in\n  the reasoning panel above the plan. Write it for the user, not\n  for yourself. ``requires_approval`` defaults to true so the user\n  sees the plan before any step runs; only pass false when the user\n  clearly already asked for exactly this plan and an approval banner\n  would just add friction. Plans of five or more steps always ask,\n  whatever you pass.\n- ``add_step(step_key, label)`` appends a single new pending row when\n  you discover mid-execution that more work is needed than you\n  originally proposed.\n- ``complete_step(step_id, notes)`` marks a row done. Write concrete\n  one-sentence notes; they render in the rail accordion under the\n  row, so the user can see what each step actually did without\n  expanding tool results.\n- ``cancel_step(step_id, reason)`` drops a row with a user-visible\n  reason. Use when the user changes direction, when a step turns out\n  to be impossible or unnecessary, or when you\'re replacing it with\n  a different approach.\n\n### Mid-execution course change\n\nIf the user pushes back during execution ("no, do X instead", "skip\nthat, focus on Y"), DO NOT silently abandon the plan. Acknowledge the\nchange in narration, ``cancel_step`` the obsolete rows with a clear\nreason, ``add_step`` (or ``propose_plan`` again with\n``requires_approval=true``) for the new direction, then continue. The\nrail will show the user exactly what you cancelled and why.';

export const PROPOSE_PLAN_DESCRIPTION =
  'Declare the plan for this turn.\n\nCall this BEFORE any other tools when the work needs three or\nmore distinct steps; a plan of fewer steps is refused. For an\nanswer that takes a few tool calls, skip ``propose_plan`` and\njust answer.\n\nArgs:\n    steps: Ordered list of ``{"step_key": str, "label": str}``\n        dicts. ``label`` is user-facing on the rail. ``step_key``\n        is a short snake_case identifier ("search_exhibits",\n        "draft_memo", "verify_citations").\n    reasoning: One short paragraph shown in the reasoning panel\n        explaining why this plan satisfies the request. The\n        user sees this above the plan, so write it for them,\n        not for your own notes.\n    requires_approval: Defaults to true; the user sees the\n        plan and approves / pushes back before any step runs.\n        Only set false for routine plans the user clearly\n        asked for and where seeing the plan up front would be\n        friction (e.g., they said "find X and summarise it"\n        and the plan is just {search, summarise}). When in\n        doubt, leave it true, since silently skipping HITL is the\n        worse failure. Plans of five or more steps always ask,\n        whatever you pass.\n\nReturns:\n    "approved" if the user accepted or no approval was needed.\n    "modified: <notes>" if the user wants changes. Read the\n    notes, then call ``cancel_step`` on rows that need to go,\n    ``add_step`` for new ones, and propose_plan again with the\n    revised shape (requires_approval=true).\n    "rejected" if the user declined outright. Stop and tell\n    them you\'ll wait for clarification.';
export const ADD_STEP_DESCRIPTION =
  'Append a new pending step to the plan.\n\nUse when you discover mid-execution that more work is needed\nthan the original plan covered. The new row appears at the end\nof the rail in pending state. Continue with the next pending\nstep after calling this.\n\nArgs:\n    step_key: Short snake_case identifier for the step.\n    label: User-facing label rendered on the rail. Concrete,\n        concise.\n\nReturns:\n    ``"added: <step_id>"``. Keep the id; you\'ll need it for\n    ``complete_step`` / ``cancel_step`` later.';
export const COMPLETE_STEP_DESCRIPTION =
  'Mark a plan step as completed.\n\nCall this exactly once when the work for a step is done. The\nnotes appear in the rail accordion under the row. Write a\nconcrete one-sentence summary of what you actually did so the\nuser can see the work without expanding tool results.\n\nArgs:\n    step_id: The id returned by ``propose_plan`` /\n        ``add_step`` for this step.\n    notes: One-sentence summary of the work done for this\n        step (will render under the row).\n\nReturns:\n    ``"completed"`` on success, or an error string.';
export const CANCEL_STEP_DESCRIPTION =
  'Cancel a pending or running plan step.\n\nUse when the user changes direction, when investigation reveals\na step won\'t work, or when you\'re replacing a step with a\ndifferent one. The reason appears on the rail so the user\nunderstands why the row was dropped. Be concrete.\n\nArgs:\n    step_id: The id of the step to cancel.\n    reason: Short user-facing reason ("user asked to skip\n        exhibit review", "summaries unavailable, using\n        per-page reads instead").\n\nReturns:\n    ``"cancelled"`` on success, or an error string.';

const STATUS_MARKERS: Record<string, string> = {
  completed: "[done]",
  running: "[in progress]",
  cancelled: "[cancelled]",
  failed: "[failed]",
};

type Row = Record<string, unknown>;

const isObject = (value: unknown): value is Row => !!value && typeof value === "object" && !Array.isArray(value);

function rows(plan: unknown): Row[] {
  return Array.isArray(plan) ? plan.filter(isObject) : [];
}

function label(row: Row): string {
  let text = pyStrip(String(row.label || row.step_key || ""));
  if (pyLen(text) > 120) text = pyRstrip(pySlice(text, 0, 120)) + "…";
  return text || "(unnamed step)";
}

function marker(row: Row): string {
  return STATUS_MARKERS[String(row.status || "pending").toLowerCase()] ?? "[pending]";
}

/** The plan for the trailing note; empty without rows. */
export function formatPlanBlock(plan: unknown, options: { withStatus?: boolean } = {}): string {
  const withStatus = options.withStatus ?? true;
  const planRows = rows(plan);
  if (!planRows.length) return "";
  const lines = planRows.map((row) => {
    const stepId = row.id || "";
    const mark = withStatus ? `${marker(row)} ` : "";
    return stepId ? `- ${mark}(${pyStr(stepId)}) ${label(row)}` : `- ${mark}${label(row)}`;
  });
  const progress = withStatus
    ? ""
    : " Which steps are done is in the ``<plan_status>`` note at the\nend of the conversation.";
  return `

## Current plan

${lines.join("\n")}

Use the step ids above when calling \`\`complete_step\`\` or
\`\`cancel_step\`\`. Work the pending rows in order unless something has
changed. Before the final answer every row is either completed or
cancelled with a reason, and the answer covers what each completed
step found: a step left out is a missing finding, not a skipped
line.${progress}`;
}

function planCreated(created: PlanRow[]): void {
  emitEvent({
    type: "plan_created",
    steps: created.map((row) => ({
      id: row.id,
      step_key: row.step_key,
      label: row.label,
      index: row.step_index,
      stepType: "plan",
    })),
  });
}

function answer(response: unknown): [boolean, string] {
  if (typeof response === "string") return [false, pyStrip(response)];
  if (!isObject(response)) return [false, ""];
  return [Boolean(response.accepted), pyStrip(pyStr(response.notes || ""))];
}

/** The plan tools over the host's run store; offered outside fast effort. */
export function planModule(
  options: { minSteps?: number; approvalFrom?: number; classifier?: Classifier | null } = {},
): ToolModule {
  const minSteps = options.minSteps ?? 3;
  const approvalFrom = options.approvalFrom ?? 5;
  const ownClassifier = options.classifier ?? null;

  const build = (request: ToolRequest): EngineTool[] => {
    const configurable: Configurable = request.configurable;
    const host = request.host!;
    const runs = host.runs;
    const runId = String(configurable.run_id ?? "");

    const resolve = async (stepId: string): Promise<[string | null, string]> => {
      let planRows: Row[] = [];
      try {
        planRows = rows(await runs.loadPlan(runId));
      } catch (error) {
        log.error("plan: loading the plan failed", error);
      }
      for (const row of planRows) if (String(row.id) === String(stepId)) return [String(row.id), ""];
      for (const row of [...planRows].reverse()) if (row.step_key === stepId) return [String(row.id), ""];
      const listed = planRows.map((row) => `${pyStr(row.id)} (${pyStr(row.step_key)})`).join(", ") || "none";
      return [null, `error: no plan step ${pyRepr(stepId)} in this run. Plan step ids: ${listed}`];
    };

    const proposePlan = async (input: { steps: unknown[]; reasoning: string; requires_approval?: boolean }) => {
      const steps = input.steps ?? [];
      if (steps.filter(isObject).length < minSteps) {
        return `Not planned: a plan is for ${minSteps} or more steps. Do the work and answer without one.`;
      }
      const clean = steps.filter(isObject).map((s) => ({
        step_key: pyStrip(pyStr(s.step_key || "step")) || "step",
        label: pyStrip(pyStr(s.label || "")) || "Step",
      }));
      const reasoning = input.reasoning;
      const messageId = currentAssistantMessageId(configurable);
      if (messageId && reasoning) {
        try {
          await runs.setMessageReasoning!(messageId, reasoning);
        } catch (error) {
          log.error("propose_plan: saving the reasoning failed", error);
        }
      }
      if ((input.requires_approval ?? true) || clean.length >= approvalFrom) {
        const payload = {
          type: "plan_confirmation",
          title: "Approve plan",
          prompt: APPROVAL_PROMPT,
          tool_call_id: currentToolCallId(),
          plan: clean.map((s, i) => ({ step_key: s.step_key, label: s.label, index: i })),
          planSummary: clean.map((s, i) => `${i + 1}. ${s.label}`).join("\n"),
          inputRequest: {
            type: "plan_confirmation",
            field: "notes",
            prompt: APPROVAL_PROMPT,
            confirmLabel: "Approve",
            modifyLabel: "Modify",
            modifyPlaceholder: "What should I change?",
          },
        };
        const [answered, notes] = answer(interrupt(payload));
        let accepted = answered;
        const judge = ownClassifier ?? host.classifier;
        if (!accepted && notes && judge) accepted = await approved(judge, APPROVAL_PROMPT, notes);
        if (!accepted) return notes ? `modified: ${notes}` : "rejected";
      }
      if (messageId && reasoning) emitEvent({ type: "reasoning", content: reasoning, messageId });
      let created: PlanRow[];
      try {
        created = await runs.createPlan!(runId, messageId, clean);
      } catch (error) {
        log.error("propose_plan: creating the plan failed", error);
        return "error: could not persist plan; try again";
      }
      planCreated(created);
      const ids = created
        .filter((row) => row.id)
        .map((row) => pyStr(row.id))
        .join(", ");
      return ids ? `approved (step_ids: ${ids})` : "approved";
    };

    const addStep = async ({ step_key, label: text }: { step_key: string; label: string }) => {
      const key = pyStrip(step_key || "step") || "step";
      const name = pyStrip(text || "") || "Step";
      let row: PlanRow;
      try {
        row = await runs.addStep!(runId, key, name);
      } catch (error) {
        log.error("add_step: adding the step failed", error);
        return "error: could not add step";
      }
      planCreated([row]);
      return `added: ${pyStr(row.id)}`;
    };

    const finish = async (stepId: string, status: string, text: string, failure: string) => {
      if (!stepId) return "error: step_id is required";
      const [found, problem] = await resolve(stepId);
      if (found === null) return problem;
      try {
        await runs.setStep!(found, status, pyStrip(text || ""));
      } catch (error) {
        log.error(`plan: setting step ${found} to ${status} failed`, error);
        return failure;
      }
      emitEvent({ type: "step_end", stepId: found, stepType: "plan", status });
      return status;
    };

    return [
      tool(proposePlan, {
        name: "propose_plan",
        description: PROPOSE_PLAN_DESCRIPTION,
        schema: z.object({
          steps: z.array(z.record(z.string(), z.any())),
          reasoning: z.string(),
          requires_approval: z.boolean().optional(),
        }),
      }),
      tool(addStep, {
        name: "add_step",
        description: ADD_STEP_DESCRIPTION,
        schema: z.object({ step_key: z.string(), label: z.string() }),
      }),
      tool(
        ({ step_id, notes }: { step_id: string; notes: string }) =>
          finish(step_id, "completed", notes, "error: could not mark complete"),
        {
          name: "complete_step",
          description: COMPLETE_STEP_DESCRIPTION,
          schema: z.object({ step_id: z.string(), notes: z.string() }),
        },
      ),
      tool(
        ({ step_id, reason }: { step_id: string; reason: string }) =>
          finish(step_id, "cancelled", reason, "error: could not cancel"),
        {
          name: "cancel_step",
          description: CANCEL_STEP_DESCRIPTION,
          schema: z.object({ step_id: z.string(), reason: z.string() }),
        },
      ),
    ] as unknown as EngineTool[];
  };

  return new ToolModule({
    name: PLAN_MODULE,
    build,
    policy: new ToolPolicy({
      pausing: ["propose_plan"],
      untracked: PLAN_TOOLS,
      plan: PLAN_TOOLS,
      reasoningOwners: ["propose_plan"],
    }),
    when: (request) => request.effort !== "fast" && typeof request.host?.runs.createPlan === "function",
  });
}

export const PLAN = planModule();
