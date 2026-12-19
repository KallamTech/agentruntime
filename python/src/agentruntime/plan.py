"""The plan module: propose, extend, complete and cancel plan steps (SPEC §19)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from agentruntime.confirm import approved
from agentruntime.host import PLAN_TOOLS, Classifier, ToolPolicy
from agentruntime.message_ref import current_assistant_message_id
from agentruntime.modules import ToolModule
from agentruntime.runtime import current_tool_call_id, interrupt
from agentruntime.streaming import emit_event

log = logging.getLogger(__name__)

PLAN_MODULE = "plan"
APPROVAL_PROMPT = "Approve this plan before I run it, or tell me what to change."

PLAN_GUIDANCE = '### Managing the plan\n\n- ``propose_plan(steps, reasoning, requires_approval)`` declares the\n  plan and inserts the rail rows. The ``reasoning`` field appears in\n  the reasoning panel above the plan. Write it for the user, not\n  for yourself. ``requires_approval`` defaults to true so the user\n  sees the plan before any step runs; only pass false when the user\n  clearly already asked for exactly this plan and an approval banner\n  would just add friction. Plans of five or more steps always ask,\n  whatever you pass.\n- ``add_step(step_key, label)`` appends a single new pending row when\n  you discover mid-execution that more work is needed than you\n  originally proposed.\n- ``complete_step(step_id, notes)`` marks a row done. Write concrete\n  one-sentence notes; they render in the rail accordion under the\n  row, so the user can see what each step actually did without\n  expanding tool results.\n- ``cancel_step(step_id, reason)`` drops a row with a user-visible\n  reason. Use when the user changes direction, when a step turns out\n  to be impossible or unnecessary, or when you\'re replacing it with\n  a different approach.\n\n### Mid-execution course change\n\nIf the user pushes back during execution ("no, do X instead", "skip\nthat, focus on Y"), DO NOT silently abandon the plan. Acknowledge the\nchange in narration, ``cancel_step`` the obsolete rows with a clear\nreason, ``add_step`` (or ``propose_plan`` again with\n``requires_approval=true``) for the new direction, then continue. The\nrail will show the user exactly what you cancelled and why.'

PROPOSE_PLAN_DESCRIPTION = 'Declare the plan for this turn.\n\nCall this BEFORE any other tools when the work needs three or\nmore distinct steps; a plan of fewer steps is refused. For an\nanswer that takes a few tool calls, skip ``propose_plan`` and\njust answer.\n\nArgs:\n    steps: Ordered list of ``{"step_key": str, "label": str}``\n        dicts. ``label`` is user-facing on the rail. ``step_key``\n        is a short snake_case identifier ("search_exhibits",\n        "draft_memo", "verify_citations").\n    reasoning: One short paragraph shown in the reasoning panel\n        explaining why this plan satisfies the request. The\n        user sees this above the plan, so write it for them,\n        not for your own notes.\n    requires_approval: Defaults to true; the user sees the\n        plan and approves / pushes back before any step runs.\n        Only set false for routine plans the user clearly\n        asked for and where seeing the plan up front would be\n        friction (e.g., they said "find X and summarise it"\n        and the plan is just {search, summarise}). When in\n        doubt, leave it true, since silently skipping HITL is the\n        worse failure. Plans of five or more steps always ask,\n        whatever you pass.\n\nReturns:\n    "approved" if the user accepted or no approval was needed.\n    "modified: <notes>" if the user wants changes. Read the\n    notes, then call ``cancel_step`` on rows that need to go,\n    ``add_step`` for new ones, and propose_plan again with the\n    revised shape (requires_approval=true).\n    "rejected" if the user declined outright. Stop and tell\n    them you\'ll wait for clarification.'
ADD_STEP_DESCRIPTION = 'Append a new pending step to the plan.\n\nUse when you discover mid-execution that more work is needed\nthan the original plan covered. The new row appears at the end\nof the rail in pending state. Continue with the next pending\nstep after calling this.\n\nArgs:\n    step_key: Short snake_case identifier for the step.\n    label: User-facing label rendered on the rail. Concrete,\n        concise.\n\nReturns:\n    ``"added: <step_id>"``. Keep the id; you\'ll need it for\n    ``complete_step`` / ``cancel_step`` later.'
COMPLETE_STEP_DESCRIPTION = 'Mark a plan step as completed.\n\nCall this exactly once when the work for a step is done. The\nnotes appear in the rail accordion under the row. Write a\nconcrete one-sentence summary of what you actually did so the\nuser can see the work without expanding tool results.\n\nArgs:\n    step_id: The id returned by ``propose_plan`` /\n        ``add_step`` for this step.\n    notes: One-sentence summary of the work done for this\n        step (will render under the row).\n\nReturns:\n    ``"completed"`` on success, or an error string.'
CANCEL_STEP_DESCRIPTION = 'Cancel a pending or running plan step.\n\nUse when the user changes direction, when investigation reveals\na step won\'t work, or when you\'re replacing a step with a\ndifferent one. The reason appears on the rail so the user\nunderstands why the row was dropped. Be concrete.\n\nArgs:\n    step_id: The id of the step to cancel.\n    reason: Short user-facing reason ("user asked to skip\n        exhibit review", "summaries unavailable, using\n        per-page reads instead").\n\nReturns:\n    ``"cancelled"`` on success, or an error string.'

_STATUS_MARKERS = {
    "completed": "[done]",
    "running": "[in progress]",
    "cancelled": "[cancelled]",
    "failed": "[failed]",
}


def _rows(plan) -> list[dict]:
    return [row for row in (plan or []) if isinstance(row, dict)]


def _label(row: dict) -> str:
    label = (row.get("label") or row.get("step_key") or "").strip()
    if len(label) > 120:
        label = label[:120].rstrip() + "…"
    return label or "(unnamed step)"


def _marker(row: dict) -> str:
    return _STATUS_MARKERS.get((row.get("status") or "pending").lower(), "[pending]")


def format_plan_block(plan, *, with_status: bool = True) -> str:
    """The plan for the trailing note; empty without rows."""
    rows = _rows(plan)
    if not rows:
        return ""
    lines: list[str] = []
    for row in rows:
        step_id = row.get("id") or ""
        marker = f"{_marker(row)} " if with_status else ""
        lines.append(
            f"- {marker}({step_id}) {_label(row)}" if step_id else f"- {marker}{_label(row)}"
        )
    plan_listing = "\n".join(lines)
    progress = (
        ""
        if with_status
        else " Which steps are done is in the ``<plan_status>`` note at the\nend of the conversation."
    )
    return f"""

## Current plan

{plan_listing}

Use the step ids above when calling ``complete_step`` or
``cancel_step``. Work the pending rows in order unless something has
changed. Before the final answer every row is either completed or
cancelled with a reason, and the answer covers what each completed
step found: a step left out is a missing finding, not a skipped
line.{progress}"""


class _ProposePlan(BaseModel):
    steps: list[dict]
    reasoning: str
    requires_approval: bool = True


class _AddStep(BaseModel):
    step_key: str
    label: str


class _CompleteStep(BaseModel):
    step_id: str
    notes: str


class _CancelStep(BaseModel):
    step_id: str
    reason: str


def _plan_created(rows: list[dict]) -> None:
    emit_event(
        {
            "type": "plan_created",
            "steps": [
                {
                    "id": row["id"],
                    "step_key": row["step_key"],
                    "label": row["label"],
                    "index": row["step_index"],
                    "stepType": "plan",
                }
                for row in rows
            ],
        }
    )


def _answer(response: Any) -> tuple[bool, str]:
    if isinstance(response, str):
        return False, response.strip()
    if not isinstance(response, dict):
        return False, ""
    return bool(response.get("accepted")), str(response.get("notes") or "").strip()


def plan_module(
    min_steps: int = 3, approval_from: int = 5, classifier: Classifier | None = None
) -> ToolModule:
    """The plan tools over the host's run store; offered outside fast effort.

    Typed answers to the approval go to ``classifier`` (else the host's); a classifier error
    never approves.
    """

    def build(request) -> list:
        configurable = request.configurable
        host = request.host
        runs = host.runs
        run_id = str(configurable.get("run_id") or "")

        async def resolve(step_id: str) -> tuple[str | None, str]:
            try:
                rows = _rows(await runs.load_plan(run_id))
            except Exception:
                log.exception("plan: loading the plan failed")
                rows = []
            for row in rows:
                if str(row.get("id")) == str(step_id):
                    return str(row["id"]), ""
            for row in reversed(rows):
                if row.get("step_key") == step_id:
                    return str(row["id"]), ""
            listed = ", ".join(f"{row['id']} ({row.get('step_key')})" for row in rows) or "none"
            return None, f"error: no plan step {step_id!r} in this run. Plan step ids: {listed}"

        async def propose_plan(
            steps: list[dict], reasoning: str, requires_approval: bool = True
        ) -> str:
            if sum(isinstance(s, dict) for s in steps) < min_steps:
                return (
                    f"Not planned: a plan is for {min_steps} or more steps. "
                    "Do the work and answer without one."
                )
            clean = [
                {
                    "step_key": str(s.get("step_key") or "step").strip() or "step",
                    "label": str(s.get("label") or "").strip() or "Step",
                }
                for s in steps
                if isinstance(s, dict)
            ]
            message_id = current_assistant_message_id(configurable)
            if message_id and reasoning:
                try:
                    await runs.set_message_reasoning(str(message_id), reasoning)
                except Exception:
                    log.exception("propose_plan: saving the reasoning failed")
            if requires_approval or len(clean) >= approval_from:
                payload = {
                    "type": "plan_confirmation",
                    "title": "Approve plan",
                    "prompt": APPROVAL_PROMPT,
                    "tool_call_id": current_tool_call_id(),
                    "plan": [
                        {"step_key": s["step_key"], "label": s["label"], "index": i}
                        for i, s in enumerate(clean)
                    ],
                    "planSummary": "\n".join(f"{i + 1}. {s['label']}" for i, s in enumerate(clean)),
                    "inputRequest": {
                        "type": "plan_confirmation",
                        "field": "notes",
                        "prompt": APPROVAL_PROMPT,
                        "confirmLabel": "Approve",
                        "modifyLabel": "Modify",
                        "modifyPlaceholder": "What should I change?",
                    },
                }
                accepted, notes = _answer(interrupt(payload))
                judge = classifier or host.classifier
                if not accepted and notes and judge is not None:
                    accepted = await approved(judge, APPROVAL_PROMPT, notes)
                if not accepted:
                    return f"modified: {notes}" if notes else "rejected"
            if message_id and reasoning:
                emit_event(
                    {"type": "reasoning", "content": reasoning, "messageId": str(message_id)}
                )
            try:
                rows = await runs.create_plan(run_id, message_id, clean)
            except Exception:
                log.exception("propose_plan: creating the plan failed")
                return "error: could not persist plan; try again"
            _plan_created(rows)
            ids = ", ".join(str(row.get("id") or "") for row in rows if row.get("id"))
            return f"approved (step_ids: {ids})" if ids else "approved"

        async def add_step(step_key: str, label: str) -> str:
            key = (step_key or "step").strip() or "step"
            text = (label or "").strip() or "Step"
            try:
                row = await runs.add_step(run_id, key, text)
            except Exception:
                log.exception("add_step: adding the step failed")
                return "error: could not add step"
            _plan_created([row])
            return f"added: {row['id']}"

        async def finish(step_id: str, status: str, text: str, failure: str) -> str:
            if not step_id:
                return "error: step_id is required"
            found, problem = await resolve(step_id)
            if found is None:
                return problem
            try:
                await runs.set_step(found, status, (text or "").strip())
            except Exception:
                log.exception("plan: setting step %s to %s failed", found, status)
                return failure
            emit_event({"type": "step_end", "stepId": found, "stepType": "plan", "status": status})
            return status

        async def complete_step(step_id: str, notes: str) -> str:
            return await finish(step_id, "completed", notes, "error: could not mark complete")

        async def cancel_step(step_id: str, reason: str) -> str:
            return await finish(step_id, "cancelled", reason, "error: could not cancel")

        def made(fn, description, schema):
            return StructuredTool.from_function(
                coroutine=fn, name=fn.__name__, description=description, args_schema=schema
            )

        return [
            made(propose_plan, PROPOSE_PLAN_DESCRIPTION, _ProposePlan),
            made(add_step, ADD_STEP_DESCRIPTION, _AddStep),
            made(complete_step, COMPLETE_STEP_DESCRIPTION, _CompleteStep),
            made(cancel_step, CANCEL_STEP_DESCRIPTION, _CancelStep),
        ]

    def offered(request) -> bool:
        runs = getattr(request.host, "runs", None)
        return request.effort != "fast" and callable(getattr(runs, "create_plan", None))

    return ToolModule(
        name=PLAN_MODULE,
        build=build,
        policy=ToolPolicy(
            pausing=frozenset({"propose_plan"}),
            untracked=PLAN_TOOLS,
            plan=PLAN_TOOLS,
            reasoning_owners=frozenset({"propose_plan"}),
        ),
        when=offered,
    )


PLAN = plan_module()

__all__ = [
    "PLAN",
    "PLAN_GUIDANCE",
    "PLAN_MODULE",
    "format_plan_block",
    "plan_module",
]
