"""Prompt-enhancer HITL nodes.

Two-node design so a node's re-execution on resume doesn't
double-invoke the enhancer:

  ``prompt_enhancer_propose``  — asks the host's enhancer for a rewrite and
                                 returns it in the state update dict.
                                 The runtime saves between nodes, so
                                 this work is persisted before the
                                 interrupt hits.
  ``prompt_enhancer_ask``      — reads the stashed proposal, calls
                                 ``interrupt()`` when one exists, and
                                 rewrites the last HumanMessage based on
                                 the user's response.

If the propose node decides no enhancement is needed, it writes
``status: "resolved"`` and the ask node is a straight pass-through.
On resume, only the ask node re-runs (its interrupt sees the pending
checkpointed answer); the propose node does not.

Gated by the host having an enhancer and by
``configurable["features"]["prompt_enhancer"]``.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

from agentruntime.host import Classifier, PromptEnhancer
from agentruntime.runtime import interrupt
from agentruntime.state import ChatState
from agentruntime.streaming import usage_tagged

log = logging.getLogger(__name__)


def _recent_message_snippets(messages, *, limit: int = 4) -> list[str]:
    """Last few messages as ``role: text`` snippets, excluding the tail."""
    snippets: list[str] = []
    if not messages:
        return snippets
    tail = messages[:-1][-limit:]
    for msg in tail:
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        text = content.strip()
        if not text:
            continue
        role = msg.__class__.__name__.replace("Message", "").lower() or "msg"
        snippets.append(f"{role}: {text[:400]}")
    return snippets


def _resolved(original: str, proposal: str = "", rationale: str = "") -> dict:
    return {
        "prompt_enhancement": {
            "proposal": proposal,
            "rationale": rationale,
            "original": original,
            "status": "resolved",
        }
    }


async def _gate_says_no(
    state: ChatState, original: str, enhancer, classifier: Classifier | None
) -> bool:
    """The router or the enhancer's gate says the prompt needs no rewrite (SPEC §3.1)."""
    gate = (state.get("prompt_enhancement") or {}).get("gate")
    if gate == "no":
        return True
    question = getattr(enhancer, "gate", None)
    if gate is not None or question is None or classifier is None:
        return False
    try:
        with usage_tagged("prompt_enhancer"):
            answers = await classifier.classify(original, {"rewrite": question})
    except Exception:
        log.warning("prompt_enhancer.propose: gate failed; asking the enhancer", exc_info=True)
        return False
    yes = (answers.get("rewrite") or {}).get("yes")
    if isinstance(yes, bool) or not isinstance(yes, (int, float)):
        return False
    return yes < float(getattr(enhancer, "rewrite_at", 0.5))


async def prompt_enhancer_propose(
    state: ChatState,
    config,
    *,
    enhancer: PromptEnhancer | None,
    classifier: Classifier | None = None,
) -> dict:
    """Ask the enhancer for a rewrite and stash any proposal on state.

    Returns a state-update dict; the next node reads
    ``state.prompt_enhancement`` and decides whether to pause. Because
    the runtime saves between nodes, the LLM call here does not
    re-run on resume — that's the whole reason the ask step is a
    separate node.

    Multimodal HumanMessages (content is a list of parts, e.g. text +
    image) are skipped: we only rewrite plain-text prompts. The agent
    sees the original message unchanged.
    """
    configurable = (config or {}).get("configurable", {}) or {}
    run_id = configurable.get("run_id")
    features = configurable.get("features") or {}
    if enhancer is None or not features.get("prompt_enhancer"):
        return {}

    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {}

    last: HumanMessage = messages[-1]
    if not isinstance(last.content, str):
        log.info(
            "prompt_enhancer.propose: skipping multimodal HumanMessage run=%s",
            run_id,
        )
        return {}
    original = last.content
    if not original.strip():
        return {}

    existing = state.get("prompt_enhancement") or {}
    if existing.get("status") in ("pending", "resolved"):
        # Re-entry from the same turn (defensive — normal flow resets in
        # consume_pending). Don't re-run the LLM.
        return {}

    if await _gate_says_no(state, original, enhancer, classifier):
        log.info("prompt_enhancer.propose: gate says no rewrite run=%s", run_id)
        return _resolved(original)

    recent = _recent_message_snippets(messages)
    result = await enhancer.propose(original, recent, configurable)

    if result is None:
        log.info(
            "prompt_enhancer.propose: no proposal (none needed, unparseable or failed) run=%s",
            run_id,
        )
        return _resolved(original)
    if not result.needs_enhancement:
        log.info("prompt_enhancer.propose: no enhancement needed run=%s", run_id)
        return _resolved(original)

    proposal = (result.enhanced_prompt or "").strip()
    rationale = (result.rationale or "").strip()
    if not proposal or proposal == original.strip():
        log.info(
            "prompt_enhancer.propose: proposal identical or empty run=%s",
            run_id,
        )
        return _resolved(original)

    log.info(
        "prompt_enhancer.propose: proposed rewrite run=%s (%d chars → %d)",
        run_id,
        len(original),
        len(proposal),
    )
    return {
        "prompt_enhancement": {
            "proposal": proposal,
            "rationale": rationale,
            "original": original,
            # ``target_id`` pins the rewrite to the specific HumanMessage
            # this proposal was generated for. Ask verifies it before
            # touching messages so a concurrent turn on the same session
            # (multi-tab, retry) can't cause the older proposal to
            # clobber a newer prompt.
            "target_id": last.id,
            "status": "pending",
        }
    }


async def prompt_enhancer_ask(state: ChatState, config) -> dict:
    """Pause the graph with a Did-you-mean banner and apply the response.

    Reads the pending proposal that ``prompt_enhancer_propose``
    left on state. If none is pending, this node is a pass-through.

    Because this node's ONLY LLM-adjacent work is reading state and
    calling ``interrupt()``, re-execution on resume is idempotent —
    ``interrupt()`` sees the checkpointed answer and returns without
    re-issuing a pause.
    """
    configurable = (config or {}).get("configurable", {}) or {}
    run_id = configurable.get("run_id")

    # Propose is the sole feature-flag gate; ask only fires when propose
    # left a pending sentinel. That means once a banner is in flight we
    # ALWAYS resolve it — a mid-way rollout kill-switch can't leave the
    # user staring at a banner that never gets answered.
    existing = state.get("prompt_enhancement") or {}
    if existing.get("status") != "pending":
        return {}

    proposal = existing.get("proposal") or ""
    rationale = existing.get("rationale") or ""
    original = existing.get("original") or ""
    target_id = existing.get("target_id")
    if not proposal:
        return _resolved(original)

    banner = f"I read your request as:\n\n{proposal}"
    if rationale:
        banner = f"{banner}\n\n{rationale}"
    payload = {
        "type": "input_request",
        "title": "Did you mean…?",
        "prompt": banner,
        "inputRequest": {
            "type": "confirm",
            "field": "response",
            "prompt": "Use this refined version?",
            "confirmLabel": "Use refined",
            "modifyLabel": "Edit",
            "modifyPlaceholder": "Rewrite your request…",
            # Pre-fill the textarea with the proposal so the user can
            # single-click "Use refined" to accept verbatim, or edit
            # inline. Without this, the frontend's input_request banner
            # (which lacks a standalone Approve button) would force the
            # user to hand-copy the proposal to accept it.
            "defaultText": proposal,
        },
    }
    response = interrupt(payload)

    # Strict boolean: a truthy string like ``'false'`` must NOT be
    # coerced to accept. Only the literal ``True`` counts.
    accepted = False
    dismissed = False
    text_reply = ""
    if isinstance(response, dict):
        accepted = response.get("accepted") is True
        dismissed = response.get("accepted") is False and not any(
            isinstance(response.get(k), str) and response.get(k).strip()
            for k in ("response", "notes", "answer")
        )
        for key in ("response", "notes", "answer"):
            value = response.get(key)
            if isinstance(value, str) and value.strip():
                text_reply = value.strip()
                break
    elif isinstance(response, str):
        text_reply = response.strip()

    messages = state.get("messages") or []
    last = messages[-1] if messages and isinstance(messages[-1], HumanMessage) else None

    if accepted:
        new_text = proposal
        outcome = "accepted"
    elif text_reply:
        new_text = text_reply
        outcome = "accepted_verbatim" if text_reply == proposal else "user_edit"
    else:
        new_text = original
        outcome = "dismissed" if dismissed else "empty_response"

    resolved = _resolved(original, proposal=proposal, rationale=rationale)

    # Tab-safety: if the tail HumanMessage has drifted from the one
    # propose captured (e.g. a concurrent turn appended a newer prompt
    # while this interrupt was pending), don't clobber the newer
    # message with an older proposal.
    if last is not None and target_id and last.id != target_id:
        log.warning(
            "prompt_enhancer.ask: target message drifted run=%s "
            "(target=%s, current=%s) — skipping rewrite",
            run_id,
            target_id,
            last.id,
        )
        return resolved

    if last is None or new_text == (last.content if isinstance(last.content, str) else ""):
        log.info("prompt_enhancer.ask: kept original run=%s (%s)", run_id, outcome)
        return resolved

    # Preserve additional_kwargs, name, response_metadata so attachment
    # refs and other message-level state survive the rewrite.
    log.info("prompt_enhancer.ask: rewrote prompt run=%s (%s)", run_id, outcome)
    rewritten = HumanMessage(
        content=new_text,
        id=last.id,
        name=last.name,
        additional_kwargs=dict(last.additional_kwargs or {}),
        response_metadata=dict(last.response_metadata or {}),
    )
    return {**resolved, "messages": [rewritten]}
