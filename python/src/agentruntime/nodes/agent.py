"""The single main agent node — one ReAct iteration per call.

The agent reads state (including current plan-row statuses), composes its
system prompt, invokes the model with the effort-appropriate tool bundle, and
returns the response. The graph's conditional edge after this node routes to
``tools`` if there are tool calls or to ``END`` otherwise — same pattern as a
vanilla ReAct loop.

Plan management is the agent's responsibility, driven via the host's plan
tools. The node doesn't touch the plan structure — it just refreshes
``state["plan"]`` from the host's run store at entry so the agent sees
up-to-date row statuses (including ones flipped externally, e.g. by a cancel).
"""

import asyncio
import json
import logging
import time
import uuid as _uuid

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import merge_configs

from agentruntime import loops, scratchpad
from agentruntime.citations import SourceCollector
from agentruntime.compaction import message_tokens, total_tokens
from agentruntime.context_window import (
    breakdown,
    provider_usage,
    tool_definition,
    with_provider_usage,
)
from agentruntime.host import EngineHost, EngineLimits, ToolRequest
from agentruntime.message_ref import current_assistant_message_id
from agentruntime.message_sanitize import sanitize_tool_pairs
from agentruntime.modules import selected
from agentruntime.nodes.consume_pending import RouteAhead, apply_route, route_hold, take_route_ahead
from agentruntime.number_verify import verify_response
from agentruntime.profiling import record_model_call, segment
from agentruntime.results import RECALL_TOOL, RESULTS_MODULE, ResultStore, make_recall_tool
from agentruntime.retrieved_context import RetrievedContext, format_retrieved_index
from agentruntime.routing import resolve_effort
from agentruntime.runtime import (
    build_toolset,
    current_spend,
    current_writer,
    in_background,
    in_order,
    run_local,
    set_writer,
    take_resumed,
    wait_in_order,
    wait_unless_stopped,
    write,
)
from agentruntime.side_work import SideJob, current_side_work, gated
from agentruntime.state import ChatState
from agentruntime.streaming import emit_event, usage_writer
from agentruntime.summary import SUMMARY_HEADING
from agentruntime.telemetry import span
from agentruntime.thinking import thinking_of, without_thinking
from agentruntime.tool_result_stubs import trim_consumed_tool_results

log = logging.getLogger(__name__)


def _last_batch_had_plan_tool(messages: list, plan_tools: frozenset[str]) -> bool:
    """True if the most recently executed tool batch called a plan tool.

    A plan can only appear or change after the agent calls one of the plan
    tools, so a turn that never touches them (the common thinking-mode Q&A)
    can skip the per-iteration plan refresh. Scans back to the last message
    that made tool calls (past the trailing ToolMessages) and checks names.
    """
    for msg in reversed(messages or []):
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        names = {tc.get("name") for tc in tool_calls}
        return bool(names & plan_tools)
    return False


def _is_first_agent_iteration(messages: list) -> bool:
    """True on the agent's first pass this turn (last message is the user's).

    The first pass must always refresh the plan so a run that already has plan
    rows (e.g. a resumed turn) surfaces them; only the redundant re-reads on
    later passes of a plan-less turn are skipped.
    """
    msgs = messages or []
    if not msgs:
        return True
    return getattr(msgs[-1], "type", None) == "human"


def _calls_of(message) -> list[dict]:
    return [
        tc
        for key in ("tool_calls", "invalid_tool_calls")
        for tc in getattr(message, key, None) or []
    ]


def _heal_tool_call_ids(response, history=()):
    """Give a new id to every tool call (parsed or not) the provider sent without one, or with
    one that another call of the reply or of ``history`` has.

    An id-less call could never be answered by a matching ``ToolMessage``, and
    providers reject a history with an unanswered call. Finished calls, answers and stored
    results are kept by call id.
    """
    if not isinstance(response, AIMessage):
        return response
    used = {tc.get("id") for m in history for tc in _calls_of(m)}
    update = {}
    for key in ("tool_calls", "invalid_tool_calls"):
        calls = []
        for tc in getattr(response, key, None) or []:
            if not tc.get("id") or tc["id"] in used:
                tc = {**tc, "id": f"synth_{_uuid.uuid4().hex[:24]}"}
                update[key] = calls
            used.add(tc["id"])
            calls.append(tc)
    if not update:
        return response
    log.warning("agent_node: gave new ids to tool calls without one, or with one already used")
    return response.model_copy(update=update)


class _AnswerTextSeen(AsyncCallbackHandler):
    """Relays the model's tokens to the stream and remembers whether any came."""

    def __init__(self) -> None:
        self.seen = False
        self.replied = False
        self.thinking: list[str] = []
        # perf_counter of the first streamed chunk (text or tool-call deltas).
        self.first_at: float | None = None

    async def on_llm_new_token(self, token: str, **kwargs) -> None:
        if self.first_at is None:
            self.first_at = time.perf_counter()
        chunk = kwargs.get("chunk")
        message = getattr(chunk, "message", None)
        thinking = thinking_of(message)
        if token or thinking or getattr(message, "tool_call_chunks", None):
            self.replied = True
        if thinking:
            self.thinking.append(thinking)
            write("custom", {"type": "thinking", "delta": thinking})
        if token:
            self.seen = True
            write("token", token)

    # These two make LangChain treat this as a streaming handler, so every
    # model streams its answer to us.
    def tap_output_aiter(self, run_id, output):
        return output

    def tap_output_iter(self, run_id, output):
        return output


def _text_of(response) -> str:
    content = getattr(response, "content", "") or ""
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return content if isinstance(content, str) else ""


async def agent_node(
    state: ChatState, config, *, host: EngineHost, store=None, results: ResultStore | None = None
) -> dict:
    """One ReAct iteration of the agent; with a route ahead, the turn's first one starts before
    the router answers."""
    ahead = take_route_ahead()
    if ahead is None:
        return await _agent_step(state, config, host=host, store=store, results=results)
    return await _agent_ahead(ahead, state, config, host=host, store=store, results=results)


_DROPPED_FROM_CANCELLED = frozenset({"thinking", "reasoning", "model_start"})


def _from_cancelled_attempt(kind: str, payload) -> bool:
    if kind == "token":
        return True
    return (
        kind == "custom"
        and isinstance(payload, dict)
        and payload.get("type") in _DROPPED_FROM_CANCELLED
    )


async def _agent_ahead(
    ahead: RouteAhead, state, config, *, host: EngineHost, store, results
) -> dict:
    """Route ahead (SPEC §18.1): the step runs at the requested effort while the router (and the
    enhancer, when it runs) decide, with what it streams held. The effort stays and no rewrite is
    proposed: the held output goes out and the step goes on. The effort changes: the step is
    cancelled, its answer text dropped, and it runs again at the routed effort. A rewrite is
    proposed: the step is cancelled and the turn goes on to ask the user about it."""
    configurable = config.get("configurable", {}) if config else {}
    outer = current_writer()
    held: list = []
    mode = "hold"

    def writer(kind: str, payload) -> None:
        if mode == "hold":
            held.append((kind, payload))
        elif outer is not None and (mode == "live" or not _from_cancelled_attempt(kind, payload)):
            outer(kind, payload)

    decision: asyncio.Future = asyncio.get_running_loop().create_future()

    async def attempt_step():
        set_writer(writer)
        route_hold.set(decision)
        return await _agent_step(state, config, host=host, store=store, results=results)

    attempt = asyncio.create_task(attempt_step())
    try:
        route = await ahead.routed
        enhanced = await ahead.enhanced if ahead.enhanced is not None else {}
    except BaseException:
        if ahead.enhanced is not None:
            ahead.enhanced.cancel()
        attempt.cancel()
        raise
    effort = resolve_effort({"effort": route.effort}) if route is not None else ahead.requested
    proposed = (enhanced.get("prompt_enhancement") or {}).get("status") == "pending"
    keep = effort == ahead.requested and not proposed
    mode = "live" if keep else "cancelled"
    for kind, payload in held:
        writer(kind, payload)
    held.clear()
    decision.set_result(keep)
    update = {**apply_route(route, ahead.requested, configurable), **enhanced}
    if keep:
        return {**update, **(await attempt)}
    attempt.cancel()
    await asyncio.gather(attempt, return_exceptions=True)
    if proposed:
        return _with_target(update, state)
    result = await _agent_step({**state, **update}, config, host=host, store=store, results=results)
    return {**update, **result}


def _with_target(update: dict, state) -> dict:
    """The proposal names the turn's message as it is now (consume_pending may have moved it)."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    target = last.id if isinstance(last, HumanMessage) else None
    return {**update, "prompt_enhancement": {**update["prompt_enhancement"], "target_id": target}}


async def _agent_step(
    state: ChatState,
    config,
    *,
    host: EngineHost,
    store=None,
    results: ResultStore | None = None,
) -> dict:
    """One ReAct iteration of the main agent.

    Steps:
    1. Refresh ``state["plan"]`` from the run store (catches external
       cancellations / completions).
    2. Build the system prompt and the trailing per-call note.
    3. Resolve the model for this turn and bind effort-appropriate tools.
    4. Invoke the model.
    5. Return ``{"messages": [response], "plan": refreshed_plan}``.

    Per-iteration narration → step-scoped ``reasoning`` event: when the model
    emits prose alongside tool calls, it surfaces as reasoning nested under the
    latest in-progress plan row.
    """
    configurable = config.get("configurable", {}) if config else {}
    run_id = configurable.get("run_id")
    session_id = configurable.get("session_id")
    user_id = configurable.get("user_id")
    policy = host.tools.policy

    msg_count = len(state.get("messages") or [])
    tool_calls_log = state.get("tool_calls") or []
    tool_calls_count = len(tool_calls_log)
    recent_tools = [tc.get("name", "?") for tc in tool_calls_log[-20:]]
    log.info(
        "agent_node: run_id=%s session=%s messages=%d tool_calls=%d recent_tools=%s",
        run_id,
        session_id,
        msg_count,
        tool_calls_count,
        recent_tools,
    )

    effort = (state.get("effort") or "thinking").lower()
    wrap_up = _wrap_up_reason(state, configurable, tool_calls_count, host.limits)
    spend = current_spend()
    if spend is not None and spend.reached:
        wrap_up = wrap_up or f"${spend.usd:.6f} of ${spend.limit} spent"
        if not spend.reported and run_local() is spend.owner:
            spend.reported = True
            emit_event(
                {"type": "budget_reached", "spent_usd": round(spend.usd, 6), "max_usd": spend.limit}
            )
    emit_event(
        {
            "type": "model_start",
            "phase": _phase(state.get("messages"), wrap_up, take_resumed(), tool_calls_count),
        }
    )
    messages_in = state.get("messages") or []
    if (
        host.titles is not None
        and messages_in
        and isinstance(messages_in[-1], HumanMessage)
        and not tool_calls_count
        and host.titles.due(int(state.get("turn") or 0))
    ):
        snapshot = list(messages_in)

        def start_title() -> None:
            side = current_side_work()
            if side is not None:
                side.add(
                    SideJob(
                        "title",
                        str(configurable.get("thread_id") or ""),
                        lambda: host.titles.run(snapshot, configurable),
                        writer=usage_writer(host, configurable),
                    )
                )
            else:
                in_background(host.titles.run(snapshot, configurable))

        hold = route_hold.get()
        if hold is None:
            start_title()
        else:
            hold.add_done_callback(lambda done: done.result() and start_title())

    # 1) Refresh the plan so externally-flipped rows (e.g. the cancel
    # endpoint) are visible. Refresh on the first pass (surfaces any plan rows
    # a resumed run already has), whenever a plan is already on state, or right
    # after the agent called a plan tool. Otherwise skip the per-iteration
    # round-trip: fast mode never has a plan (its plan tools are stripped), and
    # a thinking turn that hasn't created one can't have it change under it.
    #
    # When a plan IS in play: a transient read failure returns None; fall back
    # to the last known plan on state so we don't clobber it with [] (ChatState.
    # plan has no reducer, so returning {"plan": []} would replace-write over a
    # still-valid plan and make call_tools emit tool events with a null
    # parent_step_id).
    _messages = state.get("messages")
    if effort == "fast":
        plan = []
        plan_refreshed = True
    elif not (
        state.get("plan")
        or _last_batch_had_plan_tool(_messages, policy.plan)
        or _is_first_agent_iteration(_messages)
    ):
        plan = []
        plan_refreshed = True
    else:
        refreshed_plan = await _load_plan(host, run_id)
        if refreshed_plan is None:
            log.warning(
                "agent_node: plan refresh failed for run %s, preserving previous plan",
                run_id,
            )
            plan = list(state.get("plan") or [])
            plan_refreshed = False
        else:
            plan = refreshed_plan
            plan_refreshed = True

    # 2) Prompt assembly. The system prompt must stay byte-identical for the
    # whole session so the provider's prompt cache covers it and the history
    # after it. Anything that changes per turn or per call goes in one
    # trailing system note (see _invoke_model): a trailing *user* message
    # makes OpenAI reasoning models re-render the turn's earlier tool steps,
    # so nothing after the last real user message stays cached.
    cached_system_prompt = state.get("system_prompt_stable")
    if cached_system_prompt:
        system_prompt = cached_system_prompt
        stable_to_stash: str | None = None
    else:
        with segment("host.prompts"):
            system_prompt = host.prompts.system_prompt(configurable, effort)
        stable_to_stash = system_prompt

    context_parts: list[tuple[str, str]] = []
    summary = state.get("summary")
    if summary:
        heading = host.summarizer.heading if host.summarizer is not None else SUMMARY_HEADING
        context_parts.append(("summary", f"{heading}\n{summary}"))
    with segment("host.prompts"):
        attachments_manifest = host.prompts.attachment_manifest(configurable)
    if attachments_manifest:
        context_parts.append(("attachments", attachments_manifest))

    cached_memory_context = state.get("memory_context_stable")
    memory_context_to_stash: str | None = None
    if cached_memory_context is not None:
        if cached_memory_context:
            context_parts.append(("memory", cached_memory_context))
    elif state.get("messages"):
        retrieved_index = RetrievedContext.from_state(state.get("retrieved_context")).index_lines()
        with segment("host.prompts"):
            memory_context = await host.prompts.memory_context(
                configurable,
                store,
                subgraph_research=state.get("subgraph_research"),
                retrieved_index=retrieved_index,
            )
        memory_context = (memory_context or "") + format_retrieved_index(retrieved_index)
        memory_context_to_stash = memory_context
        if memory_context:
            context_parts.append(("memory", memory_context))

    # Frozen with the memory context: notes written this turn show from the next one.
    notes_to_stash: str | None = None
    cached_notes = state.get("scratchpad_stable")
    if cached_notes is None:
        cached_notes = notes_to_stash = scratchpad.render(state.get("scratchpad") or [])
    if cached_notes:
        context_parts.append(("notes", cached_notes))

    # Frozen like the notes: how full its window is, as the turn started (SPEC §4).
    context_line_to_stash: str | None = None
    if host.limits.context_line:
        line = state.get("context_line_stable")
        if line is None:
            limits = host.limits_for(configurable)
            window_of = getattr(host.models, "context_window", None)
            window = window_of(host.models.model_id(configurable)) if window_of else None
            line = context_line_to_stash = context_line(
                total_tokens(messages_in), window, limits.compact_threshold_tokens
            )
        context_parts.append(("context", line))

    if effort != "fast":
        with segment("host.prompts"):
            plan_block = host.prompts.plan_block(plan)
        if plan_block:
            context_parts.append(("plan", plan_block))

    with segment("host.prompts"):
        loop_warning = loops.loop_warning(host.loop_rules, host.prompts, tool_calls_log)
    if loop_warning:
        context_parts.append(("loop_warning", loop_warning))

    # 3) Model + tools.
    model_id = host.models.model_id(configurable)
    log.info(
        "agent_node: resolved model=%s effort=%s run_id=%s",
        model_id,
        effort,
        run_id,
    )

    with segment("host.citations"):
        known_documents = host.citations.known_documents(configurable)
    source_collector = SourceCollector(known_documents=known_documents, fmt=host.citations.format)
    if state.get("sources"):
        source_collector.add_explicit_sources(state["sources"], trusted=True)

    tools = await _turn_tools(
        host,
        state,
        configurable,
        store=store,
        results=results,
        sources=source_collector,
        effort=effort,
    )
    log.debug("agent_node: loaded %d tools", len(tools))

    # 4) Invoke. Sanitize first so every AIMessage with tool_calls is
    # paired with its ToolMessage responses — Gemini rejects mismatches,
    # and a stripped checkpoint (cancel mid-tool, server restart, etc.)
    # can leave the history with orphan tool_calls.
    with segment("engine.sanitize"):
        history = sanitize_tool_pairs(list(state["messages"]), pausing_tools=policy.pausing)
    messages = [SystemMessage(content=system_prompt)] + history
    with segment("host.models"):
        messages = await host.models.add_attachments(messages, configurable, model_id)

    if wrap_up:
        log.warning(
            "agent_node: wrapping up (%s) run_id=%s session=%s tool_calls=%d",
            wrap_up,
            run_id,
            session_id,
            tool_calls_count,
        )

    thought: list[str] = []

    async def _invoke_model(msgs, retry_note: bool = False):
        """Single model invoke with one retry for transport failures.

        The 5s pause covers proxy rolling-deploy pod-termination gaps that
        outlast the OpenAI SDK's own retry window.
        """
        log.info("agent_node: invoking model %s", model_id)
        model = host.models.chat_model(model_id, effort)
        bound = [tool_definition(t) or t for t in tools]
        if tools and wrap_up:
            # Tools stay declared (providers reject tool history without them)
            # but may not be called.
            model_with_tools = model.bind_tools(bound, tool_choice="none")
        else:
            model_with_tools = model.bind_tools(bound) if tools else model
        # For the model only: ``msgs`` (full tool results) still feeds the
        # number verifier below and stays what is checkpointed.
        with segment("engine.trim"):
            trimmed = trim_consumed_tool_results(msgs, policy.trimmable, host.citations.format)
        with segment("host.models"):
            model_msgs = host.models.prepare(trimmed)
        note_parts = list(context_parts)
        if wrap_up:
            note_parts.append(("wrap_up", _WRAP_UP_INSTRUCTION))
        if retry_note:
            note_parts.append(("empty_reply", EMPTY_REPLY_NOTE))
        if note_parts:
            model_msgs = [
                *model_msgs,
                SystemMessage(content="\n\n".join(text.strip() for _, text in note_parts)),
            ]
        window = _measure_context(model_msgs, note_parts, msgs, tools)
        with span(
            "engine.llm_invoke",
            **{
                "chat.model_id": str(model_id),
                "chat.session_id": str(session_id or ""),
                "chat.run_id": str(run_id or ""),
                "chat.effort": str(effort or ""),
                "chat.tool_count": str(len(tools)),
                "chat.message_count": str(len(model_msgs)),
            },
        ):
            attempts = max(1, host.limits.model_attempts)
            for attempt in range(attempts):
                streamed = _AnswerTextSeen()
                try:
                    _model_t0 = time.perf_counter()

                    async def call():
                        nonlocal streamed
                        streamed = _AnswerTextSeen()
                        return await model_with_tools.ainvoke(
                            model_msgs, merge_configs(config, {"callbacks": [streamed]})
                        )

                    with segment("model"):
                        response = await gated(call)
                    hold = route_hold.get()
                    if hold is not None and not await asyncio.shield(hold):
                        raise asyncio.CancelledError("the router changed the effort")
                    if not streamed.thinking and thinking_of(response):
                        streamed.thinking.append(thinking_of(response))
                        write("custom", {"type": "thinking", "delta": streamed.thinking[0]})
                    # Kept across a retry: the client already showed the first attempt's.
                    thought.extend(streamed.thinking)
                    if not streamed.seen and _text_of(response):
                        # A model that doesn't stream still shows its text, all at once.
                        write("token", _text_of(response))
                    response = without_thinking(response)
                    break
                except Exception as exc:
                    if (
                        attempt == attempts - 1
                        or streamed.replied
                        or not host.models.is_retryable(exc)
                    ):
                        raise
                    seconds = retry_delay(attempt + 1)
                    said = _error_text(exc)[:300]
                    log.warning(
                        "agent_node: model call failed (attempt %d/%d), retrying in %ss: %s",
                        attempt + 1,
                        attempts,
                        seconds,
                        said,
                    )
                    emit_event(
                        {
                            "type": "model_retry",
                            "attempt": attempt + 1,
                            "attempts": attempts,
                            "seconds": seconds,
                            "error": said,
                        }
                    )
                    with segment("model.retry_wait"):
                        await wait_unless_stopped(seconds)
        _model_ms = int((time.perf_counter() - _model_t0) * 1000)
        first_token_ms = (
            (streamed.first_at - _model_t0) * 1000 if streamed.first_at is not None else None
        )
        record_model_call(_model_ms, first_token_ms)
        # Surface finish/stop_reason + usage so max_tokens truncation and
        # content_filter refusals stay distinguishable from clean stops.
        has_tool_calls = bool(getattr(response, "tool_calls", None))
        content_len = (
            len(response.content) if hasattr(response, "content") and response.content else 0
        )
        response_metadata = getattr(response, "response_metadata", {}) or {}
        finish_reason = response_metadata.get("finish_reason") or response_metadata.get(
            "stop_reason"
        )
        usage_metadata = getattr(response, "usage_metadata", None)
        # The model a proxy ACTUALLY served — may be a fallback.
        served_model = response_metadata.get("model_name") or response_metadata.get("model")
        log.info(
            "agent_node: model %s succeeded (served=%s), content_len=%d has_tool_calls=%s "
            "finish_reason=%s duration_ms=%d usage=%s",
            model_id,
            served_model,
            content_len,
            has_tool_calls,
            finish_reason,
            _model_ms,
            usage_metadata,
        )
        usage = provider_usage(response)
        emit_event(
            {
                "type": "model_call",
                "model": str(served_model or model_id),
                "input_tokens": int(usage.get("input") or 0),
                "output_tokens": int(usage.get("output") or 0),
                "cached_tokens": int(usage.get("cached") or 0),
                "reasoning_tokens": int(usage.get("reasoning") or 0),
            }
        )
        if window is not None:
            window.update(
                call=_call_index(history),
                model=str(served_model or model_id),
                duration_ms=_model_ms,
                first_token_ms=None if first_token_ms is None else int(first_token_ms),
            )
            if _is_first_agent_iteration(history):
                window["idle_seconds"] = state.get("turn_idle_seconds")
                window["evicted"] = state.get("turn_evicted") or 0
            with_provider_usage(window, response)
            log.info(
                "context_window run=%s session=%s %s",
                run_id,
                session_id,
                json.dumps(window, separators=(",", ":")),
            )
            emit_event({"type": "context_window", **window})
        return response

    tags = dict(
        session_id=session_id,
        run_id=run_id,
        user_id=user_id,
        effort=effort,
        call=_call_index(history),
        new_tool_results=_new_tool_results(history),
    )
    with host.call_tags(configurable, **tags):
        response = await _invoke_model(messages)
    if _is_empty_reply(response) and not _turn_has_text(history):
        log.warning("agent_node: the reply was empty; asking once more")
        with host.call_tags(configurable, **tags):
            response = await _invoke_model(messages, retry_note=True)

    # Heal id-less and reused tool_calls before the AIMessage is checkpointed. Once such
    # an AIMessage lands in the checkpoint, every downstream layer that gates
    # on ``if tc_id:`` silently skips it and the corruption becomes permanent
    # for that thread.
    response = _heal_tool_call_ids(response, state["messages"])

    # 5) The model's thinking, then per-iteration narration, saved on the message
    # off the model's path; the run waits for the writes before it ends.
    narration = _show_narration(host, response, plan, configurable)
    thinking = "".join(thought)
    if thinking.strip() or narration:
        await in_order("reasoning", _save_reasoning(host, configurable, thinking, narration))
    # A reasoning owner overwrites the message's reasoning when it runs: save first.
    called = {tc.get("name") for tc in getattr(response, "tool_calls", None) or []}
    if called & host.tools.policy.reasoning_owners:
        await wait_in_order("reasoning")

    # 6) Hard loop protection: if the turn is wrapping up, strip any
    # tool_calls from the response so the graph routes to END instead of
    # looping through tools → agent. ``tool_choice="none"`` asks for this;
    # models can ignore it. This is the backstop.
    if wrap_up and getattr(response, "tool_calls", None):
        log.warning(
            "agent_node: model called tools while wrapping up (%s), stripping tool_calls",
            wrap_up,
        )
        response = response.model_copy(update={"tool_calls": []})

    # Post-answer number verification: on a final-answer turn (no
    # tool_calls), scan the prose for numeric tokens not backed by any tool
    # output this turn. Diagnostic only — logs + custom stream event; the
    # model's answer still goes through.
    try:
        with segment("engine.number_verify"):
            unverified = verify_response(response, messages)
        if unverified:
            log.warning(
                "agent_node: %d unverified number(s) in final answer (run_id=%s session=%s): %s",
                len(unverified),
                run_id,
                session_id,
                [u["token"] for u in unverified[:12]],
            )
            emit_event(
                {
                    "type": "number_verify",
                    "unverified": [u["token"] for u in unverified[:20]],
                    "total": len(unverified),
                }
            )
    except Exception:
        log.exception("agent_node: number-verify failed")

    result: dict = {
        "messages": [response],
        "last_model_call_at": time.time(),
        "last_model_id": model_id,
    }
    if plan_refreshed:
        result["plan"] = plan
    if stable_to_stash is not None:
        # First iteration of this turn built the stable prompt — stash it so
        # later iterations skip the rebuild and the provider sees a
        # byte-identical prefix (prerequisite for prompt cache hits).
        result["system_prompt_stable"] = stable_to_stash
    if memory_context_to_stash is not None:
        # Stash always — empty string included — so the next iteration
        # doesn't re-fetch from the store.
        result["memory_context_stable"] = memory_context_to_stash
    if notes_to_stash is not None:
        result["scratchpad_stable"] = notes_to_stash
    if context_line_to_stash is not None:
        result["context_line_stable"] = context_line_to_stash
    return result


def _measure_context(model_msgs, note_parts, untrimmed, tools) -> dict | None:
    """Diagnostic only: a failure here never fails the model call."""
    try:
        with segment("engine.context_window"):
            return breakdown(model_msgs, note_parts=note_parts, untrimmed=untrimmed, tools=tools)
    except Exception:
        log.exception("agent_node: context window breakdown failed")
        return None


async def _load_plan(host: EngineHost, run_id) -> list[dict] | None:
    if not run_id:
        return []
    try:
        with segment("host.runs"):
            return await host.runs.load_plan(str(run_id))
    except Exception:
        log.exception("agent_node: failed to refresh plan")
        return None


def _call_index(history: list) -> int:
    """1-based position of this model call within the current user turn."""
    calls = 1
    for message in reversed(history):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            calls += 1
    return calls


def _new_tool_results(history: list) -> str:
    """``name:tokens`` for each tool result added since the previous model call."""
    out: list[str] = []
    for message in reversed(history):
        if not isinstance(message, ToolMessage):
            break
        out.append(f"{message.name or '?'}:{message_tokens(message)}")
    return ",".join(reversed(out))


# Sent with the second try of a reply that came back empty (SPEC §4).
EMPTY_REPLY_NOTE = (
    "[System] Your last reply came back empty: no text and no tool call. Reply now: answer "
    "the user, or call a tool in the exact tool-call format."
)


def _is_empty_reply(reply) -> bool:
    """No text and no tool calls (a call the provider could not parse counts as none)."""
    return (
        not getattr(reply, "tool_calls", None)
        and not getattr(reply, "invalid_tool_calls", None)
        and not _text_of(reply).strip()
    )


def _turn_has_text(history: list) -> bool:
    """An assistant message of the current turn already has text the user saw."""
    for message in reversed(history):
        if isinstance(message, HumanMessage):
            return False
        if isinstance(message, AIMessage) and _text_of(message).strip():
            return True
    return False


async def _turn_tools(
    host: EngineHost, state, configurable: dict, *, store, results, sources, effort: str
) -> list:
    """The tools a call of this turn is offered."""
    with segment("host.tools"):
        toolset = await build_toolset(
            host,
            ToolRequest(
                configurable=configurable,
                store=store,
                sources=sources,
                effort=effort,
                host=host,
                content_seen=bool(state.get("content_seen")),
                scratchpad=list(state.get("scratchpad") or []),
                open_modules=dict(state.get("open_modules") or {}),
            ),
            fresh=False,
        )
    tools = list(toolset.tools)
    thread_id = configurable.get("thread_id")
    if results is not None and thread_id and RECALL_TOOL not in {t.name for t in tools}:
        tools.append(make_recall_tool(results, str(thread_id), host.citations.format))
    return selected(tools, {RECALL_TOOL: RESULTS_MODULE, **toolset.modules}, configurable)


async def prewarm_request(
    state, messages: list, configurable: dict, *, host: EngineHost, store=None, results=None
) -> dict:
    """The request a new turn's first call would start with, up to the new message: the
    system prompt, the history and the tools (SPEC §22). ``messages`` is the history as that
    turn sees it."""
    effort = resolve_effort(configurable)
    model_id = host.models.model_id(configurable)
    sources = SourceCollector(
        known_documents=host.citations.known_documents(configurable), fmt=host.citations.format
    )
    tools = await _turn_tools(
        host, state, configurable, store=store, results=results, sources=sources, effort=effort
    )
    history = sanitize_tool_pairs(list(messages), pausing_tools=host.tools.policy.pausing)
    request = [SystemMessage(content=host.prompts.system_prompt(configurable, effort)), *history]
    request = await host.models.add_attachments(request, configurable, model_id)
    request = host.models.prepare(
        trim_consumed_tool_results(request, host.tools.policy.trimmable, host.citations.format)
    )
    definitions = [d for d in (tool_definition(t) for t in tools) if d is not None]
    return {"model_id": model_id, "effort": effort, "messages": request, "tools": definitions}


_WRAP_UP_INSTRUCTION = (
    "[System] This turn has reached its work limit and tools are now off. Write your "
    "final answer to the user now, in their language, from what you have already "
    "found. Answer as fully as that allows, then say plainly which parts you did "
    "not get to check, so the user can ask for them in a follow-up."
)


def _wrap_up_reason(
    state: ChatState, configurable: dict, tool_calls_count: int, limits: EngineLimits
) -> str | None:
    """Why this agent call must be the turn's last, or None to carry on."""
    remaining = state.get("remaining_steps")
    if remaining is not None and remaining <= limits.wrap_up_remaining_steps:
        return f"{remaining} graph steps left"
    started = configurable.get("run_started_at")
    if started and time.time() - float(started) >= limits.wrap_up_after_seconds:
        return f"{int(time.time() - float(started))}s elapsed"
    if tool_calls_count >= limits.max_tool_calls:
        return f"{tool_calls_count} tool calls"
    return None


def _phase(messages: list | None, wrap_up: str | None, resumed: bool, tool_calls_count: int) -> str:
    """What the coming model call works from, for the client's status line."""
    if wrap_up:
        return "wrap_up"
    last = (messages or [None])[-1]
    kind = getattr(last, "type", None)
    if kind == "human":
        return "message" if tool_calls_count else "question"
    if resumed:
        return "user_answer"
    if kind == "tool" and last.additional_kwargs.get("job_id"):
        return "job"
    if kind == "tool" and last.additional_kwargs.get("delivery_id"):
        return "delivery"
    return "results"


def _show_narration(
    host: EngineHost, response, plan: list[dict], configurable: dict
) -> tuple[str, str | None] | None:
    """Surface per-iteration narration prose as a reasoning event.

    When the model emits both prose narration and tool calls in the same
    response, show that prose to the user as reasoning. The event is keyed by
    ``messageId`` and fires for every narrated tool-calling iteration. When
    there is a running/pending plan row it is also attached to that step.
    Returns ``(text, plan step id)`` for ``_save_reasoning``.

    None when:
    - There are no tool calls (final-answer turn — prose streams to the user
      as the message body, not as reasoning)
    - There's no narration (model emitted only tool calls)
    - There's no assistant message to attach the reasoning to
    """
    tool_calls = getattr(response, "tool_calls", None) or []
    if not tool_calls:
        return None

    # A reasoning owner (e.g. ``propose_plan``) saves and emits the narration
    # itself with an overwrite that would clobber anything written here.
    tool_names = {tc.get("name") for tc in tool_calls}
    if tool_names & host.tools.policy.reasoning_owners:
        return None

    raw_content = getattr(response, "content", "")
    if isinstance(raw_content, list):
        raw_content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in raw_content
        )
    text = (raw_content or "").strip()
    if not text:
        return None

    assistant_message_id = current_assistant_message_id(configurable)
    if not assistant_message_id:
        return None

    target_row: dict | None = None
    for row in reversed(plan):
        if isinstance(row, dict) and (row.get("status") or "").lower() == "running":
            target_row = row
            break
    if target_row is None:
        for row in reversed(plan):
            if isinstance(row, dict) and (row.get("status") or "").lower() == "pending":
                target_row = row
                break

    step_id: str | None = None
    if target_row is not None and target_row.get("id") and configurable.get("run_id"):
        step_id = str(target_row["id"])

    event: dict = {
        "type": "reasoning",
        "content": text,
        "messageId": str(assistant_message_id),
    }
    if step_id:
        event["stepId"] = step_id
    emit_event(event)
    return text, step_id


async def _save_reasoning(
    host: EngineHost, configurable: dict, thinking: str, narration: tuple[str, str | None] | None
) -> None:
    """Keep the thinking and narration the stream showed, for a reload."""
    assistant_message_id = current_assistant_message_id(configurable)
    if not assistant_message_id:
        return
    if thinking.strip():
        try:
            await host.runs.append_message_reasoning(str(assistant_message_id), thinking.strip())
        except Exception:
            log.exception("agent_node: failed to save thinking for %s", assistant_message_id)
    if narration is None:
        return
    text, step_id = narration
    if step_id:
        try:
            await host.runs.append_step_reasoning(step_id, text)
        except Exception:
            log.exception("agent_node: failed to persist step reasoning for %s", step_id)
    try:
        await host.runs.append_message_reasoning(str(assistant_message_id), text)
    except Exception:
        log.exception(
            "agent_node: failed to persist message reasoning for %s", assistant_message_id
        )


def retry_delay(n: int) -> int:
    """Seconds before the next try after failed attempt ``n`` (from 1): 2, 4, 8, 16, 32, then
    60 (SPEC §4)."""
    return min(60, 2**n)


def _error_text(error: BaseException) -> str:
    """An error as one line: its message, and its cause's when it has one."""
    text = str(error)
    cause = error.__cause__
    inner = str(cause) if cause is not None else ""
    return f"{text} ({inner})" if inner and inner not in text else text


def context_line(tokens: int, window: int | None, compact_at: int) -> str:
    """The trailing note's context line (SPEC §4): how much of its window the conversation
    fills, and where compaction starts, so the agent can keep its calls small and recall rather
    than re-read."""
    size = (
        f"about {tokens:,} tokens of your {window:,}-token context window"
        if window and window > 0
        else f"about {tokens:,} tokens"
    )
    return (
        f"[Context] This conversation is {size}; from {compact_at:,} tokens, its earlier "
        "messages are folded into a summary. Keep tool calls lean: edit rather than rewrite, "
        "and recall_result what was put away rather than fetching it again."
    )
