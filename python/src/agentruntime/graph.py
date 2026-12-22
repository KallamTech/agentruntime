"""The agent — assembly layer.

Single-agent architecture: the ``agent`` node runs the full ReAct
loop, including plan management via the host's plan tools. The graph is a
thin shell around it — inbox draining at the start and between
tool batches, token-threshold compaction, and tool execution.

Topology:

    START
      → consume_pending      (drain the inbox + freeze effort on state)
      → [prompt_enhancer_propose → prompt_enhancer_ask]  (host enhancer, flag on)
      → agent OR compact-if-needed
      → agent
      ⇄ tools                (executes tool calls; loops back via
                              check_pending → agent)
      → END                  (when agent returns no tool calls)
"""

import asyncio
import logging
import time
import uuid as _uuid
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime import scratchpad
from agentruntime.aux_model import message_text
from agentruntime.budget import RunSpend, run_limit
from agentruntime.citations import SourceCollector
from agentruntime.condense import condense
from agentruntime.guard import wrapped_tag
from agentruntime.host import EngineHost, EngineLimits, FinishedTurn, ToolRequest
from agentruntime.jobs import STARTED, current_jobs, detached, listed_jobs
from agentruntime.message_ref import current_assistant_message_id
from agentruntime.message_sanitize import (
    CUT_OFF_DELIVERY_NOTE,
    CUT_OFF_NOTE,
    sanitize_tool_pairs,
    tool_calls_of,
)
from agentruntime.modules import OPEN_MODULES_KEY, OPENED_ON_CALL, selected
from agentruntime.nodes.agent import agent_node, prewarm_request
from agentruntime.nodes.compact import compact_messages
from agentruntime.nodes.consume_pending import consume_pending, enhancing_ahead, start_turn
from agentruntime.nodes.prompt_enhancer import prompt_enhancer_ask, prompt_enhancer_propose
from agentruntime.profiling import segment, segment_excluding
from agentruntime.repeats import TurnCalls, call_key
from agentruntime.results import (
    RECALL_TOOL,
    RESULTS_MODULE,
    ResultStore,
    StoredResult,
    evictable,
    make_recall_tool,
    question_of,
)
from agentruntime.retrieved_context import RetrievedContext
from agentruntime.routing import (
    route_after_agent,
    route_after_check_pending,
    route_after_consume_pending,
    should_compact,
)
from agentruntime.runtime import (
    END,
    AgentRuntime,
    Pause,
    build_toolset,
    in_background,
    pause_scope,
    save_progress_now,
    step_progress,
    watch_progress,
    with_ids,
)
from agentruntime.side_work import SideJob, SideWork, current_side_work
from agentruntime.state import ChatState
from agentruntime.streaming import emit_event, usage_writer
from agentruntime.telemetry import span
from agentruntime.threads import ThreadStore
from agentruntime.tool_result_stubs import (
    labels_only_in_trimmed,
    trimmed_indexes,
    trimmed_page_headers,
)

log = logging.getLogger(__name__)


def _invocation(fn, name: str, args: Any, call_id: str) -> Any:
    """What to invoke ``fn`` with: the full tool call for tools that inject its id."""
    if _tool_wants_full_tool_call(fn):
        return {"name": name, "args": args, "id": call_id, "type": "tool_call"}
    return args


def _tool_wants_full_tool_call(fn) -> bool:
    """True iff the tool declares ``InjectedToolCallId`` on any arg.

    LangChain's ``_parse_input`` refuses to invoke such a tool with a
    plain args dict — it requires the full ToolCall shape so it can
    inject the id. Detect once via the tool's declared injections
    (langchain_core stashes them on ``tool_call_id_arg`` /
    ``args_schema``); fall back to False if the tool exposes neither
    hook (the plain args dict is passed then).
    """
    if getattr(fn, "tool_call_id_arg", None):
        return True
    schema = getattr(fn, "args_schema", None)
    fields = getattr(schema, "model_fields", None) if schema is not None else None
    if not fields:
        return False
    try:
        from langchain_core.tools import InjectedToolCallId
    except Exception:
        return False
    for field in fields.values():
        for meta in getattr(field, "metadata", ()) or ():
            if isinstance(meta, InjectedToolCallId) or meta is InjectedToolCallId:
                return True
    return False


async def _run_with_tool_heartbeat(
    run_coro,
    *,
    header_text: str,
    sse_push,
    step_id,
    message_id,
    interval: float,
):
    """Run a tool coroutine while periodically re-emitting its ``tool_status``.

    Most tools emit one ``tool_status`` at their start and then go silent
    until they finish — a long retrieval / sub-agent / OCR pass leaves the
    activity line static and, past 60s of no SSE traffic, trips the client's
    idle warning. This re-emits the same label on a fixed interval as a
    keepalive (the UI's own elapsed timer supplies the ticking seconds).
    """
    import asyncio

    stop = asyncio.Event()

    async def _beat() -> None:
        while True:
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                evt = {"type": "tool_status", "text": f"⏳ {header_text}"}
                if step_id:
                    evt["stepId"] = step_id
                if message_id:
                    evt["messageId"] = str(message_id)
                try:
                    await sse_push(evt)
                except Exception:
                    pass

    beat = asyncio.create_task(_beat())
    try:
        return await run_coro()
    finally:
        stop.set()
        beat.cancel()
        try:
            await beat
        except BaseException:
            pass


def pauses(host: EngineHost, name: str) -> bool:
    """Whether a call may stop for the user; guard-gated tools may ask for a confirmation."""
    return name in host.tools.policy.pausing or host.guard.gated(name)


def _sorted_tool_calls_hitl_last(tool_calls: list, pauses) -> list:
    """Stable-sort a tool_call batch so calls that may pause run last.

    The rest of the batch then finishes (and is kept in the step's
    progress) before the user is asked, so the user sees one question
    rather than a question interleaved with work still to come.
    """
    if not tool_calls:
        return tool_calls
    return sorted(tool_calls, key=lambda tc: bool(pauses(tc.get("name"))))


def _answer_all(tool_calls: list, text: str) -> list[ToolMessage]:
    """Answer every call with ``text`` instead of running it."""
    return [
        ToolMessage(content=text, name=tc.get("name", "unknown"), tool_call_id=tc["id"])
        for tc in tool_calls
    ]


class _ToolFailed(Exception):
    pass


def _invalid_call_replies(message) -> list[ToolMessage]:
    """Error results for calls whose arguments did not parse; the provider still expects a reply."""
    replies = []
    for tc in getattr(message, "invalid_tool_calls", None) or []:
        if not tc.get("id"):
            continue
        name = tc.get("name") or "unknown"
        replies.append(
            ToolMessage(
                content=(
                    f"Could not run `{name}`: its arguments were not valid JSON"
                    f" ({tc.get('error') or 'parse error'}). Call it again with valid arguments."
                ),
                name=name,
                tool_call_id=tc["id"],
                status="error",
            )
        )
    return replies


async def _store_result(
    host: EngineHost,
    results: ResultStore,
    thread_id: str,
    message: ToolMessage,
    args: dict,
    question: str,
    configurable: dict,
) -> bool:
    """Keep a large result outside the conversation, and have the host digest it. Whether it
    was kept."""
    if not evictable(message, host.tools.policy.pausing, host.limits.store_results_from_chars):
        return False
    stored = StoredResult.of(message, message.name or "?", args)
    try:
        with segment("results.save"):
            await results.save(thread_id, stored)
    except Exception:
        log.exception("call_tools: storing result %s failed", stored.ref)
        return False
    if host.digester is None:
        return True

    async def digest() -> None:
        try:
            text = await host.digester.digest(stored.tool, stored.args, stored.content, question)
            if text:
                await results.set_digest(thread_id, stored.ref, text)
        except Exception:
            log.warning("digest of result %s failed", stored.ref, exc_info=True)

    side = current_side_work()
    if side is not None:
        side.add(
            SideJob("result_digest", thread_id, digest, writer=usage_writer(host, configurable))
        )
    else:
        in_background(digest())
    return True


def _condensed(host: EngineHost, message: ToolMessage) -> ToolMessage:
    """A stored text result from ``condense_results_from_chars`` on, as the model gets it (§8)."""
    limit = host.limits.condense_results_from_chars
    content = message.content
    if limit is None or not isinstance(content, str) or len(content) < limit:
        return message
    if (message.name or "") in host.tools.policy.pausing:
        return message
    condensed = condense(content, message.tool_call_id, wrapped_tag(content) is not None)
    if condensed is None:
        return message
    return ToolMessage(content=condensed, name=message.name, tool_call_id=message.tool_call_id)


async def call_tools(
    state: ChatState,
    config,
    *,
    host: EngineHost,
    store=None,
    results: ResultStore | None = None,
) -> dict:
    """Execute tool calls from the agent's response.

    Each tracked call runs inside the host's ``runs.tool_step`` with
    ``parent_step_id`` linked to the latest in-progress plan row. Without
    a run id, or when the host keeps no step rows, the tool still runs and
    ``step_start`` / ``step_end`` are emitted bare so the client still
    renders the invocation. Calls whose arguments were not valid JSON get
    an error result instead of running.

    Loop protection: when the per-turn tool-call log exceeds
    ``host.limits.max_tool_calls``, the executor short-circuits with
    a synthetic ToolMessage telling the agent to finalize with
    what it has. The next agent iteration produces a prose
    response with no tool calls and the turn ends.
    """
    policy = host.tools.policy
    limits = host.limits

    configurable = config.get("configurable", {})
    run_id = configurable.get("run_id")
    session_id = configurable.get("session_id")
    assistant_message_id = current_assistant_message_id(configurable)

    last_message = state["messages"][-1]
    tool_calls_log = list(state.get("tool_calls", []))
    raw_pending_tool_calls = getattr(last_message, "tool_calls", []) or []
    invalid_replies = _invalid_call_replies(last_message)

    # The agent step gave every call an id before it was saved.
    pending_tool_calls = raw_pending_tool_calls

    # Calls that may pause run last, so the rest of the batch finishes first;
    # their results are kept in the step's progress across the pause.
    pending_tool_calls = _sorted_tool_calls_hitl_last(
        pending_tool_calls, lambda name: pauses(host, name)
    )

    pending_tool_names = [tc.get("name", "?") for tc in pending_tool_calls]
    log.info(
        "call_tools: run_id=%s session=%s tool_budget_used=%d/%d pending=%d tools=%s",
        run_id,
        session_id,
        len(tool_calls_log),
        limits.max_tool_calls,
        len(pending_tool_calls),
        pending_tool_names,
    )

    # Detect potential loops: if same tool pattern repeats 3+ times, warn
    loop_detected = False
    if len(tool_calls_log) >= 30:
        recent_names = [tc.get("name", "?") for tc in tool_calls_log[-30:]]
        # Check if last 10 tools == previous 10 tools == 10 before that
        chunk1 = tuple(recent_names[-10:])
        chunk2 = tuple(recent_names[-20:-10])
        chunk3 = tuple(recent_names[-30:-20])
        if chunk1 == chunk2 == chunk3:
            loop_detected = True
            log.warning(
                "call_tools: LOOP DETECTED - same tool pattern repeated 3x: %s",
                list(chunk1),
            )

    # Consecutive same-tool circuit breaker — kicks in earlier than
    # the whole-turn budget. Distinct-arg loops (`calc` with a fresh
    # expression each iteration) look like progress to the total-
    # budget guard but are runaway: nothing new is being retrieved,
    # just arithmetic the model could have batched.
    if len(tool_calls_log) >= limits.same_tool_streak and pending_tool_calls:
        first_pending_name = pending_tool_calls[0].get("name")
        recent_names = [tc.get("name") for tc in tool_calls_log[-limits.same_tool_streak :]]
        if first_pending_name and all(n == first_pending_name for n in recent_names):
            log.warning(
                "call_tools: consecutive %r streak %d — injecting finalize signal",
                first_pending_name,
                limits.same_tool_streak,
            )
            return {
                "messages": invalid_replies
                + _answer_all(
                    last_message.tool_calls,
                    f"You have called `{first_pending_name}` {limits.same_tool_streak} "
                    "times in a row without any other tool in between. "
                    "Stop calling this tool. Either batch remaining work into "
                    "one call (e.g. calc accepts a list of expressions) or write "
                    "the final answer now with what you already have.",
                )
            }

    # Loop protection: cap on total tool calls per turn.
    if len(tool_calls_log) >= limits.max_tool_calls:
        log.warning(
            "Tool-call budget exhausted (%d); injecting finalize signal.",
            len(tool_calls_log),
        )
        return {
            "messages": invalid_replies
            + _answer_all(
                last_message.tool_calls,
                "Tool budget exhausted for this turn. Produce a "
                "final answer with what you've already gathered "
                "and end the turn (no more tool calls).",
            )
        }

    with segment("host.citations"):
        known_documents = host.citations.known_documents(configurable)
    source_collector = SourceCollector(known_documents=known_documents, fmt=host.citations.format)
    if state.get("sources"):
        source_collector.add_explicit_sources(state["sources"], trusted=True)

    # Rebuild the per-session retrieved-context index so retrieval
    # tools dedup against everything fetched so far this session (a
    # re-fetch returns a reference instead of re-inlining the body).
    retrieved_ctx = RetrievedContext.from_state(state.get("retrieved_context"))

    # Calls finished before a pause in this batch; a resumed batch reuses
    # their results, sources and retrievals instead of running them again.
    progress = step_progress()
    done: dict = progress.setdefault("done", {})
    if progress.get("sources"):
        source_collector.add_explicit_sources(progress["sources"], trusted=True)
    if progress.get("retrieved_context"):
        retrieved_ctx = RetrievedContext.from_state(progress["retrieved_context"])
    # Pages whose tool result has been trimmed from the model's view are
    # not "above in the conversation" any more; let a repeat fetch return
    # them instead of a pointer to text the model can't see.
    with segment("engine.trim"):
        history = state.get("messages") or []
        fmt = host.citations.format
        retrieved_ctx.forget_labels(
            trimmed_page_headers(history, policy.trimmable, fmt)
            | labels_only_in_trimmed(history, policy.trimmable, fmt, retrieved_ctx.labels())
        )

    effort = (state.get("effort") or "thinking").lower()
    # Computed from the turn's earlier batches only, so a resume of this
    # node sees the same answer and re-raises the same confirmation.
    with segment("host.guard"):
        exposure = host.guard.exposure(
            state.get("tool_calls", []),
            configurable,
            state.get("messages") or [],
            content_seen=bool(state.get("content_seen")),
        )
    tool_request = ToolRequest(
        configurable=configurable,
        store=store,
        sources=source_collector,
        effort=effort,
        retrieved_context=retrieved_ctx,
        host=host,
        content_seen=bool(getattr(exposure, "tainted", False)),
        scratchpad=list(state.get("scratchpad") or []),
        open_modules=dict(state.get(OPEN_MODULES_KEY) or {}),
    )
    with segment("host.tools"):
        toolset = await build_toolset(host, tool_request, fresh=True)
    external = toolset.external
    available = list(toolset.tools)
    thread_id = str(configurable.get("thread_id") or "")
    if results is not None and thread_id and RECALL_TOOL not in {t.name for t in available}:
        available.append(make_recall_tool(results, thread_id, host.citations.format))
    available = selected(available, {RECALL_TOOL: RESULTS_MODULE, **toolset.modules}, configurable)
    tools_by_name = {t.name: t for t in available}
    question = question_of(state.get("messages") or [])
    guard_cache: dict = {}

    # Parent plan row for tool steps: latest in-progress plan row,
    # else the last plan row with an id. Tool calls nest under
    # that row in the rail.
    plan_rows = state.get("plan") or []
    parent_step_id: str | None = None
    for row in plan_rows:
        if not isinstance(row, dict):
            continue
        if (row.get("status") or "").lower() == "running" and row.get("id"):
            parent_step_id = row["id"]
    if parent_step_id is None:
        for row in reversed(plan_rows):
            if not isinstance(row, dict):
                continue
            if not row.get("id"):
                continue
            parent_step_id = row["id"]
            break

    async def sse_push(event: dict) -> None:
        emit_event(event)

    async def _emit_bare_step_start(
        step_id: str, tool_name: str, idx: int, label: str | None = None
    ) -> None:
        event = {
            "type": "step_start",
            "stepId": step_id,
            "stepType": "tool",
            "stepKey": tool_name,
            "index": idx,
        }
        if label is not None:
            event["label"] = label
        if parent_step_id:
            event["parentStepId"] = parent_step_id
        if assistant_message_id:
            event["messageId"] = str(assistant_message_id)
        await sse_push(event)

    async def _emit_bare_step_end(step_id: str, status: str) -> None:
        event = {
            "type": "step_end",
            "stepId": step_id,
            "stepType": "tool",
            "status": status,
        }
        if assistant_message_id:
            event["messageId"] = str(assistant_message_id)
        await sse_push(event)

    # Per-tool tool_status emission moves INTO the tool loop below
    # so each tool's rich label ("Search: 'termination clause'",
    # "Read Document 5 p.3, 7") drives the streaming header as it
    # starts running. Emitting once per BATCH with a coarse
    # "Searching documents…" left users staring at a generic
    # "Working" for whichever tool ran second, third, etc.
    repeat_free = policy.repeat_free - policy.pausing
    turn_calls: TurnCalls | None = None
    if repeat_free:
        hidden = {history[i].tool_call_id for i in trimmed_indexes(history, policy.trimmable, fmt)}
        turn_calls = TurnCalls.of(history, hidden)

    outputs: list = list(invalid_replies)
    completed_ids: list[str] = list(done)
    gates = []
    for tc in pending_tool_calls:
        name = tc["name"]
        if tools_by_name.get(name) and (host.guard.gated(name) or name in external):
            args = tc["args"] if isinstance(tc["args"], dict) else {}
            with segment("host.guard"):
                gate = host.guard.gate(name, args, exposure, outbound=name in external)
            if gate is not None:
                gates.append((tc["id"], gate))
    declined_results: dict[str, str] = {}
    approved_ids: set[str] = set()
    if gates:
        if len(gates) == 1:
            title, prompt, _ = gates[0][1]
        else:
            title = "Allow these actions?"
            prompt = "\n\n".join(f"{n}. {gate[1]}" for n, (_, gate) in enumerate(gates, 1))
        with segment("host.guard"), pause_scope("gate"):
            approved, reply = await host.guard.confirm(gates[0][0], title, prompt)
        if approved:
            approved_ids = {call_id for call_id, _ in gates}
        else:
            for call_id, (_, _, declined) in gates:
                declined_results[call_id] = declined + (f" Their answer: {reply}" if reply else "")

    def _start_job(_fn, _name, _args, job_id, step) -> tuple[str, bool]:
        started_jobs = progress.setdefault("jobs", [])
        open_count = len(state.get("jobs") or []) + len(started_jobs)
        if open_count >= limits.max_jobs:
            return (
                f"Not started: {open_count} background jobs are open, the most a chat may "
                "have. Wait for one to end, or run this one now, not in the background.",
                True,
            )

        async def body():
            with host.call_tags(
                configurable,
                session_id=session_id,
                run_id=run_id,
                user_id=configurable.get("user_id"),
                tool=_name,
            ):
                if step is None:
                    result = await _fn.ainvoke(_invocation(_fn, _name, _args, job_id))
                else:
                    async with step:
                        result = await _fn.ainvoke(_invocation(_fn, _name, _args, job_id))
            if isinstance(result, ToolMessage):
                result = result.content
            return result if isinstance(result, list) else str(result)

        current_jobs().start(
            job_id,
            _name,
            body,
            seconds=limits.job_seconds,
            stall_seconds=limits.tool_stall_seconds,
            sources=source_collector.get_all,
            tainted=_name in external or host.guard.is_content_tool(_name),
        )
        started_jobs.append(
            {
                "id": job_id,
                "name": _name,
                "label": host.tools.label(_name, _args),
                "external": _name in external,
            }
        )
        log.info("job_start job=%s tool=%s session=%s run=%s", job_id, _name, session_id, run_id)
        return STARTED.format(id=job_id), False

    async def _closed_tool(name: str) -> str:
        """``Unknown tool``, unless a closed deferred module has it: that opens (SPEC §27)."""
        find = getattr(host.tools, "deferred_module", None)
        found = await find(name, tool_request) if find is not None else None
        if found is None:
            return f"Unknown tool: {name}"
        module, offered = found
        opened = dict(progress.get(OPEN_MODULES_KEY, tool_request.open_modules))
        opened[module] = offered
        progress[OPEN_MODULES_KEY] = opened
        return OPENED_ON_CALL.format(tool=name, group=module)

    async def _execute(idx: int, tool_call: dict) -> tuple[Any, bool, str | None]:
        """Run one call with its status, step and heartbeat: ``(result, errored, declined)``."""
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_fn = tools_by_name.get(tool_name)
        tool_call_id = tool_call["id"]

        step_label = host.tools.label(tool_name, tool_args)

        # Update the streaming header with what THIS tool is doing.
        # Same rich label the rail row uses so the two surfaces
        # stay in sync. Loop-detected note prefixes the first
        # tool's status so the user sees the "taking longer than
        # expected" hint without a double-emission jump.
        header_text = step_label
        if loop_detected and idx == 0:
            header_text = f"Still working: {header_text}"
        tool_status_event = {
            "type": "tool_status",
            "text": f"⏳ {header_text}",
        }
        if parent_step_id:
            tool_status_event["stepId"] = parent_step_id
        if assistant_message_id:
            tool_status_event["messageId"] = str(assistant_message_id)
        await sse_push(tool_status_event)

        async def _run_tool(
            _fn=tool_fn,
            _name=tool_name,
            _args=tool_args,
            _idx=idx,
            _tc_id=tool_call_id,
        ):
            if not _fn:
                return (await _closed_tool(_name), True)
            with span("engine.tool", tool_name=_name, tool_call_id=_tc_id, tool_index=_idx):
                with pause_scope(_tc_id):
                    return await _run_tool_body(_fn, _name, _args, _idx, _tc_id)

        async def _run_tool_body(_fn, _name, _args, _idx, _tc_id):
            _t0 = time.perf_counter()
            _invoke_arg = _invocation(_fn, _name, _args, _tc_id)
            log.info(
                "tool_start tool=%s tool_call_id=%s idx=%d session=%s run=%s args_preview=%r",
                _name,
                _tc_id,
                _idx,
                session_id,
                run_id,
                str(_args)[:200],
            )
            try:
                with host.call_tags(
                    configurable,
                    session_id=session_id,
                    run_id=run_id,
                    user_id=configurable.get("user_id"),
                    tool=_name,
                ):
                    with segment(f"tool.{_name}"):
                        result = await watch_progress(
                            _fn.ainvoke(_invoke_arg), limits.tool_stall_seconds
                        )
                # InjectedToolCallId tools get their return wrapped in a
                # ToolMessage; unwrap so the coercion below sees content,
                # not a repr.
                if isinstance(result, ToolMessage):
                    result = result.content
                # A tool that returns a list of content parts (e.g.
                # ``read_page_images`` returning a text preamble +
                # image blocks) needs to reach the model AS a
                # list — str()-coercing would collapse it to a
                # Python repr and the pixels never make it through.
                # String returns keep the existing shape.
                if isinstance(result, list):
                    log.info(
                        "tool_done tool=%s duration_ms=%d result_kind=list "
                        "result_parts=%d errored=False session=%s run=%s idx=%d",
                        _name,
                        int((time.perf_counter() - _t0) * 1000),
                        len(result),
                        session_id,
                        run_id,
                        _idx,
                    )
                    return (result, False)
                result_str_local = str(result)
                log.info(
                    "tool_done tool=%s duration_ms=%d result_kind=str "
                    "result_len=%d errored=False session=%s run=%s idx=%d",
                    _name,
                    int((time.perf_counter() - _t0) * 1000),
                    len(result_str_local),
                    session_id,
                    run_id,
                    _idx,
                )
                return (result_str_local, False)
            except Pause:
                # The calls finished so far are in ``progress``; a resume
                # re-runs only this one.
                pending_ids_at_raise = [
                    tc["id"] for tc in pending_tool_calls if tc["id"] not in completed_ids
                ]
                log.info(
                    "call_tools: pause raised inside tool=%s "
                    "(tool_call_id=%s); completed=%d/%d pending_after_raise=%s",
                    _name,
                    _tc_id,
                    len(completed_ids),
                    len(pending_tool_calls),
                    pending_ids_at_raise,
                )
                raise
            except Exception as e:
                log.exception(
                    "tool_exec_failed tool=%s duration_ms=%d session=%s run=%s "
                    "parent_step=%s idx=%d args_preview=%r",
                    _name,
                    int((time.perf_counter() - _t0) * 1000),
                    session_id,
                    run_id,
                    parent_step_id,
                    _idx,
                    str(_args)[:200],
                )
                return (f"Error executing {_name}: {e}", True)

        tool_errored = False
        result_str = ""

        gated_result = declined_results.get(tool_call_id)

        if gated_result is not None:
            result_str = gated_result
        elif detached(policy.background, tool_fn, tool_args):
            step = None
            if run_id and tool_name not in policy.untracked:
                step = host.runs.tool_step(
                    run_id=str(run_id),
                    step_key=tool_name,
                    message_id=(str(assistant_message_id) if assistant_message_id else None),
                    sse_push=sse_push,
                    parent_step_id=parent_step_id,
                    label=step_label,
                )
            result_str, tool_errored = _start_job(tool_fn, tool_name, tool_args, tool_call_id, step)
        elif tool_name in policy.untracked or tool_name in policy.pausing:
            # Untracked tools own their own UI (rail rows, HITL
            # interrupt prompts) and don't represent work that
            # belongs in the step rail.
            result_str, tool_errored = await _run_tool()
        elif (
            step := (
                host.runs.tool_step(
                    run_id=str(run_id),
                    step_key=tool_name,
                    message_id=(str(assistant_message_id) if assistant_message_id else None),
                    sse_push=sse_push,
                    parent_step_id=parent_step_id,
                    label=step_label,
                )
                if run_id
                else None
            )
        ) is not None:
            tool_ran = False
            try:
                with segment_excluding("host.runs", "tool"):
                    async with step:
                        result_str, tool_errored = await _run_with_tool_heartbeat(
                            _run_tool,
                            header_text=header_text,
                            sse_push=sse_push,
                            step_id=parent_step_id,
                            message_id=assistant_message_id,
                            interval=limits.tool_heartbeat_seconds,
                        )
                        tool_ran = True
                        if tool_errored:
                            # Lets the step record the failure; the error text is the result.
                            raise _ToolFailed
            except _ToolFailed:
                pass
            except Pause:
                # A pause inside the tool is control flow, not a wrapper
                # failure: re-running the tool would repeat its side effects.
                raise
            except Exception:
                log.exception("tool step wrap failed for tool %s", tool_name)
                if not tool_ran:
                    result_str, tool_errored = await _run_tool()
        else:
            synth_id = str(_uuid.uuid4())
            await _emit_bare_step_start(synth_id, tool_name, idx, label=step_label)
            result_str, tool_errored = await _run_with_tool_heartbeat(
                _run_tool,
                header_text=header_text,
                sse_push=sse_push,
                step_id=parent_step_id,
                message_id=assistant_message_id,
                interval=limits.tool_heartbeat_seconds,
            )
            await _emit_bare_step_end(synth_id, "failed" if tool_errored else "completed")
        return result_str, tool_errored, gated_result

    # Calls of ``ToolPolicy.concurrent`` tools start together; the loop below
    # still takes their results in the model's order.
    started: dict[str, asyncio.Task] = {}
    if policy.concurrent and len(pending_tool_calls) > 1:
        keys: set[str] = set()
        for idx, tc in enumerate(pending_tool_calls):
            key = call_key(tc["name"], tc["args"])
            if (
                tc["name"] in policy.concurrent
                and tools_by_name.get(tc["name"])
                and not pauses(host, tc["name"])
                and tc["id"] not in done
                and tc["id"] not in declined_results
                and key not in keys
                and not (
                    turn_calls is not None
                    and tc["name"] in repeat_free
                    and turn_calls.earlier(tc["name"], tc["args"])
                )
            ):
                started[tc["id"]] = asyncio.create_task(_execute(idx, tc))
            keys.add(key)

    async def _batch() -> None:
        for idx, tool_call in enumerate(pending_tool_calls):
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_fn = tools_by_name.get(tool_name)
            tool_call_id = tool_call["id"]

            if tool_call_id in done:
                finished = done[tool_call_id]
                tool_calls_log.append(
                    {
                        "name": tool_name,
                        "args": tool_args,
                        "status": "failed" if finished["errored"] else "complete",
                    }
                )
                outputs.append(
                    ToolMessage(
                        content=finished["content"], name=tool_name, tool_call_id=tool_call_id
                    )
                )
                continue

            if (
                turn_calls is not None
                and tool_name in repeat_free
                and turn_calls.earlier(tool_name, tool_args)
            ):
                note = turn_calls.note(tool_name, tool_args)
                log.info(
                    "call_tools: repeat of %s answered with a note (session=%s)",
                    tool_name,
                    session_id,
                )
                tool_calls_log.append({"name": tool_name, "args": tool_args, "status": "complete"})
                outputs.append(ToolMessage(content=note, name=tool_name, tool_call_id=tool_call_id))
                completed_ids.append(tool_call_id)
                done[tool_call_id] = {"content": note, "errored": False}
                continue

            entry = {"name": tool_name, "args": tool_args, "status": "running"}
            if tool_call_id in approved_ids:
                entry["approved"] = True
            if tool_call_id in declined_results:
                entry["declined"] = True
            tool_calls_log.append(entry)

            task = started.pop(tool_call_id, None)
            result_str, tool_errored, gated_result = await (
                task if task is not None else _execute(idx, tool_call)
            )
            # The engine's own note, not the tool's output: nothing to guard.
            started_job = any(j["id"] == tool_call_id for j in progress.get("jobs") or [])

            if tool_fn and gated_result is None and not started_job:
                with segment("host.guard"):
                    result_str = await asyncio.to_thread(
                        host.guard.wrap,
                        tool_name,
                        result_str,
                        external=tool_name in external,
                        configurable=configurable,
                        cache=guard_cache,
                    )

            outputs.append(
                ToolMessage(
                    content=result_str,
                    name=tool_name,
                    tool_call_id=tool_call_id,
                )
            )
            completed_ids.append(tool_call_id)
            if results is not None and thread_id and outputs[-1].name != RECALL_TOOL:
                if await _store_result(
                    host,
                    results,
                    thread_id,
                    outputs[-1],
                    tool_args,
                    question,
                    configurable,
                ):
                    outputs[-1] = _condensed(host, outputs[-1])

            if tool_fn:
                # Source extractors expect a string. When a tool
                # returned multimodal content parts (list), pull the
                # text portion out for regex-based citation extraction;
                # image blocks carry no citations by definition.
                source_text = (
                    result_str
                    if isinstance(result_str, str)
                    else "\n".join(
                        part.get("text", "")
                        for part in result_str
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                )
                with segment("engine.citations"):
                    source_collector.extract_document_sources(source_text)
                    if tool_name in policy.web_sources:
                        source_collector.extract_web_sources(source_text)

            entry["status"] = "failed" if tool_errored else "complete"
            if turn_calls is not None and not tool_errored:
                turn_calls.add(tool_name, tool_args, tool_call_id)
            done[tool_call_id] = {"content": outputs[-1].content, "errored": tool_errored}
            if not tool_errored and (
                host.guard.is_content_tool(tool_name) or tool_name in external
            ):
                progress["content_seen"] = True
            progress["sources"] = source_collector.get_all()
            progress["retrieved_context"] = retrieved_ctx.serialize()
            save_progress_now()

    try:
        await _batch()
    finally:
        for task in started.values():
            task.cancel()
        # Their step rows are written before the step ends, not after the run.
        await asyncio.gather(*started.values(), return_exceptions=True)

    update = {
        "messages": outputs,
        "sources": source_collector.get_all(),
        "retrieved_context": retrieved_ctx.serialize(),
        "tool_calls": tool_calls_log,
        "content_seen": exposure.tainted
        or bool(progress.get("content_seen"))
        or any(
            entry.get("status") == "complete"
            and (
                host.guard.is_content_tool(str(entry.get("name") or ""))
                or entry.get("name") in external
            )
            for entry in tool_calls_log
            if isinstance(entry, dict)
        ),
        "needs_human_input": False,
        "human_input_request": {},
        "human_feedback": {},
        "finished": any(
            isinstance(m, ToolMessage)
            and m.name in policy.terminal
            and not done.get(m.tool_call_id, {}).get("errored")
            for m in outputs
        ),
    }
    if progress.get("jobs") or progress.get("stopped_jobs"):
        update["jobs"] = listed_jobs(state, progress)
    if "scratchpad" in progress:
        update["scratchpad"] = scratchpad.marked(
            progress["scratchpad"], progress.get("noted") or [], update["content_seen"]
        )
    if OPEN_MODULES_KEY in progress:
        update[OPEN_MODULES_KEY] = progress[OPEN_MODULES_KEY]
    return update


def create_agent_runtime(
    threads: ThreadStore,
    *,
    host: EngineHost,
    store=None,
    results: ResultStore | None = None,
    owner: str | None = None,
    lease_seconds: float = 30.0,
    side_work: SideWork | None = None,
) -> AgentRuntime:
    """The agent for ``host``, keeping thread state in ``threads``.

    ``owner`` names this runtime in the run records and its lease (a host and
    process id by default). Processes sharing ``threads`` must call
    ``await runtime.start()``: a runtime is alive to the others only while it
    renews its lease.

    ``store`` is handed to the host's tools, prompts and memory; the engine
    itself never reads it. With ``results``, large tool results are kept
    there and leave the conversation as references (``agentruntime.results``);
    the host's digests of them run in the background, and the run waits for them.
    """

    async def agent(state: ChatState, config):
        return await agent_node(state, config, host=host, store=store, results=results)

    async def compact(state: ChatState, config) -> dict:
        return await compact_messages(state, config, host=host, store=store, results=results)

    async def enhancer_propose(state: ChatState, config):
        if enhancing_ahead():
            return {}
        return await prompt_enhancer_propose(
            state, config, enhancer=host.enhancer, classifier=host.classifier
        )

    async def pending_messages(state: ChatState, config):
        return await consume_pending(state, config, host=host, results=results, inbox=threads)

    async def tools(state: ChatState, config):
        return await call_tools(state, config, host=host, store=store, results=results)

    def route_limits(config) -> EngineLimits:
        limits = host.limits_for(config.get("configurable") or {})
        return limits if results is not None else replace(limits, compact_now_tokens=None)

    def after_consume_pending(state: ChatState, config) -> str:
        route = route_after_consume_pending(
            state,
            config,
            can_enhance=host.enhancer is not None,
            limits=route_limits(config),
        )
        return "prompt_enhancer_propose" if route == "enhance" else route

    def after_agent(state: ChatState, config) -> str:
        if (state.get("prompt_enhancement") or {}).get("status") == "pending":
            return "prompt_enhancer_ask"
        route = route_after_agent(state, config)
        return {"tools": "tools", "end": END}[route]

    def on_new_turn(
        values: dict, unfinished_step: str | None, progress: dict, input: dict | None = None
    ) -> None:
        values["messages"] = _start_new_turn(
            list(values.get("messages") or []),
            unfinished_step,
            progress,
            host.tools.policy.pausing,
            CUT_OFF_DELIVERY_NOTE if (input or {}).get("deliveries") else CUT_OFF_NOTE,
        )
        if unfinished_step == "tools" and progress.get("content_seen"):
            values["content_seen"] = True
        if unfinished_step == "tools" and (progress.get("jobs") or progress.get("stopped_jobs")):
            # Started by the abandoned step: their results still come.
            values["jobs"] = listed_jobs(values, progress)
        if unfinished_step == "tools" and OPEN_MODULES_KEY in progress:
            values[OPEN_MODULES_KEY] = progress[OPEN_MODULES_KEY]
        if unfinished_step == "tools" and "scratchpad" in progress:
            values["scratchpad"] = scratchpad.marked(
                progress["scratchpad"],
                progress.get("noted") or [],
                bool(values.get("content_seen") or progress.get("content_seen")),
            )

    def after_done(values: dict, config: dict) -> None:
        if not host.turn_hooks:
            return
        turn = finished_turn(host, values, config)
        if turn is None:
            return
        writer = usage_writer(host, turn.configurable)
        for hook in host.turn_hooks:
            if runtime.side_work is not None:
                runtime.side_work.add(
                    SideJob(
                        type(hook).__name__,
                        turn.thread_id,
                        lambda hook=hook: hook.after_turn(turn),
                        drop_when_superseded=bool(getattr(hook, "drop_when_superseded", False)),
                        writer=writer,
                    )
                )
            else:
                runtime.detach(lambda hook=hook: hook.after_turn(turn), writer=writer)

    async def prewarm(values: dict, config: dict) -> bool:
        return await _prewarm_thread(values, config, host=host, store=store, results=results)

    def spend(configurable: dict, owner: dict) -> RunSpend | None:
        limit = run_limit(configurable, host.limits.max_run_usd)
        if limit is None:
            return None
        return RunSpend(limit, host.prices, host.price_aliases, owner)

    runtime = AgentRuntime(
        threads=threads,
        steps={
            "consume_pending": pending_messages,
            "check_pending": pending_messages,
            "prompt_enhancer_propose": enhancer_propose,
            "prompt_enhancer_ask": prompt_enhancer_ask,
            "compact": compact,
            "agent": agent,
            "tools": tools,
        },
        routes={
            "consume_pending": after_consume_pending,
            "prompt_enhancer_propose": lambda state, config: "prompt_enhancer_ask",
            "prompt_enhancer_ask": lambda state, config: should_compact(
                state, route_limits(config)
            ),
            "compact": lambda state, config: "agent",
            "agent": after_agent,
            "tools": lambda state, config: END if state.get("finished") else "check_pending",
            "check_pending": lambda state, config: route_after_check_pending(
                state, route_limits(config)
            ),
        },
        start="consume_pending",
        max_steps=host.limits.max_steps,
        on_new_turn=on_new_turn,
        inbox_step="check_pending",
        max_run_seconds=host.limits.max_run_seconds,
        owner=owner,
        lease_seconds=lease_seconds,
        after_done=after_done,
        shared_model=host.limits.shared_model,
        side_work=side_work,
        prewarm=prewarm,
        spend=spend,
    )
    return runtime


async def _prewarm_thread(
    values: dict, config: dict, *, host: EngineHost, store, results: ResultStore | None
) -> bool:
    """Send the request a new turn of this thread would start with, up to its message (SPEC §22)."""
    prewarm = getattr(host.models, "prewarm", None)
    if prewarm is None:
        return False
    configurable = dict(config.get("configurable") or {})
    messages = list(values.get("messages") or [])
    if results is not None and messages:
        upcoming = HumanMessage(content="", id=f"prewarm-{_uuid.uuid4()}")
        update = await start_turn(values, [*messages, upcoming], host, configurable, results)
        replaced = {m.id: m for m in update.get("messages") or []}
        if replaced:
            messages = [replaced.get(m.id, m) for m in messages]
    request = await prewarm_request(
        values, messages, configurable, host=host, store=store, results=results
    )
    await prewarm(request["model_id"], request["effort"], request["messages"], request["tools"])
    return True


def finished_turn(host: EngineHost, values: dict, config: dict) -> FinishedTurn | None:
    """The turn a run finished, for the turn hooks; None when it ended without an answer."""
    messages = list(values.get("messages") or [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        return None
    answer = message_text(last.content)
    asked: list[str] = []
    for message in reversed(messages[:-1]):
        if isinstance(message, AIMessage) and not message.tool_calls:
            break
        if isinstance(message, HumanMessage):
            asked.append(message_text(message.content))
        elif isinstance(message, AIMessage) and not answer.strip():
            answer = message_text(message.content)
    if not answer.strip():
        return None
    configurable = dict((config or {}).get("configurable") or {})
    try:
        content_seen = bool(
            host.guard.exposure(
                values.get("tool_calls") or [],
                configurable,
                messages,
                content_seen=bool(values.get("content_seen")),
            ).tainted
        )
    except Exception:
        log.exception(
            "turn hooks: exposure failed; counting the turn as having read outside content"
        )
        content_seen = True
    return FinishedTurn(
        thread_id=str(configurable.get("thread_id") or ""),
        run_id=str(configurable.get("run_id") or ""),
        turn=int(values.get("turn") or 0),
        question="\n\n".join(reversed(asked)),
        answer=answer,
        content_seen=content_seen,
        configurable=configurable,
    )


_usage_writer = usage_writer


def _start_new_turn(
    messages: list,
    unfinished_step: str | None,
    progress: dict,
    pausing_tools: frozenset[str],
    cut_off: str = CUT_OFF_NOTE,
) -> list:
    """Close out what the previous run left unfinished before a new user message lands.

    A pause the user answered with a new message instead, or a run that was
    stopped or failed, is abandoned: the calls its batch already finished keep
    their real results, the rest get a placeholder, and the turn ends with a
    note that it was cut off, so the model answers the new message.
    """
    if unfinished_step == "tools" and messages:
        last = messages[-1]
        names = (
            {tc["id"]: tc.get("name") or "unknown" for tc in tool_calls_of(last)}
            if isinstance(last, AIMessage)
            else {}
        )
        for call_id, finished in (progress.get("done") or {}).items():
            if call_id in names:
                messages.append(
                    ToolMessage(
                        content=finished["content"], name=names[call_id], tool_call_id=call_id
                    )
                )
    messages = sanitize_tool_pairs(messages, pausing_tools=pausing_tools)
    if unfinished_step is not None and messages:
        messages.append(AIMessage(content=cut_off))
    return with_ids(messages)
