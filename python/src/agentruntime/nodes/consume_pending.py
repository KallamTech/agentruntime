"""Drain the per-run interrupt queue + freeze effort mode on state."""

import asyncio
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)

from agentruntime.aux_model import message_text
from agentruntime.citations import SourceCollector
from agentruntime.compaction import total_tokens
from agentruntime.context import ENGINE_KEYS
from agentruntime.host import EngineHost, Route
from agentruntime.jobs import current_jobs, delivered_message
from agentruntime.results import ResultStore, evict, put_away_args, text_of
from agentruntime.retrieved_context import RetrievedContext
from agentruntime.routing import resolve_effort
from agentruntime.runtime import (
    current_owner,
    forget_toolsets,
    inbox_taken,
    inbox_waiting,
    run_local,
)
from agentruntime.state import ChatState
from agentruntime.streaming import emit_event, usage_tagged
from agentruntime.threads import ThreadStore
from agentruntime.tool_result_stubs import labels_gone

log = logging.getLogger(__name__)


# Fields cleared when a new user turn starts (last message = HumanMessage).
# Values are the "empty" state the next turn should start from. Add a new
# per-turn cache here rather than scattering ``base_update["…"] = …`` lines
# through the node body.
_NEW_TURN_RESET: dict = {
    "tool_calls": [],
    "system_prompt_stable": None,
    "memory_context_stable": None,
    "scratchpad_stable": None,
    "context_line_stable": None,
    "prompt_enhancement": {},
    "cold_fold": False,
    "routed_effort": None,
}


async def _ask_router(
    host: EngineHost, message, requested: str, configurable: dict
) -> Route | None:
    """The router's answer for the turn's message, or None when it gave none in time (SPEC §18.1)."""
    try:
        with usage_tagged("turn_router"):
            return await asyncio.wait_for(
                host.router.route(message_text(message.content), requested, configurable),
                host.limits.route_seconds,
            )
    except Exception:
        log.warning("consume_pending: router failed; the requested effort stands", exc_info=True)
        return None


def apply_route(route: Route | None, requested: str, configurable: dict) -> dict:
    """Take the router's answer: the turn's effort, and the state keys it sets."""
    if route is None:
        return {}
    effort = resolve_effort({"effort": route.effort})
    configurable["effort"] = effort
    if effort != requested:
        emit_event({"type": "effort_routed", "requested": requested, "effort": effort})
    update: dict = {"routed_effort": effort, "effort": effort}
    if route.rewrite in ("no", "maybe"):
        update["prompt_enhancement"] = {"gate": route.rewrite}
    return update


@dataclass
class RouteAhead:
    """What the turn's first model call is waiting on (route ahead): the router, then the enhancer."""

    requested: str
    routed: asyncio.Task
    # The enhancer's step, run once the router has answered; None when it doesn't run this turn.
    enhanced: asyncio.Task | None = None


# Route ahead: the model call's reply waits for this; False means the router changed the effort.
route_hold: ContextVar[asyncio.Future | None] = ContextVar("agentruntime_route_hold", default=None)


async def _enhance_ahead(host: EngineHost, state: ChatState, config, routed: asyncio.Task) -> dict:
    """The enhancer's step on the turn's message, with the router's rewrite answer as its gate."""
    from agentruntime.nodes.prompt_enhancer import prompt_enhancer_propose

    route = await routed
    rewrite = route.rewrite if route is not None else None
    gate = {"gate": rewrite} if rewrite in ("no", "maybe") else {}
    return await prompt_enhancer_propose(
        {**state, "prompt_enhancement": gate},
        config,
        enhancer=host.enhancer,
        classifier=host.classifier,
    )


def enhancing_ahead() -> bool:
    """The enhancer's step runs ahead with the router: the graph's own step leaves it alone."""
    local = run_local()
    ahead = local.get("route_ahead") if local is not None else None
    return ahead is not None and ahead.enhanced is not None


def take_route_ahead() -> RouteAhead | None:
    """The run's pending route, once: the agent step that holds its first call for it takes it."""
    local = run_local()
    return local.pop("route_ahead", None) if local is not None else None


def _cache_ttl(host: EngineHost, model_id: str) -> float | None:
    ttl_of = getattr(host.models, "cache_ttl_seconds", None)
    ttl = ttl_of(model_id) if ttl_of else None
    return host.limits.rest_after_seconds if ttl is None else ttl


def _is_cold(state: ChatState, host: EngineHost, configurable: dict, idle: float | None) -> bool:
    """The prompt cache of the previous call is gone (expired, or another model now)."""
    if idle is None:
        return False
    model_id = host.models.model_id(configurable)
    switched = bool(state.get("last_model_id")) and state.get("last_model_id") != model_id
    ttl = _cache_ttl(host, model_id)
    return switched or (ttl is not None and idle >= ttl)


async def start_turn(
    state: ChatState,
    messages: list,
    host: EngineHost,
    configurable: dict,
    results: ResultStore | None,
) -> dict:
    """At a new turn: put away the long arguments of earlier turns' calls; on a cold turn (or
    past a set window), replace earlier results by references (SPEC §8).

    A cold turn whose history is still large is also folded.
    """
    last_call = state.get("last_model_call_at")
    idle = time.time() - last_call if last_call else None
    update: dict = {"turn_idle_seconds": idle, "turn_evicted": 0}
    thread_id = configurable.get("thread_id")
    if results is None or not thread_id or len(messages) < 2:
        return update
    limits = host.limits
    calls: list = []
    if limits.put_away_args_from_chars is not None:
        try:
            calls = await put_away_args(
                messages,
                results=results,
                thread_id=str(thread_id),
                min_chars=limits.put_away_args_from_chars,
            )
        except Exception:
            log.exception(
                "consume_pending: putting away calls' arguments failed; keeping them in the "
                "conversation"
            )
            calls = []
    with_calls = _replace_by_id(messages, calls) if calls else messages
    evicted = await _evict_results(
        state, with_calls, host, configurable, results, str(thread_id), idle
    )
    if not calls and evicted is None:
        return update
    if evicted is None:
        update.update(messages=calls)
        return update
    replaced, context, cold = evicted
    after = _replace_by_id(with_calls, replaced)
    replaced_ids = {m.id for m in replaced}
    update.update(
        messages=[m for m in calls if m.id not in replaced_ids] + replaced,
        retrieved_context=context,
        turn_evicted=len(replaced),
        cold_fold=cold
        and limits.rest_compact_tokens is not None
        and total_tokens(after) > limits.rest_compact_tokens,
    )
    return update


def _replace_by_id(messages: list, replaced: list) -> list:
    by_id = {m.id: m for m in replaced}
    return [by_id.get(m.id, m) for m in messages]


async def _evict_results(
    state: ChatState,
    messages: list,
    host: EngineHost,
    configurable: dict,
    results: ResultStore,
    thread_id: str,
    idle: float | None,
) -> tuple[list, dict, bool] | None:
    """On a cold turn (or past a set window), earlier results' references; None when none are
    replaced."""
    cold = _is_cold(state, host, configurable, idle)
    limits, fmt = host.limits, host.citations.format
    turns = 1 if cold else limits.result_window_turns
    if turns is None:
        return None
    try:
        replaced, gone_headers = await evict(
            messages,
            results=results,
            thread_id=thread_id,
            turns=turns,
            keep=host.tools.policy.pausing,
            min_chars=limits.store_results_from_chars,
            fmt=fmt,
            preview=host.digester is None,
        )
    except Exception:
        log.exception("consume_pending: storing results failed; keeping them in the conversation")
        return None
    if not replaced:
        return None
    by_id = {m.id: m for m in replaced}
    after = [by_id.get(m.id, m) for m in messages]
    context = RetrievedContext.from_state(state.get("retrieved_context"))
    visible = [
        text_of(m.content) for m in after if isinstance(m, ToolMessage) and m.id not in by_id
    ]
    gone = [text_of(m.content) for m in messages if m.id in by_id]
    context.forget_labels(gone_headers | labels_gone(context.labels(), gone, visible))
    log.info(
        "consume_pending: %s turn (%s s idle), %d result(s) stored and replaced by references",
        "cold" if cold else "warm",
        None if idle is None else int(idle),
        len(replaced),
    )
    return replaced, context.serialize(), cold


async def consume_pending(
    state: ChatState,
    config,
    *,
    host: EngineHost,
    results: ResultStore | None = None,
    inbox: ThreadStore | None = None,
) -> dict:
    """Drain the thread's inbox into ``state.messages``.

    Used both pre-run (first node) and as an in-flight seam between
    ``tools`` and ``agent``. Each pending entry becomes a
    ``HumanMessage`` so the model incorporates late user input on its
    next model call.

    Also freezes the per-turn ``effort`` mode on state so routing
    functions can dispatch without re-reading the configurable. We do
    this here (not in a separate node) because consume_pending is the
    first node every turn enters.

    Resets per-turn tool-call budget when a new turn begins — detected
    by the last message being a HumanMessage.

    The inbox is the thread store's (``ThreadStore.take``); any process can
    add to it while the run works.
    """
    configurable = config.get("configurable", {}) if config else {}
    run_id = configurable.get("run_id")

    # Reset per-turn state when starting a new turn. A new turn is
    # signaled by the last message being a HumanMessage (user sent a
    # fresh prompt). Mid-turn re-entries (after tools node) have
    # ToolMessages at the tail and skip this reset.
    # Note: only the per-turn caches reset — sources, subgraph_research,
    # and retrieved_context persist across turns as accumulated context.
    messages = state.get("messages") or []
    started_with = list(state.get("deliveries") or [])
    new_turn = bool(started_with) or (bool(messages) and isinstance(messages[-1], HumanMessage))
    routed: dict = {}
    if new_turn and not started_with and host.router is not None:
        requested = resolve_effort(configurable)
        local = run_local()
        if local is not None and host.limits.route_ahead:
            features = configurable.get("features") or {}
            asking = asyncio.create_task(_ask_router(host, messages[-1], requested, configurable))
            enhancing = None
            if host.enhancer is not None and features.get("prompt_enhancer"):
                enhancing = asyncio.create_task(_enhance_ahead(host, state, config, asking))
            local["route_ahead"] = RouteAhead(requested, asking, enhancing)
        else:
            route = await _ask_router(host, messages[-1], requested, configurable)
            routed = apply_route(route, requested, configurable)
    elif not new_turn and state.get("routed_effort"):
        configurable["effort"] = state["routed_effort"]

    # Set on every entry (also as check_pending between batches); same value each time.
    effort = resolve_effort(configurable)
    base_update: dict = {"effort": effort}
    if started_with:
        base_update["deliveries"] = []
    if new_turn:
        base_update.update(_NEW_TURN_RESET)
        base_update.update(routed)
        if not started_with:
            base_update["turn"] = int(state.get("turn") or 0) + 1
        host.tools.new_turn(configurable)
        base_update.update(await start_turn(state, messages, host, configurable, results))

    new_messages: list[BaseMessage] = await _finished_jobs(state, host, configurable, base_update)
    if new_messages:
        jobs = [
            {"id": m.additional_kwargs["job_id"], "ok": not m.additional_kwargs["job_failed"]}
            for m in new_messages
            if isinstance(m, ToolMessage)
        ]
        emit_event({"type": "job_delivered", "runId": run_id, "jobs": jobs})

    thread_id = configurable.get("thread_id")
    items: list[dict] = []
    if inbox is not None and thread_id and inbox_waiting():
        items = await inbox.take(str(thread_id), run_id and str(run_id), current_owner())
        inbox_taken()

    delivered: list[dict] = []
    handed_in: list[dict] = []
    seen_deliveries = {m.additional_kwargs.get("delivery_id") for m in messages} - {None}
    for entry in [*started_with, *items]:
        if isinstance(entry.get("delivery"), dict):
            if entry.get("id") in seen_deliveries:
                continue
            seen_deliveries.add(entry.get("id"))
            new_messages += await _delivery(entry, host, configurable, base_update)
            handed_in.append({"id": entry.get("id"), "name": entry["delivery"]["name"]})
            continue
        text = entry.get("message")
        if not isinstance(text, str) or not text.strip():
            continue
        host_keys = {
            k: v for k, v in (entry.get("configurable") or {}).items() if k not in ENGINE_KEYS
        }
        if host_keys:
            configurable.update(host_keys)
            forget_toolsets()
        message_id = entry.get("chat_message_id")
        new_messages.append(
            HumanMessage(
                content=text,
                additional_kwargs={"message_id": str(message_id)} if message_id else {},
            )
        )
        delivered.append(
            {"interruptId": entry.get("id"), "chatMessageId": entry.get("chat_message_id")}
        )

    if host.saved_keys:
        base_update["host_keys"] = {
            k: configurable[k] for k in host.saved_keys if k in configurable
        }

    if not new_messages:
        return base_update

    if handed_in:
        emit_event({"type": "delivered", "runId": run_id, "deliveries": handed_in})
    if delivered:
        # The stream owner splits the assistant bubble on this event so the
        # transcript reads: text so far → user message → the rest.
        emit_event({"type": "user_message_delivered", "runId": run_id, "delivered": delivered})

    log.info(
        "Consumed %d pending message(s) for run_id=%s",
        len(new_messages),
        run_id,
    )
    earlier = list(base_update.get("messages", []))
    if new_turn and not started_with:
        # Sent before this turn's message (left by a run that paused, failed or
        # stopped): they go before it, in the order they arrived.
        turn = messages[-1]
        moved = turn.model_copy(update={"id": None})
        return {
            **base_update,
            "messages": [*earlier, RemoveMessage(id=turn.id), *new_messages, moved],
        }
    return {**base_update, "messages": [*earlier, *new_messages]}


async def _finished_jobs(
    state: ChatState, host: EngineHost, configurable: dict, update: dict
) -> list[BaseMessage]:
    """Messages with the results of the thread's jobs that ended; ``update`` drops them
    from the open jobs and takes their sources."""
    listed = state.get("jobs") or []
    jobs = current_jobs()
    finished = jobs.take(listed) if jobs is not None else []
    if not finished:
        return []
    ended = {f.id for f in finished}
    update["jobs"] = [job for job in listed if job.get("id") not in ended]
    external = {job.get("id") for job in listed if job.get("external")}
    labels = {job.get("id"): job.get("label") for job in listed}
    policy = host.tools.policy
    sources = SourceCollector(
        known_documents=host.citations.known_documents(configurable), fmt=host.citations.format
    )
    sources.add_explicit_sources(state.get("sources") or [], trusted=True)
    messages: list[BaseMessage] = []
    for done in finished:
        sources.add_explicit_sources(done.sources, trusted=True)
        content = done.content
        if isinstance(content, str) and not done.errored:
            sources.extract_document_sources(content)
            if done.name in policy.web_sources:
                sources.extract_web_sources(content)
        content = await _wrapped(host, done.name, content, done.id in external, configurable)
        if done.content_seen:
            update["content_seen"] = True
        # A call/result pair in the job's tool's name: models take a tool result as
        # something the user hasn't seen, and as data, not the user's words.
        call_id = f"{done.id}_result"
        messages += [
            AIMessage(
                content="",
                tool_calls=[{"id": call_id, "name": done.name, "args": {"job": done.id}}],
                additional_kwargs={"job_id": done.id},
            ),
            ToolMessage(
                content=delivered_message(replace(done, content=content), labels.get(done.id)),
                name=done.name,
                tool_call_id=call_id,
                additional_kwargs={"job_id": done.id, "job_failed": done.errored},
            ),
        ]
        log.info("job %s (%s) delivered errored=%s", done.id, done.name, done.errored)
    update["sources"] = sources.get_all()
    return messages


async def _delivery(entry: dict, host: EngineHost, configurable: dict, update: dict) -> list:
    """A ``delivery`` entry as a call/result pair in its tool's name, through the guard."""
    delivery = entry["delivery"]
    name = str(delivery["name"])
    external = bool(delivery.get("external"))
    content = await _wrapped(host, name, delivery.get("content") or "", external, configurable)
    if external:
        update["content_seen"] = True
    call_id = f"{entry.get('id')}_delivery"
    meta = {"delivery_id": entry.get("id")}
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": name, "args": dict(delivery.get("args") or {})}],
            additional_kwargs=meta,
        ),
        ToolMessage(content=content, name=name, tool_call_id=call_id, additional_kwargs=meta),
    ]


async def _wrapped(host: EngineHost, name: str, content, external: bool, configurable: dict):
    """``content`` through the guard as that tool's output; text parts of a list each."""

    async def wrap(text: str) -> str:
        return await asyncio.to_thread(
            host.guard.wrap, name, text, external=external, configurable=configurable, cache={}
        )

    if isinstance(content, str):
        return await wrap(content)
    if isinstance(content, list):
        return [
            (
                {**part, "text": await wrap(part["text"])}
                if isinstance(part, dict) and part.get("type") == "text"
                else part
            )
            for part in content
        ]
    return content
