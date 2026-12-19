"""Compaction node — drop old messages, absorb their gist into host memory."""

import logging

from langchain_core.messages import RemoveMessage

from agentruntime.compaction import (
    COMPACT_GIVE_UP_AFTER,
    COMPACT_RETRY_AFTER_MESSAGES,
    _count_text,
    current_turn,
    find_cut_point,
    total_tokens,
    turn_start,
)
from agentruntime.host import EngineHost
from agentruntime.modules import OPEN_MODULES_KEY, still_open
from agentruntime.profiling import segment
from agentruntime.results import ResultStore, StoredResult
from agentruntime.retrieved_context import RetrievedContext
from agentruntime.state import ChatState
from agentruntime.streaming import emit_live_progress, emit_live_progress_done
from agentruntime.summary import transcript, transcript_whole

log = logging.getLogger(__name__)


def summary_parts(dropped: list, budget: int | None) -> list[list]:
    """The dropped messages in order, in parts whose transcript (SPEC §15) is at most ``budget``
    tokens, so each summary call fits the model's window (a smaller model plugged in after a
    larger one leaves more than it can read at once). A message larger than that alone is a part
    of its own; no budget: one part."""
    if budget is None or not dropped:
        return [dropped]
    parts: list[list] = []
    part: list = []
    used = 0
    for message in dropped:
        size = _count_text(transcript([message]))
        if part and used + size > budget:
            parts.append(part)
            part, used = [], 0
        part.append(message)
        used += size
    parts.append(part)
    return parts


def part_budget(window: int | None, summary: str) -> int | None:
    """The most transcript tokens one summary call takes: half the window less the current
    summary, at least an eighth of the window; None without a window."""
    if not window or window <= 0:
        return None
    return max(window // 8, window // 2 - _count_text(summary))


async def _keep_dropped(
    results: ResultStore, thread_id: str, dropped: list, batch: int
) -> str | None:
    """The dropped messages, whole, as one stored result; its ref, or None when it couldn't be
    saved."""
    ref = f"compacted-{batch}"
    try:
        await results.save(
            thread_id,
            StoredResult(ref=ref, tool="compaction", args={}, content=transcript_whole(dropped)),
        )
    except Exception:
        log.exception("compact: keeping the dropped messages failed")
        return None
    return ref


async def compact_messages(
    state: ChatState, config, *, host: EngineHost, store, results: ResultStore | None = None
) -> dict:
    """Drop old messages and absorb their gist into the host's memory.

    Triggered by :func:`agentruntime.routing.should_compact` when the window
    exceeds the token threshold. We:

    1. Find a tool-pair-safe cut: a HumanMessage, or an AIMessage after a
       completed tool exchange. A cut inside a turn keeps the user message
       that opened the turn, so the model never sees tool calls without
       the question they answer.
    2. Hand everything before the cut, plus ``subgraph_research``, to
       ``host.memory.absorb`` *before* removing it.
    3. If the host could not save the result, skip the removals so the
       absorbed batch isn't lost.
    4. Emit ``RemoveMessage`` ops so the state reducer drops the
       messages from state, and clear ``subgraph_research`` (it has been
       folded into memory).
    """
    messages = list(state.get("messages") or [])
    cold = bool(state.get("cold_fold"))
    limits = host.limits_for((config or {}).get("configurable") or {})
    keep = limits.rest_keep_tokens if cold else limits.keep_tokens
    cleared = {"cold_fold": False} if cold else {}
    with segment("engine.compaction"):
        cut = find_cut_point(messages, keep_token_budget=keep)
    if cut <= 0:
        # No safe cut — neither the live_progress chip nor the done
        # event ever fires for this branch. The chip-on / chip-off
        # invariant only applies once the user can see the chip.
        return {"messages": [], **cleared}

    anchor = turn_start(messages, cut)
    dropped = [m for k, m in enumerate(messages[:cut]) if k != anchor]
    configurable = config.get("configurable", {}) if config else {}

    # Absorbing can take 3-8s on a large dropped batch. Surface a chip so
    # the UI shows progress instead of dead air. The ``try/finally`` below
    # makes the chip-off structural.
    emit_live_progress(
        current=0,
        total=len(dropped),
        text=f"Compacting earlier turns ({len(dropped)} messages)…",
        can_cancel=False,
    )

    try:
        summarized: dict = {}
        saved = True
        written = ""
        if host.summarizer is not None:
            try:
                window_of = getattr(host.models, "context_window", None)
                window = window_of(host.models.model_id(configurable)) if window_of else None
                summary = str(state.get("summary") or "")
                parts = summary_parts(dropped, part_budget(window, summary))
                done = k = 0
                while parts:
                    part = parts[0]
                    total = k + len(parts)
                    if total > 1:
                        emit_live_progress(
                            current=k,
                            total=total,
                            text=f"Compacting earlier turns (part {k + 1} of {total})…",
                            can_cancel=False,
                        )
                    with segment("host.summarizer"):
                        summary = await host.summarizer.summarize(summary, part, configurable)
                    if not summary:
                        break
                    written = summary
                    done += len(part)
                    k += 1
                    rest = dropped[done:]
                    parts = summary_parts(rest, part_budget(window, summary)) if rest else []
            except Exception:
                log.exception("compact: summarizer raised")
                summary = None
            saved = bool(summary)
            summarized = {"summary": summary}
        if saved:
            try:
                with segment("host.memory"):
                    saved = await host.memory.absorb(
                        configurable, store, dropped, list(state.get("subgraph_research") or [])
                    )
            except Exception:
                log.exception("compact: memory absorb raised")
                saved = False
        failures = int(state.get("compact_failures") or 0)
        if not saved:
            thread_id = configurable.get("thread_id")
            batch = int(state.get("compacted_kept") or 0) + 1
            kept = (
                await _keep_dropped(results, str(thread_id), dropped, batch)
                if (
                    failures >= COMPACT_GIVE_UP_AFTER
                    or (
                        limits.compact_now_tokens is not None
                        and total_tokens(messages) >= limits.compact_now_tokens
                    )
                )
                and results is not None
                and thread_id
                else None
            )
            if kept is None:
                log.warning(
                    "compact: summary or memory not saved; keeping the messages and retrying "
                    "after %d more messages",
                    COMPACT_RETRY_AFTER_MESSAGES,
                )
                return {
                    "messages": [],
                    "compact_retry_at": len(messages) + COMPACT_RETRY_AFTER_MESSAGES,
                    "compact_failures": failures + 1,
                    **cleared,
                }
            base = written or str(state.get("summary") or "")
            line = (
                f"[{len(dropped)} earlier messages were put away: "
                f'recall_result(ref="{kept}") gives them word for word.]'
            )
            summarized = {"summary": f"{base}\n\n{line}" if base else line, "compacted_kept": batch}
            log.warning(
                "compact: not saved after %d tries; %d messages kept as %s",
                failures + 1,
                len(dropped),
                kept,
            )

        removals: list[RemoveMessage] = []
        for msg in dropped:
            if hasattr(msg, "id") and msg.id:
                removals.append(RemoveMessage(id=msg.id))

        if removals:
            log.info(
                "Compacting: dropping %d/%d messages (cut at index %d, %d kept after cut)",
                len(removals),
                len(messages),
                cut,
                len(messages) - cut,
            )

        # subgraph_research is turn-scoped; clear it once it's been
        # absorbed so it doesn't get re-folded on the next compact.
        #
        # retrieved_context indexes content produced by prior tool
        # calls. Some of those ToolMessage bodies live before the cut
        # (dropped now) and some live after (still in the retained
        # window). Wholesale-clearing would tell the agent "already
        # retrieved, see above" for content that IS still above — a
        # correctness bug — but would also force a re-inline for
        # content whose body is genuinely gone. Filter by whether each
        # item's `label` still appears in any retained message
        # content.
        #
        # Safety threshold: to avoid false positives on generic labels
        # (e.g. ``"timeline facts"`` could appear in user prose that
        # doesn't correspond to a retained ToolMessage body), only keep
        # entries whose label is long AND contains a digit — labels
        # for document/page/date-scoped fetches carry a numeric anchor,
        # so this filter is a good proxy for "distinctive enough that
        # a substring match implies the actual body is there". Entries
        # that fail the safety check fall out and become re-fetchable
        # — a wasted second fetch is much cheaper than a wrong
        # "already retrieved" claim that stalls the agent's answer.
        retained_messages = ([messages[anchor]] if anchor is not None else []) + messages[cut:]
        retained_text_blob: list[str] = []
        for msg in retained_messages:
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                retained_text_blob.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        t = part.get("text")
                        if isinstance(t, str):
                            retained_text_blob.append(t)
        haystack = "\n".join(retained_text_blob)

        def still_in_view(item: dict) -> bool:
            label = str(item.get("label") or "")
            return len(label) >= 12 and any(ch.isdigit() for ch in label) and label in haystack

        surviving = RetrievedContext.from_state(state.get("retrieved_context"))
        surviving.retain(still_in_view)
        surviving_state = surviving.serialize()

        open_modules = still_open(
            state.get(OPEN_MODULES_KEY) or {}, retained_messages, current_turn(messages)
        )

        return {
            "messages": removals,
            **cleared,
            **summarized,
            "compact_retry_at": 0,
            "compact_failures": 0,
            "subgraph_research": [],
            "retrieved_context": surviving_state,
            OPEN_MODULES_KEY: open_modules,
            # Memory now holds what was dropped; the next call reads it again.
            # The cut already broke the cached prefix, so this costs nothing extra.
            "memory_context_stable": None,
            "scratchpad_stable": None,
            "context_line_stable": None,
        }
    finally:
        emit_live_progress_done()
