"""Tool results kept outside the conversation, and the references that replace them.

A large result is written to a ``ResultStore`` when it is produced. On a turn
that starts after the prompt cache expired (or, with
``EngineLimits.result_window_turns`` set, once it falls out of that many recent
turns), its message in the conversation is replaced by a reference: what it was, what it covered, a digest when the host made one, and
the ``recall_result`` call that returns the stored text exactly. Recalling
never re-runs the tool, so it is safe for searches that may rank differently,
paid web lookups and tools with side effects alike.

The replacement is written into the thread state once, so every later model
call sends the same bytes and the provider cache holds them.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.citations import CitationFormat
from agentruntime.media import media_parts
from agentruntime.schema import pg_json, pg_text, setup_schema

log = logging.getLogger(__name__)

RECALL_TOOL = "recall_result"
# Module name the recall tool is selected by (``agentruntime.modules``).
RESULTS_MODULE = "results"
REFERENCE_MARK = "[Stored result "
_PREVIEW_CHARS = 300
_MAX_LISTED_HEADERS = 30
_LISTED_IN_REFERENCE = 12
_RECALL_MAX_CHARS = 60_000


@dataclass
class StoredResult:
    ref: str
    tool: str
    args: dict
    # The text; for a result made of content parts, the text of its text parts.
    content: str
    digest: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # The original content parts (text and images) when the result was not plain text.
    parts: list[dict] | None = None

    @property
    def images(self) -> int:
        return len(media_parts(self.parts))

    @classmethod
    def of(cls, message: ToolMessage, tool: str, args: dict) -> StoredResult:
        parts = message.content if isinstance(message.content, list) else None
        return cls(
            ref=message.tool_call_id,
            tool=tool,
            args=dict(args),
            content=text_of(message.content),
            parts=list(parts) if parts is not None else None,
        )


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content or []
        if not isinstance(part, dict) or part.get("type", "text") == "text"
    )


class ResultStore(Protocol):
    async def save(self, thread_id: str, result: StoredResult) -> None: ...

    async def set_digest(self, thread_id: str, ref: str, digest: str) -> None: ...

    async def get(self, thread_id: str, ref: str) -> StoredResult | None: ...

    async def digests(self, thread_id: str, refs: Sequence[str]) -> dict[str, str | None]:
        """The stored ones of ``refs``, each with its digest (None until written)."""
        ...

    async def delete_thread(self, thread_id: str) -> None: ...


class MemoryResultStore:
    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], StoredResult] = {}

    async def save(self, thread_id: str, result: StoredResult) -> None:
        self._rows[(thread_id, result.ref)] = result

    async def set_digest(self, thread_id: str, ref: str, digest: str) -> None:
        row = self._rows.get((thread_id, ref))
        if row is not None:
            row.digest = digest

    async def get(self, thread_id: str, ref: str) -> StoredResult | None:
        return self._rows.get((thread_id, ref))

    async def digests(self, thread_id: str, refs: Sequence[str]) -> dict[str, str | None]:
        out = {}
        for ref in refs:
            row = self._rows.get((thread_id, ref))
            if row is not None:
                out[ref] = row.digest or None
        return out

    async def delete_thread(self, thread_id: str) -> None:
        for key in [k for k in self._rows if k[0] == thread_id]:
            del self._rows[key]


class PostgresResultStore:
    def __init__(self, pool) -> None:
        self._pool = pool

    async def setup(self) -> None:
        """Create or upgrade the engine's tables (:mod:`agentruntime.schema`)."""
        await setup_schema(self._pool)

    async def save(self, thread_id: str, result: StoredResult) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO agent_tool_results (thread_id, ref, tool, args, content, digest, parts)
                SELECT %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb
                WHERE EXISTS (SELECT 1 FROM agent_threads WHERE thread_id = %s)
                ON CONFLICT (thread_id, ref) DO UPDATE
                SET tool = EXCLUDED.tool, args = EXCLUDED.args, content = EXCLUDED.content,
                    parts = EXCLUDED.parts
                """,
                (
                    thread_id,
                    pg_text(result.ref),
                    pg_text(result.tool),
                    pg_json(json.dumps(result.args, default=str)),
                    pg_text(result.content),
                    pg_text(result.digest),
                    None if result.parts is None else pg_json(json.dumps(result.parts)),
                    thread_id,
                ),
            )

    async def set_digest(self, thread_id: str, ref: str, digest: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE agent_tool_results SET digest = %s WHERE thread_id = %s AND ref = %s",
                (pg_text(digest), thread_id, pg_text(ref)),
            )

    async def get(self, thread_id: str, ref: str) -> StoredResult | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT ref, tool, args, content, digest, created_at, parts FROM agent_tool_results"
                    " WHERE thread_id = %s AND ref = %s",
                    (thread_id, pg_text(ref)),
                )
            ).fetchone()
        return StoredResult(*row) if row else None

    async def digests(self, thread_id: str, refs: Sequence[str]) -> dict[str, str | None]:
        if not refs:
            return {}
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT ref, digest FROM agent_tool_results"
                    " WHERE thread_id = %s AND ref = ANY(%s)",
                    (thread_id, [pg_text(ref) for ref in refs]),
                )
            ).fetchall()
        return dict(rows)

    async def delete_thread(self, thread_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM agent_tool_results WHERE thread_id = %s", (thread_id,))


def is_reference(message: BaseMessage) -> bool:
    return isinstance(message.content, str) and message.content.startswith(REFERENCE_MARK)


def _headers(content: str, fmt: CitationFormat) -> list[str]:
    seen: dict[str, None] = {}
    for header in fmt.header.findall(content):
        seen.setdefault(header, None)
    return list(seen)


def reference(result: StoredResult, fmt: CitationFormat, *, preview: bool = True) -> str:
    """The text that stands in for a stored result in the conversation.

    The arguments are not repeated: they are in the tool call just above.
    Without a digest it shows how the result began, unless ``preview`` is off:
    a host that digests results (and may wrap them) never gets raw text cut
    out of the middle of its wrapping.
    """
    images = f" and {result.images} image(s)" if result.images else ""
    lines = [
        f"{REFERENCE_MARK}ref={result.ref!r}: {result.tool}, "
        f"{len(result.content):,} characters{images}, from an earlier turn]"
    ]
    headers = _headers(result.content, fmt)
    if headers:
        more = len(headers) - _LISTED_IN_REFERENCE
        listed = ", ".join(headers[:_LISTED_IN_REFERENCE])
        lines.append(f"Covered: {listed}{f' and {more} more' if more > 0 else ''}.")
    if result.digest:
        lines.append(f"Digest: {result.digest.strip()}")
    elif preview:
        lines.append(f"Began: {' '.join(result.content[:_PREVIEW_CHARS].split())}…")
    else:
        lines.append("Digest: not written yet.")
    lines.append(
        f'Exact text: {RECALL_TOOL}(ref="{result.ref}"), pages=[…] for parts; '
        "faster than searching again."
    )
    return "\n".join(lines)


def _sections(content: str, pages: Sequence[str], fmt: CitationFormat) -> str:
    """The parts of ``content`` under the given document/page headers."""
    wanted = {p.strip() for p in pages if p and p.strip()}
    starts = [(m.start(), m.group(0)) for m in fmt.header.finditer(content)]
    out = []
    for i, (start, header) in enumerate(starts):
        if header in wanted:
            end = starts[i + 1][0] if i + 1 < len(starts) else len(content)
            out.append(content[start:end].rstrip())
    return "\n\n".join(out)


def make_recall_tool(results: ResultStore, thread_id: str, fmt: CitationFormat):
    @tool(
        RECALL_TOOL,
        description=(
            "Return a stored tool result from an earlier turn exactly, without running the tool "
            'again. Use the ref from a "[Stored result ref=…]" note. When an earlier result '
            "already covered what you need, recall it instead of searching or reading again. "
            f'Pass pages (headers listed under "Covered", e.g. "[{fmt.label} 3, Page 2]") to get '
            "only those parts."
        ),
    )
    async def recall_result(ref: str, pages: list[str] | None = None) -> str | list:
        stored = await results.get(thread_id, ref)
        if stored is None:
            return f"No stored result with ref {ref!r} in this conversation."
        if stored.parts is not None and not pages:
            return stored.parts
        text = stored.content
        if pages:
            text = _sections(text, pages, fmt) or (
                f"None of {list(pages)} is in result {ref!r}; it covers: "
                + ", ".join(_headers(stored.content, fmt)[:_MAX_LISTED_HEADERS])
            )
        if pages and stored.images:
            text += f"\n[{stored.images} image(s) of this result come back only without pages.]"
        if len(text) > _RECALL_MAX_CHARS:
            text = text[:_RECALL_MAX_CHARS] + "\n[… cut; ask for specific pages]"
        return text

    return recall_result


def _turn_starts(messages: Sequence[BaseMessage]) -> list[int]:
    """Index of the user message that opened each turn (mid-turn messages included)."""
    return [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]


def _call_args(messages: Sequence[BaseMessage]) -> dict[str, tuple[str, dict]]:
    calls = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if call.get("id"):
                    calls[call["id"]] = (call.get("name") or "?", dict(call.get("args") or {}))
    return calls


def evictable(message: BaseMessage, keep: frozenset[str], min_chars: int) -> bool:
    """A large tool result: text from ``min_chars`` on, or any result with images."""
    if not isinstance(message, ToolMessage) or (message.name or "") in keep:
        return False
    if isinstance(message.content, list):
        return bool(media_parts(message.content)) or len(text_of(message.content)) >= min_chars
    return (
        isinstance(message.content, str)
        and len(message.content) >= min_chars
        and not is_reference(message)
    )


def window_start(messages: Sequence[BaseMessage], turns: int) -> int:
    """Index where the last ``turns`` turns begin; results before it leave the window."""
    starts = _turn_starts(messages)
    if not starts or turns <= 0:
        return len(messages)
    return starts[-turns] if len(starts) >= turns else 0


PUT_AWAY_MARK = "[Put away ref="


def put_away_text(ref: str, chars: int) -> str:
    """What stands in for a call's argument that was put away (SPEC §8)."""
    return (
        f"{PUT_AWAY_MARK}'{ref}': {chars:,} characters this call sent, from an earlier turn. "
        f'Exact text: recall_result(ref="{ref}").]'
    )


async def put_away_args(
    messages: Sequence[BaseMessage], *, results: ResultStore, thread_id: str, min_chars: int
) -> list[BaseMessage]:
    """The calls of turns before the current one whose text arguments (at any depth) have
    ``min_chars`` characters or more: each such text saved in ``results`` under
    ``<call id>:<its path>`` and replaced by a reference. The replacement assistant messages
    (same ids)."""
    cut = window_start(messages, 1)
    replaced: list[BaseMessage] = []
    for message in messages[:cut]:
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        changed = False
        calls = []
        for call in message.tool_calls:
            kept: list[tuple[str, str]] = []

            def walk(value, path: str, call=call, kept=kept):
                if isinstance(value, str):
                    if len(value) < min_chars or value.startswith(PUT_AWAY_MARK):
                        return value
                    ref = f"{call.get('id') or 'call'}:{path}"
                    kept.append((ref, value))
                    return put_away_text(ref, len(value))
                if isinstance(value, list):
                    return [walk(v, f"{path}.{i}") for i, v in enumerate(value)]
                if isinstance(value, dict):
                    return {k: walk(v, f"{path}.{k}" if path else str(k)) for k, v in value.items()}
                return value

            args = walk(call.get("args") or {}, "")
            for ref, text in kept:
                await results.save(
                    thread_id,
                    StoredResult(ref=ref, tool=call.get("name") or "?", args={}, content=text),
                )
            if kept:
                changed = True
            calls.append({**call, "args": args} if kept else call)
        if changed:
            replaced.append(message.model_copy(update={"tool_calls": calls}))
    return replaced


async def evict(
    messages: Sequence[BaseMessage],
    *,
    results: ResultStore,
    thread_id: str,
    turns: int,
    keep: frozenset[str],
    min_chars: int,
    fmt: CitationFormat,
    preview: bool = True,
) -> tuple[list[ToolMessage], set[str]]:
    """References for the large results older than the last ``turns`` turns.

    Returns the replacement messages (same ids, so they replace by id) and the
    document/page headers that are no longer visible in full anywhere.
    """
    cut = window_start(messages, turns)
    calls = _call_args(messages)
    targets = [(i, m) for i, m in enumerate(messages[:cut]) if evictable(m, keep, min_chars)]
    if not targets:
        return [], set()
    digests = await results.digests(thread_id, [m.tool_call_id for _, m in targets])
    replaced: list[ToolMessage] = []
    gone: set[str] = set()
    for _, message in targets:
        name, args = calls.get(message.tool_call_id, (message.name or "?", {}))
        if name == RECALL_TOOL:
            original = await results.get(thread_id, str(args.get("ref", "")))
            if original is None:
                continue
            stored = original
        else:
            stored = StoredResult.of(message, name, args)
            stored.digest = digests.get(message.tool_call_id)
            if message.tool_call_id not in digests:
                # Saved when produced, unless that save failed: then now.
                await results.save(thread_id, stored)
        gone.update(_headers(text_of(message.content), fmt))
        replaced.append(
            message.model_copy(update={"content": reference(stored, fmt, preview=preview)})
        )
    kept_ids = {m.id for m in replaced}
    for message in messages:
        if (
            isinstance(message, ToolMessage)
            and message.id not in kept_ids
            and not is_reference(message)
        ):
            gone -= set(fmt.header_with_content.findall(text_of(message.content)))
    return replaced, gone


def question_of(messages: Sequence[BaseMessage]) -> str:
    """The user message that opened the current turn, as plain text."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return re.sub(r"\s+", " ", str(content)).strip()[:2000]
    return ""
