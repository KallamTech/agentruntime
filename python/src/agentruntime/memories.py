"""Long-term memories: a store kept per scope, and the tools that read and write it (SPEC §26).

A scope is whatever the host keeps memories for (a case, a user, a workspace);
the host maps a run to its scope. ``MemoryExtractor`` (§16) writes to the same
store through :func:`save_memories`.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import FinishedTurn, ToolPolicy, ToolRequest
from agentruntime.memory_extract import DEFAULT_KINDS, memory_key
from agentruntime.modules import ToolModule
from agentruntime.schema import setup_connection

MEMORY_MODULE = "memory"
RECALL_TOOL = "recall_memory"
STORE_TOOL = "store_memory"
MAX_RECALL = 20
MAX_MEMORY_CHARS = 2000
NO_MEMORIES = "No relevant memories found."
MEMORY_CONTEXT_HEADING = "## What you remember"
MEMORY_CONTEXT_LIMIT = 30
MEMORY_TABLE = "agent_memory_entries"
DUPLICATE_SIMILARITY = 0.9
"""Cosine similarity from which a new memory counts as one already kept."""
DUPLICATE_CANDIDATES = 5
"""How many of the closest kept memories a new one is compared with."""

log = logging.getLogger(__name__)

Scope = Callable[[dict], "str | None"]
Embed = Callable[[list[str]], Awaitable[list[list[float]]]]


class MemoryStore(Protocol):
    """Entries are ``{key, type, content, created_at, updated_at}``, times as ISO 8601 text."""

    async def put(self, scope: str, memories: Sequence[Mapping[str, str]]) -> None:
        """Write ``[{key, type, content}]``; a key already there gets the new type and content."""
        ...

    async def search(
        self, scope: str, query: str, *, types: Sequence[str] | None = None, limit: int = 5
    ) -> list[dict]:
        """The entries that best match ``query``, best first; a blank query lists the newest."""
        ...

    async def list(self, scope: str, *, limit: int = 100, offset: int = 0) -> list[dict]:
        """Newest first."""
        ...

    async def get(self, scope: str, key: str) -> dict | None: ...

    async def delete(self, scope: str, key: str) -> bool: ...

    async def delete_scope(self, scope: str) -> int: ...


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class InMemoryMemoryStore:
    """Memories in this process. Search ranks by how many of the query's words an entry has."""

    _scopes: dict[str, dict[str, dict]] = field(default_factory=dict)
    _order: itertools.count = field(default_factory=itertools.count)

    async def put(self, scope: str, memories: Sequence[Mapping[str, str]]) -> None:
        entries = self._scopes.setdefault(scope, {})
        for memory in memories:
            now = _now()
            old = entries.pop(memory["key"], None)
            entries[memory["key"]] = {
                "key": memory["key"],
                "type": memory["type"],
                "content": memory["content"],
                "created_at": old["created_at"] if old else now,
                "updated_at": now,
                "_order": next(self._order),
            }

    def _newest(self, scope: str) -> list[dict]:
        entries = self._scopes.get(scope, {}).values()
        return sorted(entries, key=lambda e: e["_order"], reverse=True)

    async def search(
        self, scope: str, query: str, *, types: Sequence[str] | None = None, limit: int = 5
    ) -> list[dict]:
        entries = [e for e in self._newest(scope) if not types or e["type"] in types]
        wanted = words(query)
        if wanted:
            scored = [(len(wanted & words(e["content"])), e) for e in entries]
            ranked = sorted((s for s in scored if s[0]), key=lambda s: -s[0])
            entries = [e for _, e in ranked]
        return [_public(e) for e in entries[:limit]]

    async def list(self, scope: str, *, limit: int = 100, offset: int = 0) -> list[dict]:
        return [_public(e) for e in self._newest(scope)[offset : offset + limit]]

    async def get(self, scope: str, key: str) -> dict | None:
        entry = self._scopes.get(scope, {}).get(key)
        return _public(entry) if entry else None

    async def delete(self, scope: str, key: str) -> bool:
        return self._scopes.get(scope, {}).pop(key, None) is not None

    async def delete_scope(self, scope: str) -> int:
        return len(self._scopes.pop(scope, {}))


def _public(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _vector(values: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in values) + "]"


_COLUMNS = "key, type, content, created_at, updated_at"


def _row(row: Sequence[Any]) -> dict:
    key, kind, content, created, updated = row
    return {
        "key": key,
        "type": kind,
        "content": content,
        "created_at": created.isoformat(),
        "updated_at": updated.isoformat(),
    }


class PostgresMemoryStore:
    """Memories in Postgres with pgvector; a query is ranked by embedding distance.

    ``embed(texts)`` returns one vector per text. Rows embedded with vectors of another length
    (a different embedding model) are left out of searches until they are written again.
    """

    def __init__(self, pool, embed: Embed) -> None:
        self._pool = pool
        self._embed = embed

    async def setup(self) -> None:
        async with setup_connection(self._pool) as conn:
            found = await (await conn.execute("SELECT to_regtype('vector')")).fetchone()
            if found[0] is None:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {MEMORY_TABLE} (
                    scope text NOT NULL,
                    key text NOT NULL,
                    type text NOT NULL,
                    content text NOT NULL,
                    embedding vector,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    updated_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (scope, key)
                )
                """
            )

    async def put(self, scope: str, memories: Sequence[Mapping[str, str]]) -> None:
        if not memories:
            return
        vectors = await self._embed([m["content"] for m in memories])
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(
                    f"""
                    INSERT INTO {MEMORY_TABLE} (scope, key, type, content, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT (scope, key) DO UPDATE
                    SET type = EXCLUDED.type, content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding, updated_at = now()
                    """,
                    [
                        (scope, m["key"], m["type"], m["content"], _vector(v))
                        for m, v in zip(memories, vectors, strict=True)
                    ],
                )

    async def search(
        self, scope: str, query: str, *, types: Sequence[str] | None = None, limit: int = 5
    ) -> list[dict]:
        kinds = list(types) if types else None
        if not query.strip():
            sql = (
                f"SELECT {_COLUMNS} FROM {MEMORY_TABLE}"
                " WHERE scope = %s AND (%s::text[] IS NULL OR type = ANY(%s::text[]))"
                " ORDER BY updated_at DESC, key LIMIT %s"
            )
            params: tuple = (scope, kinds, kinds, limit)
        else:
            vector = (await self._embed([query]))[0]
            literal = _vector(vector)
            sql = (
                f"SELECT {_COLUMNS} FROM {MEMORY_TABLE}"
                " WHERE scope = %s AND (%s::text[] IS NULL OR type = ANY(%s::text[]))"
                " AND embedding IS NOT NULL AND vector_dims(embedding) = %s"
                " ORDER BY embedding <=> %s::vector, key LIMIT %s"
            )
            params = (scope, kinds, kinds, len(vector), literal, limit)
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [_row(r) for r in rows]

    async def list(self, scope: str, *, limit: int = 100, offset: int = 0) -> list[dict]:
        async with self._pool.connection() as conn:
            rows = await (
                await conn.execute(
                    f"SELECT {_COLUMNS} FROM {MEMORY_TABLE} WHERE scope = %s"
                    " ORDER BY updated_at DESC, key LIMIT %s OFFSET %s",
                    (scope, limit, offset),
                )
            ).fetchall()
        return [_row(r) for r in rows]

    async def get(self, scope: str, key: str) -> dict | None:
        async with self._pool.connection() as conn:
            row = await (
                await conn.execute(
                    f"SELECT {_COLUMNS} FROM {MEMORY_TABLE} WHERE scope = %s AND key = %s",
                    (scope, key),
                )
            ).fetchone()
        return _row(row) if row else None

    async def delete(self, scope: str, key: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"DELETE FROM {MEMORY_TABLE} WHERE scope = %s AND key = %s", (scope, key)
            )
            return cur.rowcount > 0

    async def delete_scope(self, scope: str) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(f"DELETE FROM {MEMORY_TABLE} WHERE scope = %s", (scope,))
            return cur.rowcount


def _kinds_text(kinds: Mapping[str, str]) -> str:
    return "\n".join(f"- {name}: {about}" for name, about in kinds.items())


def recall_description(kinds: Mapping[str, str]) -> str:
    return (
        "Search the memories kept from earlier conversations. Search them when the user refers "
        "to earlier work or to something they told you before, and before asking the user for "
        "something they may already have said. memory_types narrows the search to some of "
        "these types:\n" + _kinds_text(kinds)
    )


def store_description(kinds: Mapping[str, str]) -> str:
    return (
        "Keep a memory for later conversations: one thing worth keeping, written so that it "
        "makes sense on its own. Keep what took work to establish or what the user told you, "
        "not what a document already says plainly. Types:\n" + _kinds_text(kinds)
    )


class _RecallArgs(BaseModel):
    query: str = Field(description="What to look for.")
    memory_types: list[str] | None = Field(default=None, description="Only these types.")
    limit: int = Field(default=5, description=f"How many memories, at most {MAX_RECALL}.")


class _StoreArgs(BaseModel):
    content: str = Field(description="The memory, on its own.")
    memory_type: str = Field(default="fact", description="Its type.")


def format_memories(entries: Sequence[Mapping[str, Any]]) -> str:
    if not entries:
        return NO_MEMORIES
    return "\n\n---\n\n".join(f"[{e['type']}]\n{e['content']}" for e in entries)


def format_memory_context(entries: Sequence[Mapping[str, Any]]) -> str:
    """The memories as a turn's memory context shows them; empty for none."""
    if not entries:
        return ""
    lines = [f"- [{e['type']}] {e['content'].strip()}" for e in entries]
    return "\n".join([MEMORY_CONTEXT_HEADING, "", *lines])


async def memory_context_block(
    store: MemoryStore | None, scope: str | None, query: str, limit: int = MEMORY_CONTEXT_LIMIT
) -> str:
    """``format_memory_context`` of the scope's memories that best match ``query`` (blank: the
    newest)."""
    if store is None or scope is None:
        return ""
    return format_memory_context(await store.search(scope, query, limit=limit))


def create_recall_tool(store: MemoryStore, scope: str, kinds: Mapping[str, str]):
    async def recall_memory(
        query: str, memory_types: list[str] | None = None, limit: int = 5
    ) -> str:
        types = sorted({t.strip().lower() for t in memory_types or [] if t.strip()}) or None
        count = min(max(int(limit), 1), MAX_RECALL)
        return format_memories(await store.search(scope, query, types=types, limit=count))

    return StructuredTool.from_function(
        coroutine=recall_memory,
        name=RECALL_TOOL,
        description=recall_description(kinds),
        args_schema=_RecallArgs,
    )


def create_store_tool(store: MemoryStore, scope: str, kinds: Mapping[str, str]):
    async def store_memory(content: str, memory_type: str = "fact") -> str:
        kind = memory_type.strip().lower()
        if kind not in kinds:
            raise ValueError(f'Unknown memory type "{kind}". The types are: {", ".join(kinds)}.')
        text = content.strip()
        if not text:
            raise ValueError("The memory is empty.")
        if len(text) > MAX_MEMORY_CHARS:
            raise ValueError(
                f"A memory is limited to {MAX_MEMORY_CHARS} characters; this one has {len(text)}."
            )
        await store.put(scope, [{"key": memory_key(kind, text), "type": kind, "content": text}])
        return f"Stored the {kind}."

    return StructuredTool.from_function(
        coroutine=store_memory,
        name=STORE_TOOL,
        description=store_description(kinds),
        args_schema=_StoreArgs,
    )


def _always(configurable: dict) -> bool:
    return True


def memory_module(
    scope: Scope,
    *,
    writable: Callable[[dict], bool] = _always,
    kinds: Mapping[str, str] = DEFAULT_KINDS,
) -> ToolModule:
    """The ``memory`` module over the runtime's store (``ToolRequest.store``):
    ``recall_memory``, and ``store_memory`` when ``writable``; off for a run without a store
    or whose ``scope`` is None."""

    def build(request: ToolRequest) -> list:
        configurable = request.configurable
        name = scope(configurable)
        tools = [create_recall_tool(request.store, name, kinds)]
        if writable(configurable):
            tools.append(create_store_tool(request.store, name, kinds))
        return tools

    return ToolModule(
        name=MEMORY_MODULE,
        build=build,
        policy=ToolPolicy(repeat_free=frozenset({RECALL_TOOL})),
        when=lambda request: request.store is not None and scope(request.configurable) is not None,
        context=lambda configurable, store, prompt: memory_context_block(
            store, scope(configurable), prompt
        ),
    )


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    return dot / (math.sqrt(na) * math.sqrt(nb)) if na and nb else 0.0


async def _duplicate(
    store: MemoryStore, scope: str, memory: Mapping[str, str], embed: Embed, similarity: float
) -> bool:
    """Whether ``memory``, not yet kept under its key, means what a kept memory already says."""
    near = [
        entry
        for entry in await store.search(scope, memory["content"], limit=DUPLICATE_CANDIDATES)
        if entry["key"] != memory["key"]
    ]
    if not near:
        return False
    try:
        vectors = await embed([memory["content"], *(entry["content"] for entry in near)])
    except Exception as error:
        log.warning("memories: embedding for the duplicate check failed: %s", error)
        return False
    if not vectors:
        return False
    mine, *theirs = vectors
    return any(_cosine(mine, vector) >= similarity for vector in theirs)


def save_memories(
    store: MemoryStore,
    scope: Scope,
    *,
    embed: Embed | None = None,
    similarity: float = DUPLICATE_SIMILARITY,
):
    """A ``MemoryExtractor`` ``save`` that writes to ``store``; nothing for a run without a
    scope. With ``embed``, a memory whose key isn't kept yet is skipped when it is a
    near-duplicate of a kept one."""

    async def save(configurable: dict, memories: list[dict]) -> None:
        name = scope(configurable)
        if name is None:
            return
        if embed is None:
            await store.put(name, memories)
            return
        for memory in memories:
            if await store.get(name, memory["key"]) is None and await _duplicate(
                store, name, memory, embed, similarity
            ):
                continue
            await store.put(name, [memory])

    return save


def known_memories(store: MemoryStore, scope: Scope):
    """A ``MemoryExtractor`` ``known``: the scope's memories that best match the turn (the
    question and, unless the turn read outside content, the answer)."""

    async def known(turn: FinishedTurn, limit: int) -> list[dict]:
        name = scope(turn.configurable)
        if name is None:
            return []
        query = turn.question if turn.content_seen else f"{turn.question}\n{turn.answer}"
        return [
            {"key": e["key"], "type": e["type"], "content": e["content"]}
            for e in await store.search(name, query, limit=limit)
        ]

    return known


__all__ = [
    "DUPLICATE_CANDIDATES",
    "DUPLICATE_SIMILARITY",
    "InMemoryMemoryStore",
    "MAX_MEMORY_CHARS",
    "MAX_RECALL",
    "MEMORY_CONTEXT_HEADING",
    "MEMORY_CONTEXT_LIMIT",
    "MEMORY_MODULE",
    "MEMORY_TABLE",
    "MemoryStore",
    "NO_MEMORIES",
    "PostgresMemoryStore",
    "RECALL_TOOL",
    "STORE_TOOL",
    "create_recall_tool",
    "create_store_tool",
    "format_memories",
    "format_memory_context",
    "known_memories",
    "memory_context_block",
    "memory_module",
    "save_memories",
]
