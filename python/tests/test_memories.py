import os
import uuid

import pytest
from langchain_core.messages import AIMessage

from agentruntime.citations import SourceCollector
from agentruntime.host import ToolRequest
from agentruntime.memories import (
    MEMORY_TABLE,
    InMemoryMemoryStore,
    PostgresMemoryStore,
    memory_context_block,
    memory_module,
    save_memories,
)

DSN = os.getenv("AGENTRUNTIME_TEST_DSN")


def memory(kind: str, content: str, key: str | None = None) -> dict:
    return {"key": key or content, "type": kind, "content": content}


def request(configurable: dict, store=None) -> ToolRequest:
    return ToolRequest(
        configurable=configurable, store=store, sources=SourceCollector(), effort="thinking"
    )


async def test_put_replaces_a_key_and_keeps_when_it_was_created():
    store = InMemoryMemoryStore()
    await store.put("s", [memory("fact", "first", "k"), memory("fact", "other")])
    created = (await store.get("s", "k"))["created_at"]
    await store.put("s", [memory("decision", "second", "k")])

    entry = await store.get("s", "k")
    assert (entry["type"], entry["content"], entry["created_at"]) == ("decision", "second", created)
    assert [e["key"] for e in await store.list("s")] == ["k", "other"]


async def test_search_ranks_by_shared_words_then_newest_and_filters_types():
    store = InMemoryMemoryStore()
    for entry in (
        memory("fact", "The lease ends in June."),
        memory("decision", "The lease is not renewed."),
        memory("fact", "Nothing related."),
    ):
        await store.put("s", [entry])

    found = await store.search("s", "lease June")
    assert [e["content"] for e in found] == ["The lease ends in June.", "The lease is not renewed."]
    assert [e["type"] for e in await store.search("s", "lease", types=["decision"])] == ["decision"]
    assert [e["content"] for e in await store.search("s", " ", limit=1)] == ["Nothing related."]
    assert await store.search("other", "lease") == []


async def test_memory_context_block_shows_the_best_matches_or_the_newest():
    store = InMemoryMemoryStore()
    for entry in (memory("fact", "The lease ends in June."), memory("fact", " Rent is due. ")):
        await store.put("s", [entry])

    assert await memory_context_block(store, "s", "lease") == (
        "## What you remember\n\n- [fact] The lease ends in June."
    )
    assert await memory_context_block(store, "s", "", limit=1) == (
        "## What you remember\n\n- [fact] Rent is due."
    )
    assert await memory_context_block(store, "s", "deed") == ""
    assert await memory_context_block(store, None, "lease") == ""
    assert await memory_context_block(None, "s", "lease") == ""


async def test_list_get_delete():
    store = InMemoryMemoryStore()
    await store.put("s", [memory("fact", "a"), memory("fact", "b"), memory("fact", "c")])
    assert [e["key"] for e in await store.list("s", limit=1, offset=1)] == ["b"]
    assert await store.delete("s", "a") is True
    assert await store.delete("s", "a") is False
    assert await store.get("s", "a") is None
    assert await store.delete_scope("s") == 2
    assert await store.list("s") == []


async def test_save_memories_writes_to_the_runs_scope_only():
    store = InMemoryMemoryStore()
    save = save_memories(store, lambda configurable: configurable.get("case"))
    await save({"case": "c1"}, [memory("fact", "kept")])
    await save({}, [memory("fact", "dropped")])
    assert [e["content"] for e in await store.list("c1")] == ["kept"]


async def test_the_duplicate_check_writes_when_embedding_fails_or_lengths_differ():
    store = InMemoryMemoryStore()
    await store.put("s", [memory("fact", "the rent is due monthly")])

    async def failing(texts):
        raise RuntimeError("down")

    async def ragged(texts):
        return [[1.0, 0.0], *([[1.0]] * (len(texts) - 1))]

    for embed, content in ((failing, "rent is due each month"), (ragged, "the rent is due")):
        await save_memories(store, lambda c: "s", embed=embed)({}, [memory("fact", content)])
    assert len(await store.list("s")) == 3


async def test_a_known_source_that_fails_counts_as_none():
    from agentruntime.aux_model import AuxModel
    from agentruntime.host import FinishedTurn
    from agentruntime.memory_extract import MemoryExtractor
    from agentruntime.testing import ScriptedChatModel, StaticModels

    model = ScriptedChatModel(responses=[AIMessage(content="[]")])
    saved: list = []

    async def known(turn, limit):
        raise RuntimeError("store down")

    async def save(configurable, memories):
        saved.extend(memories)

    extractor = MemoryExtractor(AuxModel(StaticModels(model), "aux"), save, known=known)
    turn = FinishedTurn("t", "r", 1, "Hello", "Hi", False, {})
    await extractor.after_turn(turn)
    assert "Already remembered" not in model.calls[0][-1].content
    assert not saved


async def test_module_follows_the_scope_and_writable():
    store = InMemoryMemoryStore()
    module = memory_module(
        lambda configurable: configurable.get("case"),
        writable=lambda configurable: not configurable.get("incognito"),
    )
    assert not module.when(request({}, store))
    assert not module.when(request({"case": "c"}))
    assert module.when(request({"case": "c"}, store))
    assert [t.name for t in module.build(request({"case": "c"}, store))] == [
        "recall_memory",
        "store_memory",
    ]
    assert [t.name for t in module.build(request({"case": "c", "incognito": True}, store))] == [
        "recall_memory"
    ]


def _embedder(dims: int = 4):
    vocabulary = ["lease", "rent", "deed"][: dims - 1]

    async def embed(texts: list[str]) -> list[list[float]]:
        return [[*(float(w in t.lower()) for w in vocabulary), 0.1] for t in texts]

    return embed


@pytest.mark.skipif(not DSN, reason="set AGENTRUNTIME_TEST_DSN to a local Postgres with pgvector")
async def test_postgres_store():
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(DSN, kwargs={"autocommit": True}, open=False) as pool:
        store = PostgresMemoryStore(pool, _embedder())
        await store.setup()
        await store.setup()
        scope = f"test-{uuid.uuid4()}"
        try:
            await store.put(scope, [memory("fact", "The lease ends in June.", "a")])
            await store.put(scope, [memory("decision", "Rent goes up.", "b")])
            await store.put(scope, [memory("fact", "The deed is lost.", "c")])
            await store.put(scope, [memory("fact", "The deed is on page 2.", "c")])
            await store.put(scope, [])

            assert [e["key"] for e in await store.search(scope, "rent", limit=1)] == ["b"]
            assert [e["key"] for e in await store.search(scope, "deed", limit=1)] == ["c"]
            assert [e["key"] for e in await store.search(scope, "rent", types=["fact"])] == [
                "a",
                "c",
            ]
            assert [e["key"] for e in await store.search(scope, "")] == ["c", "b", "a"]
            assert [e["key"] for e in await store.list(scope, limit=1, offset=1)] == ["b"]
            entry = await store.get(scope, "c")
            assert (entry["type"], entry["content"]) == ("fact", "The deed is on page 2.")
            assert entry["created_at"] <= entry["updated_at"]
            assert await store.get(scope, "missing") is None

            other = PostgresMemoryStore(pool, _embedder(dims=2))
            await other.put(scope, [memory("fact", "Lease notes.", "d")])
            assert [e["key"] for e in await other.search(scope, "lease")] == ["d"]
            assert "d" not in [e["key"] for e in await store.search(scope, "lease")]

            assert await store.delete(scope, "a") is True
            assert await store.delete(scope, "a") is False
            assert await store.delete_scope(scope) == 3
        finally:
            async with pool.connection() as conn:
                await conn.execute(f"DELETE FROM {MEMORY_TABLE} WHERE scope = %s", (scope,))
