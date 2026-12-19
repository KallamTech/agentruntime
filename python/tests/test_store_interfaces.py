"""Draft, visual and graph stores behind interfaces: async stores, and the Postgres ones."""

import asyncio
import os
import uuid
from contextlib import asynccontextmanager

import pytest

import agentruntime
from agentruntime.citations import SourceCollector
from agentruntime.drafting import (
    Compose,
    DraftEdit,
    DraftError,
    PostgresDraftStore,
    SqliteDraftStore,
    drafting_module,
)
from agentruntime.host import ToolRequest
from agentruntime.knowledge import (
    Entity,
    Extraction,
    PostgresGraphStore,
    Relation,
    SqliteGraphStore,
    knowledge_module,
)
from agentruntime.search import PageRef
from agentruntime.vision import (
    PageReader,
    PostgresVisualStore,
    SqliteVisualStore,
    VisionDocument,
    vision_module,
)

DSN = os.getenv("AGENTRUNTIME_TEST_DSN")
postgres = pytest.mark.skipif(not DSN, reason="set AGENTRUNTIME_TEST_DSN to a local Postgres")


class _Async:
    """A store whose every method answers through an awaitable, as a networked one does."""

    def __init__(self, store):
        self._store = store
        self.calls: list[str] = []

    def __getattr__(self, name):
        method = getattr(self._store, name)

        async def call(*args, **kwargs):
            self.calls.append(name)
            await asyncio.sleep(0)
            return method(*args, **kwargs)

        return call


def _tools(module, configurable=None):
    request = ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="fast"
    )
    return {t.name: t for t in module.build(request)}


def test_the_interfaces_and_their_implementations_are_exported():
    for name in (
        "DraftStore",
        "SqliteDraftStore",
        "PostgresDraftStore",
        "VisualStore",
        "SqliteVisualStore",
        "PostgresVisualStore",
        "GraphStore",
        "SqliteGraphStore",
        "PostgresGraphStore",
    ):
        assert getattr(agentruntime, name) is not None


async def test_the_drafting_tools_await_an_async_store():
    store = _Async(SqliteDraftStore(":memory:"))
    tools = _tools(drafting_module(store))

    assert await tools["write_draft"].ainvoke({"title": "Memo", "content": "One."}) == (
        "Draft 1 created: Memo (version 1)."
    )
    edit = {"draft": "1", "operation": "append", "content": "Two."}
    assert await tools["edit_draft"].ainvoke(edit) == (
        "Draft 1 updated to version 2 (added at the end)."
    )
    composing = _tools(drafting_module(store, compose=lambda c: Compose("1")))
    proposed = await composing["edit_draft"].ainvoke(edit)
    assert proposed.startswith("Proposal 1 on draft 1")
    read = await tools["read_draft"].ainvoke({"draft": "1", "version": 1})
    assert read == "Draft 1: Memo (version 1 of 2)\n\nOne."
    assert await tools["list_drafts"].ainvoke({}) == "1: Memo (version 2)"
    assert {"create", "get", "apply", "propose", "list"} <= set(store.calls)


async def test_the_vision_tools_await_an_async_store():
    store = SqliteVisualStore(":memory:")
    store.put("d1", 2, caption="A table.", model="m")
    module = vision_module(
        PageReader(None),
        _Async(store),
        images=lambda c, doc, pages: [],
        document=lambda c, doc: VisionDocument("Lease", 3),
    )
    tools = _tools(module)

    listed = await tools["read_page_visuals"].ainvoke({"document": "d1"})
    assert listed == '"Lease", 3 pages:\n[Document d1, Page 2]: A table.'
    picked = await tools["read_page_visuals"].ainvoke({"document": "d1", "pages": [1, 2]})
    assert picked.splitlines()[1:] == [
        "[Document d1, Page 1]: not described yet",
        "[Document d1, Page 2]: A table.",
    ]


async def test_the_knowledge_tools_await_an_async_store():
    graph = SqliteGraphStore(":memory:")
    graph.put("d1", 1, Extraction([Entity("Ada", "person"), Entity("Acme", "organization")], []))
    tools = _tools(knowledge_module(_Async(graph)))

    noted = await tools["relate"].ainvoke(
        {"source": "Ada", "relation": "Works for", "target": "Acme"}
    )
    assert noted == "Noted: Ada works for Acme."
    found = await tools["explore_knowledge"].ainvoke({"name": "ada"})
    assert found.splitlines()[:3] == ["Ada (person)", "", "Relations:"]
    assert "- Ada works for Acme (added by agent)" in found


def test_draft_ids_past_64_bits_name_nothing():
    store = SqliteDraftStore(":memory:")
    store.create("T", "C", "a")
    assert store.get(str(2**63)) is None
    assert store.get(str(2**63 - 1)) is None
    assert store.remove(str(2**70)) is False


@asynccontextmanager
async def _pool():
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

    schema = f"agentruntime_test_{uuid.uuid4().hex}"
    async with await AsyncConnection.connect(DSN, autocommit=True) as admin:
        await admin.execute(f"CREATE SCHEMA {schema}")
        try:
            pool = AsyncConnectionPool(
                DSN,
                min_size=1,
                max_size=6,
                kwargs={"autocommit": True, "options": f"-c search_path={schema}"},
                open=False,
            )
            await pool.open()
            try:
                yield pool
            finally:
                await pool.close()
        finally:
            await admin.execute(f"DROP SCHEMA {schema} CASCADE")


@postgres
async def test_postgres_drafts_take_concurrent_edits_one_after_another():
    async with _pool() as pool:
        store = PostgresDraftStore(pool)
        await store.setup()
        await store.setup()
        made = await store.create("Memo", "One.", "a")

        done = await asyncio.gather(
            *(store.apply(made.draft, DraftEdit("append", f"Part {i}."), "a") for i in range(5))
        )

        assert sorted(v.version for v in done) == [2, 3, 4, 5, 6]
        latest = await store.get(made.draft)
        assert latest.version == 6
        assert latest.content.count("Part") == 5
        assert [v.version for v in await store.versions(made.draft)] == [1, 2, 3, 4, 5, 6]


@postgres
async def test_postgres_drafts_decide_a_proposal_once():
    async with _pool() as pool:
        store = PostgresDraftStore(pool)
        await store.setup()
        made = await store.create("Memo", "One.", "a")
        proposal = await store.propose(made.draft, DraftEdit("append", "Two."), "agent")

        outcomes = await asyncio.gather(
            store.decide(proposal.id, True, "u"),
            store.decide(proposal.id, True, "u"),
            return_exceptions=True,
        )

        assert sorted(type(o).__name__ for o in outcomes) == ["DraftError", "DraftVersion"]
        assert (await store.get(made.draft)).version == 2
        assert await store.pending(made.draft) == []


@postgres
async def test_postgres_stores_drop_nul_which_postgres_text_cannot_hold():
    async with _pool() as pool:
        drafts = PostgresDraftStore(pool)
        visuals = PostgresVisualStore(pool)
        graph = PostgresGraphStore(pool)
        for store in (drafts, visuals, graph):
            await store.setup()

        made = await drafts.create("Me\x00mo", "One\x00.", "a\x00")
        assert (made.title, made.content, made.by) == ("Memo", "One.", "a")
        assert await drafts.get(made.draft) == made
        with pytest.raises(DraftError, match="The content is empty."):
            await drafts.create("T", "\x00", "a")

        await visuals.put("d\x001", 1, text="Te\x00xt", model="m")
        assert (await visuals.get("d1", 1)).text == "Text"

        await graph.put("d1", 1, Extraction([Entity("A\x00da", "person")], []))
        assert (await graph.about("Ada")).name == "Ada"


@postgres
async def test_postgres_graph_orders_text_by_code_point_whatever_the_collation():
    async with _pool() as pool:
        graph = PostgresGraphStore(pool)
        await graph.setup()
        sqlite = SqliteGraphStore(":memory:")
        for doc in ("b", "B", "a", "Ä", "A"):
            for store in (graph, sqlite):
                result = store.put(doc, 1, Extraction([Entity("Ada", "person")], []))
                if result is not None:
                    await result

        on_postgres = await graph.about("Ada")
        assert on_postgres == sqlite.about("Ada")
        assert [m.doc for m in on_postgres.mentions] == ["A", "B", "a", "b", "Ä"]
        assert await graph.mentioning(["Ada"]) == sqlite.mentioning(["Ada"])
        assert await graph.pending([("A", 2), ("z", 1)]) == [PageRef("A", 2), PageRef("z", 1)]


@postgres
async def test_postgres_graph_writes_at_once_keep_every_entity():
    async with _pool() as pool:
        graph = PostgresGraphStore(pool)
        await graph.setup()
        await graph.put("d0", 1, Extraction([Entity("Ada", "person")], []))

        await asyncio.gather(
            graph.remove("d0"),
            *(
                graph.put(
                    f"d{i}",
                    1,
                    Extraction(
                        [Entity("Ada", "person"), Entity(f"Org {i}", "organization")],
                        [Relation("Ada", "works for", f"Org {i}")],
                    ),
                )
                for i in range(1, 6)
            ),
            graph.add(Relation("Ada", "knows", "Bo"), "agent"),
        )

        view = await graph.about("Ada")
        assert view.name == "Ada"
        assert len(view.mentions) == 5
        assert {r.target for r in view.relations} == {"Bo", *(f"Org {i}" for i in range(1, 6))}
