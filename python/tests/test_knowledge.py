import logging

import pytest
from langchain_core.messages import AIMessage

from agentruntime.aux_model import AuxModel
from agentruntime.citations import CitationFormat, SourceCollector
from agentruntime.host import ToolRequest
from agentruntime.knowledge import (
    ENTITY_KINDS,
    EXPLORE_TOOL,
    GRAPH_INSTRUCTIONS,
    MAX_PAGE_CHARS,
    RELATE_TOOL,
    Entity,
    Extraction,
    GraphExtractor,
    GraphOverview,
    OverviewEntity,
    OverviewRelation,
    Relation,
    SqliteGraphStore,
    entity_key,
    knowledge_module,
    parse_extraction,
)
from agentruntime.search import PageIndex, PageRef
from agentruntime.testing import ScriptedChatModel, StaticModels


def _aux(*replies):
    model = ScriptedChatModel(
        responses=[r if isinstance(r, Exception) else AIMessage(r) for r in replies]
    )
    return model, AuxModel(StaticModels(model), "aux")


PAGE = Extraction(
    [Entity("Acme Corp", "organization"), Entity("Jane Doe", "person")],
    [Relation("Jane Doe", "works for", "Acme Corp")],
)


async def test_extractor_sends_the_fixed_prompt_and_cuts_the_page():
    model, aux = _aux('{"entities": [{"name": "Acme", "kind": "organization"}], "relations": []}')
    found = await GraphExtractor(aux, max_entities=3, max_relations=2).extract(
        " T ", "x" * (MAX_PAGE_CHARS + 5)
    )
    assert found == Extraction([Entity("Acme", "organization")], [])
    system, user = model.calls[0]
    assert "At most 3 entities and 2 relations" in system.content
    assert all(f"- {kind}: " in system.content for kind in ENTITY_KINDS)
    assert user.content == f"Title: T\n\nPage:\n{'x' * MAX_PAGE_CHARS}"
    assert "{kinds}" in GRAPH_INSTRUCTIONS


async def test_extractor_logs_an_unreadable_reply_and_raises_transport_errors(caplog):
    _, aux = _aux("no idea", RuntimeError("down"))
    extractor = GraphExtractor(aux)
    with caplog.at_level(logging.WARNING, logger="agentruntime.knowledge"):
        assert await extractor.extract("Notes", "text") == Extraction()
    assert '"Notes"' in caplog.text
    with pytest.raises(RuntimeError, match="down"):
        await extractor.extract("Notes", "text")


def test_parse_is_lenient():
    assert parse_extraction('{"entities": "x", "relations": null}') == Extraction()
    assert parse_extraction("[1, 2]") is None
    assert entity_key("  Acme \n Corp ") == "acme corp"


async def test_graph_lives_in_a_file_beside_a_page_index(tmp_path):
    path = str(tmp_path / "agentruntime.db")
    index = PageIndex(path)
    await index.put("1", "Staff", ["Jane Doe works for Acme Corp.", "Lunch menu."])
    graph = SqliteGraphStore(path)
    graph.put("1", 1, PAGE)
    graph.close()
    graph = SqliteGraphStore(path)
    assert graph.extracted("1", 1)
    assert graph.pending([("1", 2)]) == [PageRef("1", 2)]
    assert graph.about("jane doe").relations[0].target == "Acme Corp"
    ranking = graph.mentioning(graph.named("Where does jane doe work?"))
    hits = await index.search("lunch jane", 2, rankings=[ranking])
    assert [h.page for h in hits] == [1, 2]
    graph.close()
    index.close()


def test_allowed_documents_are_any_iterable():
    graph = SqliteGraphStore(":memory:")
    graph.put("1", 1, PAGE)
    graph.put("2", 1, PAGE)
    assert graph.about("Acme Corp", docs=(d for d in ["2"])).mentions == [PageRef("2", 1)]
    assert graph.mentioning(["Acme Corp"], docs={"1"}) == [PageRef("1", 1)]
    assert graph.named("acme corp", docs=[]) == []
    graph.close()


def test_remove_drops_only_what_the_document_contributed():
    graph = SqliteGraphStore(":memory:")
    graph.put("1", 1, PAGE)
    graph.add(Relation("Jane Doe", "knows", "John Doe"), "agent")
    assert graph.remove("1") == 1
    view = graph.about("Jane Doe")
    assert [r.relation for r in view.relations] == ["knows"]
    assert view.mentions == []
    assert graph.about("Acme Corp") is None
    graph.close()


def test_overview_gives_the_top_entities_and_the_relations_among_them():
    graph = SqliteGraphStore(":memory:")
    graph.put("1", 1, PAGE)
    graph.put("1", 2, Extraction([Entity("Acme Corp", "organization")], []))
    graph.add(Relation("Jane Doe", "knows", "John Doe"), "agent")
    assert graph.overview(limit=2) == GraphOverview(
        [OverviewEntity("Acme Corp", "organization", 2), OverviewEntity("Jane Doe", "person", 1)],
        [OverviewRelation("Jane Doe", "works for", "Acme Corp", 1)],
    )
    assert graph.overview(docs=set()) == GraphOverview(
        [OverviewEntity("Jane Doe", "other", 0), OverviewEntity("John Doe", "other", 0)],
        [OverviewRelation("Jane Doe", "knows", "John Doe", 1)],
    )
    assert len(graph.overview().entities) == 3
    graph.close()


async def test_module_offers_explore_and_relate_when_writable():
    graph = SqliteGraphStore(":memory:")
    graph.put("7", 3, PAGE)
    module = knowledge_module(
        graph,
        docs=lambda c: c.get("docs"),
        writable=lambda c: c.get("writable") is True,
        by=lambda c: "lawyer",
        format=CitationFormat("Exhibit"),
    )

    def build(configurable):
        return module.build(ToolRequest(configurable, None, SourceCollector(), "fast"))

    assert EXPLORE_TOOL in module.policy.repeat_free
    assert EXPLORE_TOOL in module.policy.concurrent
    assert RELATE_TOOL not in module.policy.repeat_free
    assert [t.name for t in build({"docs": None})] == [EXPLORE_TOOL]
    explore, relate = build({"docs": ["7"], "writable": True})
    assert "[Exhibit 7, Page 3]" in await explore.ainvoke({"name": "Jane Doe"})
    noted = await relate.ainvoke({"source": "Jane Doe", "relation": "advises", "target": "Globex"})
    assert noted == "Noted: Jane Doe advises Globex."
    assert graph.about("Globex", docs=[]).relations[0].by == ["lawyer"]
    graph.close()
