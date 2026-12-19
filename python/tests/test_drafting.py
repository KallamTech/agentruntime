from datetime import datetime, timedelta, timezone

import pytest

import agentruntime
from agentruntime.citations import SourceCollector
from agentruntime.drafting import (
    DRAFTING_GUIDANCE,
    EDIT_DRAFT,
    LIST_DRAFTS,
    MAX_DESCRIPTION_CHARS,
    MAX_DRAFT_CHARS,
    READ_DRAFT,
    WRITE_DRAFT,
    DraftEdit,
    DraftError,
    DraftVersion,
    Selection,
    SqliteDraftStore,
    apply_edit,
    drafting_module,
    format_draft,
    iso_time,
)
from agentruntime.host import ToolRequest


def _clock():
    at = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    def tick():
        at[0] += timedelta(seconds=1)
        return at[0]

    return tick


def _tools(module, configurable=None):
    request = ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="fast"
    )
    return {t.name: t for t in module.build(request)}


def test_apply_edit_keeps_the_draft_within_the_cap_in_code_points():
    base = "x" * (MAX_DRAFT_CHARS - 10)
    assert len(apply_edit(base, DraftEdit("append", "y" * 8))) == MAX_DRAFT_CHARS
    with pytest.raises(DraftError, match=f"this one would have {MAX_DRAFT_CHARS + 1}"):
        apply_edit(base, DraftEdit("append", "y" * 9))
    edit = DraftEdit("replace_selection", "a", selection=Selection(1, 2))
    assert apply_edit("😀" * 3, edit) == "😀a😀"


def test_apply_edit_rejects_selections_that_are_not_whole_numbers():
    with pytest.raises(DraftError):
        apply_edit("One.", DraftEdit("replace_selection", "x", selection=Selection(0.5, 2)))
    with pytest.raises(DraftError):
        apply_edit("One.", DraftEdit("replace_selection", "x", selection=Selection(True, 2)))


def test_store_persists_drafts_versions_and_proposals(tmp_path):
    path = str(tmp_path / "drafts.db")
    store = SqliteDraftStore(path, clock=_clock())
    made = store.create("Memo", "# Memo", "agent")
    store.apply(made.draft, DraftEdit("append", "Body."), "agent")
    store.propose(made.draft, DraftEdit("replace", "New."), "agent")
    store.close()
    again = SqliteDraftStore(path)
    assert again.get(made.draft).content == "# Memo\n\nBody."
    assert [v.version for v in again.versions(made.draft)] == [1, 2]
    assert len(again.pending(made.draft)) == 1
    again.close()


def test_versions_are_stamped_in_utc_with_milliseconds():
    local = timezone(timedelta(hours=2))
    store = SqliteDraftStore(":memory:", clock=lambda: datetime(2026, 5, 2, 5, 4, 5, 67890, local))
    assert store.create("Memo", "x", "agent").at == "2026-05-02T03:04:05.067Z"
    assert iso_time(datetime(1970, 1, 1, tzinfo=timezone.utc)) == "1970-01-01T00:00:00.000Z"
    store.close()


def test_a_removed_draft_id_is_never_reused():
    store = SqliteDraftStore(":memory:")
    first = store.create("One", "x", "agent")
    store.remove(first.draft)
    assert store.create("Two", "x", "agent").draft != first.draft
    store.close()


def test_descriptions_are_cut_and_a_failed_accept_stays_pending():
    store = SqliteDraftStore(":memory:", clock=_clock())
    made = store.create("Memo", "Alpha beta.", "agent", "d" * 400)
    assert len(made.description) == MAX_DESCRIPTION_CHARS
    edit = DraftEdit("replace_selection", "Gamma", selection=Selection(0, 5))
    proposal = store.propose(made.draft, edit, "agent")
    store.apply(made.draft, DraftEdit("replace", "Other text."), "user")
    with pytest.raises(DraftError, match="changed since proposal"):
        store.decide(proposal.id, True, "user")
    assert len(store.pending(made.draft)) == 1
    assert store.decide(proposal.id, False, "user") is None
    with pytest.raises(DraftError, match="someone who made it"):
        store.decide(proposal.id, True, " ")
    store.close()


async def test_a_run_sees_the_drafts_it_creates_even_when_the_host_lists_none():
    store = SqliteDraftStore(":memory:")
    seen = []

    async def on_create(configurable, info):
        seen.append(info)

    module = drafting_module(store, drafts=lambda c: [], on_create=on_create)
    tools = _tools(module)
    created = await tools[WRITE_DRAFT].ainvoke({"title": "Memo", "content": "# Memo"})
    assert created == "Draft 1 created: Memo (version 1)."
    assert [i.id for i in seen] == ["1"]
    assert await tools[LIST_DRAFTS].ainvoke({}) == "1: Memo (version 1)"
    edited = await tools[EDIT_DRAFT].ainvoke(
        {"draft": "1", "operation": "append", "content": "More."}
    )
    assert edited == "Draft 1 updated to version 2 (added at the end)."
    assert await _tools(module)[READ_DRAFT].ainvoke({"draft": "1"}) == "No draft 1."
    store.close()


async def test_list_drafts_shows_at_most_fifty():
    store = SqliteDraftStore(":memory:")
    for i in range(1, 53):
        store.create(f"Draft {i}", "x", "agent")
    lines = (await _tools(drafting_module(store))[LIST_DRAFTS].ainvoke({})).split("\n")
    assert len(lines) == 51
    assert lines[0] == "52: Draft 52 (version 1)"
    assert lines[50] == "(2 more not listed)"
    store.close()


def test_reads_are_concurrent_and_repeatable_and_the_guidance_is_exported():
    module = drafting_module(SqliteDraftStore(":memory:"))
    assert module.policy.concurrent == frozenset({READ_DRAFT, LIST_DRAFTS})
    assert not module.policy.repeat_free
    version = DraftVersion("3", 1, "T", "C", "", "a", "")
    assert format_draft(version, 2) == "Draft 3: T (version 1 of 2)\n\nC"
    assert "never contains the draft's body" in DRAFTING_GUIDANCE
    assert agentruntime.DRAFTING_GUIDANCE is DRAFTING_GUIDANCE
    assert agentruntime.drafting_module is drafting_module
