"""Tests for the per-session retrieved-context dedup index."""

from agentruntime.retrieved_context import RetrievedContext


def test_register_new_then_seen():
    ctx = RetrievedContext()
    key = RetrievedContext.chunk_key(49, 6)
    # First time → newly registered (caller emits content).
    assert ctx.register(key, kind="page", label="[Exhibit 49, Page 6]") is True
    assert ctx.seen(key) is True
    # Second time → already present (caller emits a reference).
    assert ctx.register(key, kind="page", label="[Exhibit 49, Page 6]") is False


def test_reference_keeps_label():
    ctx = RetrievedContext()
    key = RetrievedContext.chunk_key(49, 6)
    ctx.register(key, kind="page", label="[Exhibit 49, Page 6]")
    ref = ctx.reference(key)
    assert "[Exhibit 49, Page 6]" in ref
    assert "already retrieved" in ref.lower()


def test_keys_match_across_tools():
    """case_search and read_pages_content must produce the same key for
    the same chunk so dedup works across tools."""
    assert RetrievedContext.chunk_key("49", 6) == RetrievedContext.chunk_key(49, 6)


def test_serialize_round_trip_preserves_order_and_meta():
    ctx = RetrievedContext()
    ctx.register("a", kind="page", label="A")
    ctx.register("b", kind="summary", label="B")
    ctx.register("a", kind="page", label="A")  # bump refs on a

    blob = ctx.serialize()
    restored = RetrievedContext.from_state(blob)

    assert [it["key"] for it in restored.serialize()["items"]] == ["a", "b"]
    assert restored.seen("a") and restored.seen("b")
    # ref-count survived the round trip.
    a_item = next(it for it in restored.serialize()["items"] if it["key"] == "a")
    assert a_item["refs"] == 2


def test_index_lines_labels_only():
    ctx = RetrievedContext()
    ctx.register(RetrievedContext.chunk_key(49, 6), kind="page", label="[Exhibit 49, Page 6]")
    ctx.register(RetrievedContext.summary_key(7), kind="summary", label="Exhibit 7 summary")
    lines = ctx.index_lines()
    assert "page: [Exhibit 49, Page 6]" in lines
    assert "summary: Exhibit 7 summary" in lines


def test_lru_bound():
    ctx = RetrievedContext()
    # Register more than the cap; oldest should evict and become unseen.
    for i in range(600):
        ctx.register(f"k{i}", kind="page", label=f"L{i}")
    assert len(ctx) <= 500
    assert not ctx.seen("k0")  # evicted
    assert ctx.seen("k599")  # most recent kept


def test_from_state_handles_garbage():
    assert len(RetrievedContext.from_state(None)) == 0
    assert len(RetrievedContext.from_state({})) == 0
    assert len(RetrievedContext.from_state({"items": "nope"})) == 0
