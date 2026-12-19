import pytest

from agentruntime.scratchpad import HEADER, MAX_KEY_CHARS, marked, render, size, written


class TestWritten:
    def test_new_keys_append_in_order(self):
        notes, result = written([], "b", "two", 100)
        notes, _ = written(notes, "a", "one", 100)

        assert notes == [{"key": "b", "text": "two"}, {"key": "a", "text": "one"}]
        assert result == "Saved note b."

    def test_rewrite_replaces_in_place_and_drops_the_mark(self):
        notes = [{"key": "a", "text": "old", "outside": True}, {"key": "b", "text": "x"}]

        after, _ = written(notes, " a ", " new ", 100)

        assert after == [{"key": "a", "text": "new"}, {"key": "b", "text": "x"}]

    def test_empty_text_deletes(self):
        after, result = written([{"key": "a", "text": "x"}], "a", "  ", 100)

        assert (after, result) == ([], "Deleted note a.")

    def test_deleting_a_missing_key_changes_nothing(self):
        notes = [{"key": "a", "text": "x"}]

        assert written(notes, "b", "", 100) == (notes, "No note b.")

    @pytest.mark.parametrize("key", ["", "   ", "k" * (MAX_KEY_CHARS + 1)])
    def test_bad_keys_raise(self, key):
        with pytest.raises(ValueError):
            written([], key, "x", 100)

    def test_over_the_limit_raises(self):
        with pytest.raises(ValueError, match="limited to 5 characters"):
            written([{"key": "a", "text": "bc"}], "d", "ef", 5)

    def test_a_replacement_counts_only_its_new_text(self):
        after, _ = written([{"key": "a", "text": "bcde"}], "a", "b", 5)

        assert size(after) == 2

    def test_size_counts_code_points(self):
        assert size([{"key": "é", "text": "📄"}]) == 2


def test_marked_sets_or_clears_the_mark_on_touched_keys_only():
    notes = [{"key": "a", "text": "1"}, {"key": "b", "text": "2", "outside": True}]

    assert marked(notes, ["a"], True) == [
        {"key": "a", "text": "1", "outside": True},
        {"key": "b", "text": "2", "outside": True},
    ]
    assert marked(notes, ["b"], False)[1] == {"key": "b", "text": "2"}


def test_render():
    assert render([]) == ""
    assert render([{"key": "a", "text": "1"}, {"key": "b", "text": "2", "outside": True}]) == (
        f"{HEADER}\n- a: 1\n- b (written after reading outside content): 2"
    )
