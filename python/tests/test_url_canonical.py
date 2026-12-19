"""Tests for :mod:`agentruntime.url_canonical`."""

from __future__ import annotations

from agentruntime.url_canonical import canonicalize


class TestCanonicalize:
    def test_lowercases_scheme_and_host(self):
        assert canonicalize("HTTP://Example.COM/Path") == "http://example.com/Path"

    def test_strips_utm_and_fbclid(self):
        got = canonicalize("https://example.com/a?utm_source=x&utm_medium=y&fbclid=abc&keep=1")
        assert got == "https://example.com/a?keep=1"

    def test_strips_trailing_sentence_punct(self):
        assert canonicalize("https://example.com/a.") == "https://example.com/a"
        assert canonicalize("https://example.com/a).") == "https://example.com/a"

    def test_empty_path_becomes_root(self):
        assert canonicalize("https://example.com") == "https://example.com/"

    def test_trailing_slash_removed_from_non_root(self):
        assert canonicalize("https://example.com/foo/") == "https://example.com/foo"
        assert canonicalize("https://example.com/") == "https://example.com/"

    def test_drops_fragment(self):
        assert canonicalize("https://example.com/x#section-2") == "https://example.com/x"

    def test_default_ports_removed(self):
        assert canonicalize("http://example.com:80/x") == "http://example.com/x"
        assert canonicalize("https://example.com:443/x") == "https://example.com/x"
        assert canonicalize("http://example.com:8080/x") == "http://example.com:8080/x"

    def test_returns_input_on_garbage(self):
        assert canonicalize("") == ""
        assert canonicalize("not-a-url") == "not-a-url"

    def test_stable_across_variants(self):
        """The whole point of canonicalize: variants collapse to one key."""
        forms = [
            "https://example.com/foo",
            "https://Example.com/foo/",
            "HTTPS://EXAMPLE.COM/foo?utm_source=twitter",
            "https://example.com/foo#top",
        ]
        keys = {canonicalize(u) for u in forms}
        assert len(keys) == 1
