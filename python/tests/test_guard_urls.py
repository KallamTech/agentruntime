from agentruntime.guard import find_urls


def test_web_addresses_are_found_in_linear_time():
    import time

    text = "see _x.evil.com/a, a..b.io/?q www.k.dev and 1.2/3 http://h/i end.of.line"
    assert list(find_urls(text)) == ["evil.com/a,", "b.io/?q", "www.k.dev", "http://h/i"]
    started = time.process_time()
    for part in ("a.", "a-", "a-" * 31 + ".", "."):
        assert not list(find_urls(part * (200_000 // len(part))))
    assert time.process_time() - started < 5
