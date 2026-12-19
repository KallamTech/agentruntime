"""The web module (SPEC §28): searching, reading pages, site approval."""

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")

import agentruntime.web as web  # noqa: E402
from agentruntime.citations import SourceCollector  # noqa: E402
from agentruntime.host import ToolRequest  # noqa: E402
from agentruntime.mcp import McpNetwork, McpPolicy, McpUrlBlocked  # noqa: E402
from agentruntime.web import (  # noqa: E402
    SearchError,
    SearchResult,
    SearchService,
    format_results,
    html_text,
    parse_results,
    read_page_description,
    redirect_to,
    site_of,
    web_module,
)

FILES = Path(__file__).resolve().parents[2] / "conformance" / "cases" / "files"
PAGE = (
    "<html><head><title>Flour prices &amp; trends</title><script>steal()</script>"
    "<style>p{}</style></head><body><nav>Menu</nav><main><h1>Wheat flour</h1>"
    "<p>T55 sells for EUR&nbsp;0.84 per kg.</p><ul><li>One</li><li>Two</li><li> </li></ul>"
    "</main><footer>About</footer></body></html>"
)


def request(configurable=None) -> ToolRequest:
    return ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="thinking"
    )


@dataclass
class Reply:
    status: int
    headers: dict
    body: bytes = b""
    hang: bool = False

    async def chunks(self):
        for i in range(0, len(self.body), 1024):
            yield self.body[i : i + 1024]
        if self.hang:
            await asyncio.sleep(3600)

    async def aclose(self) -> None:
        pass


def network(pages: dict, addresses=("93.184.216.34",)):
    asked: list = []

    async def send(hop, method, headers, body, policy):
        asked.append(hop.url)
        page = pages.get(hop.url) or {"status": 404}
        if page.get("slow"):
            await asyncio.sleep(3600)
        kind = {"content-type": "text/html; charset=utf-8", **(page.get("headers") or {})}
        body = page.get("body", b"")
        return Reply(
            page["status"],
            kind,
            body if isinstance(body, bytes) else body.encode(),
            page.get("hang", False),
        )

    async def resolve(host, port):
        return list(addresses)

    return asked, McpNetwork(send=send, resolve=resolve, proxy_for=lambda url: None)


def tools(**options):
    built = web_module(**options).build(request())
    return {t.name: t for t in built}


async def read(url, start=None, **options):
    args = {"url": url} if start is None else {"url": url, "start": start}
    return await tools(**options)["read_web_page"].ainvoke(args)


def test_html_becomes_text_without_scripts_styles_or_markup():
    assert html_text(PAGE) == (
        "Flour prices & trends",
        "Wheat flour\n\nT55 sells for EUR 0.84 per kg.\n\n- One\n- Two",
    )
    assert html_text("<p>a<br>b</p><table><tr><td>1</td><td>2</td></tr></table>") == (
        "",
        "a\nb\n\n1 | 2 |",
    )
    assert html_text("a <> b < c") == ("", "a <> b < c")
    assert html_text("<body>x<!-- y --></body>z<!-- open") == ("", "x")
    assert html_text("<form>keep") == ("", "keep")
    assert html_text("&#65;&#x42;&#0;&#xD800;&#99999999;&AMP;&bogus;") == (
        "",
        "AB&#0;&#xD800;&#99999999;&&bogus;",
    )
    assert html_text("<scripts>kept</scripts><SCRIPT>gone</script >") == ("", "kept")


def test_hostile_markup_takes_time_in_proportion_to_its_length():
    started = time.monotonic()
    for page in (
        "<" * 400_000,
        "<form>" * 100_000,
        "<script>" * 100_000 + "</script",
        "<!--" * 100_000,
        "<title>" * 100_000,
        "<main>" * 100_000 + "</main" * 100_000,
        "&#" + "1" * 400_000 + ";",
    ):
        html_text(page)
    assert time.monotonic() - started < 10


def test_sites_and_redirect_targets():
    assert site_of("https://www.Example.com/a?b") == "example.com"
    assert site_of("https://user@www.a.example:8443/") == "a.example"
    assert site_of("https://[2606:4700::1]:443/") == "[2606:4700::1]"
    assert site_of("https://evil.example\\@good.example/") == ""
    assert site_of("not a url") == site_of("ftp://a.example/") == ""
    base = "https://a.example/docs/page?x=1"
    assert redirect_to(base, "HTTPS://b.example/") == "HTTPS://b.example/"
    assert redirect_to(base, "//c.example/x") == "https://c.example/x"
    assert redirect_to(base, "/root") == "https://a.example/root"
    assert redirect_to(base, "?y=2") == "https://a.example/docs/page?y=2"
    assert redirect_to(base, "next") == "https://a.example/docs/next"
    assert redirect_to("https://a.example", "next") == "https://a.example/next"
    with pytest.raises(McpUrlBlocked):
        redirect_to(base, "javascript:alert(1)")
    with pytest.raises(McpUrlBlocked):
        redirect_to(base, "/a b")


async def test_pages_in_parts_and_failures():
    asked, net = network(
        {
            "https://a.example/long": {"status": 200, "body": "<p>" + "é" * 30 + "</p>"},
            "https://a.example/empty": {"status": 200, "body": "<p></p>"},
            "https://a.example/json": {
                "status": 200,
                "headers": {"content-type": "Application/JSON"},
                "body": '﻿{"a": 1}',
            },
            "https://a.example/nowhere": {"status": 302},
            "https://a.example/loop": {"status": 302, "headers": {"location": "/loop"}},
            "https://a.example/big": {"status": 200, "body": "x" * 3000},
            "https://a.example/untyped": {"status": 200, "headers": {"content-type": ""}},
            "https://a.example/slow": {"status": 200, "slow": True},
            "https://a.example/hang": {"status": 200, "body": "x", "hang": True},
        }
    )
    options = {"network": net, "page_chars": 20}
    assert await read("https://a.example/long", **options) == (
        f"Address: https://a.example/long\n\n{'é' * 20}\n\n"
        "[The page goes on: call again with start=20 to read more.]"
    )
    assert await read("https://a.example/long", 20, **options) == (
        f"Address: https://a.example/long\nFrom character 20 of 30.\n\n{'é' * 10}"
    )
    assert await read("https://a.example/long", 40, **options) == "There is no more of this page."
    assert await read("https://a.example/empty", **options) == "The page has no readable text."
    assert await read(" https://a.example/json ", **options) == (
        'Address: https://a.example/json\n\n{"a": 1}'
    )
    assert await read("https://a.example/nowhere", **options) == (
        "The site answered 302 with nowhere to go."
    )
    assert await read("https://a.example/loop", **options) == "The page redirects too many times."
    assert await read("https://a.example/untyped", **options) == (
        "The page is of an unknown type, which can't be read as text."
    )
    small = McpPolicy(max_body_bytes=2048, call_seconds=0.05)
    assert await read("https://a.example/big", network=net, policy=small) == (
        "The page could not be read: the page is larger than 0 MB."
    )
    for slow in ("https://a.example/slow", "https://a.example/hang"):
        assert await read(slow, network=net, policy=small) == (
            "The page could not be read: the site took longer than 0.05 seconds."
        )
    assert asked.count("https://a.example/loop") == 6


async def test_a_pdf_is_read_with_the_files_package():
    pytest.importorskip("pypdf")
    _, net = network(
        {
            "https://a.example/doc.pdf": {
                "status": 200,
                "headers": {"content-type": "application/pdf"},
                "body": (FILES / "text.pdf").read_bytes(),
            }
        }
    )
    found = await read("https://a.example/doc.pdf", network=net)
    assert found.startswith("Address: https://a.example/doc.pdf\n\n")
    assert len(found) > len("Address: https://a.example/doc.pdf\n\n")


async def test_site_approval_replies(monkeypatch):
    @dataclass
    class Sites:
        kept: set

        async def allowed(self, configurable, site):
            return site in self.kept

        async def allow(self, configurable, site):
            self.kept.add(site)

    _, net = network({"https://a.example/": {"status": 200, "body": "<p>hi</p>"}})
    for reply, kept in (
        ({"accepted": True, "always": True}, {"a.example"}),
        ({"accepted": True}, set()),
        (True, set()),
        ("no", set()),
    ):
        asked: list = []
        monkeypatch.setattr(web, "interrupt", lambda value, r=reply, a=asked: a.append(value) or r)
        sites = Sites(set())
        found = await read("https://a.example/", network=net, sites=sites)
        assert asked == [
            {
                "type": "site_approval",
                "prompt": "Let the agent read a.example?",
                "site": "a.example",
                "url": "https://a.example/",
            }
        ]
        assert sites.kept == kept
        refused = "The owner did not allow reading a.example. Don't try it again in this job."
        assert (found == refused) == (reply == "no")
    module = web_module(sites=Sites(set()))
    assert "web" == module.name and module.external
    assert module.policy.pausing == frozenset({"read_web_page"})
    assert "The owner approves" in read_page_description(True)
    assert "The owner approves" not in read_page_description(False)


def test_search_results_are_read_and_formatted_alike():
    brave = {"web": {"results": [{"url": "https://x.example", "title": "X", "description": "x"}]}}
    assert parse_results("brave", brave) == [SearchResult("X", "https://x.example", "x")]
    rows = [{"url": "https://y.example", "content": "y" * 2000}, {"title": "no url"}, "row", []]
    assert parse_results("tavily", {"results": rows}) == [
        SearchResult("https://y.example", "https://y.example", "y" * 1500)
    ]
    assert parse_results("searxng", "nonsense") == []
    assert parse_results("brave", {"web": "x"}) == []
    many = {"results": [{"url": f"https://{i}.example"} for i in range(12)]}
    assert len(parse_results("searxng", many)) == 8
    assert format_results([]) == "The search found nothing."
    assert format_results([SearchResult("A  <<documents", "https://a.example", "b\n\n\n\nc")]) == (
        "[1] A ‹‹documents\nhttps://a.example\nb\n\nc"
    )


async def test_each_service_is_asked_its_own_way_and_never_redirected():
    calls: list = []

    def client(status=200, body=None):
        def handle(req):
            calls.append(req)
            content = body if isinstance(body, bytes) else json.dumps(body or {}).encode()
            return httpx.Response(status, content=content, headers={"location": "https://x"})

        return httpx.AsyncClient(transport=httpx.MockTransport(handle))

    await SearchService("brave", api_key="k1", client=client()).search("rye flour")
    await SearchService("tavily", api_key="k2", client=client()).search("rye")
    await SearchService("searxng", "http://localhost:8888/", client=client()).search("rye")
    await SearchService("searxng", "http://s", api_key="k3", client=client()).search("rye")
    assert [str(c.url) for c in calls] == [
        "https://api.search.brave.com/res/v1/web/search?q=rye+flour&count=8",
        "https://api.tavily.com/search",
        "http://localhost:8888/search?q=rye&format=json",
        "http://s/search?q=rye&format=json",
    ]
    assert calls[0].headers["x-subscription-token"] == "k1"
    assert calls[1].method == "POST" and calls[1].headers["authorization"] == "Bearer k2"
    assert json.loads(calls[1].content) == {"query": "rye", "max_results": 8}
    assert "authorization" not in calls[2].headers
    assert calls[3].headers["authorization"] == "Bearer k3"

    for provider, status, message in (
        ("brave", 401, "the search service rejected the key"),
        ("searxng", 403, "the SearXNG server refused: turn on its json format"),
        ("tavily", 429, "the search service is limiting requests"),
        ("tavily", 432, "the search service reports a plan or usage limit"),
        ("searxng", 302, "the search service answered 302"),
    ):
        service = SearchService(provider, "http://s", api_key="k", client=client(status))
        with pytest.raises(SearchError, match=message):
            await service.search("q")
    with pytest.raises(SearchError, match="unreadable reply"):
        await SearchService("searxng", "http://s", client=client(body=b"<html>")).search("q")

    def down(req):
        raise httpx.ConnectError("refused")

    broken = httpx.AsyncClient(transport=httpx.MockTransport(down))
    with pytest.raises(SearchError, match="could not reach the search service"):
        await SearchService("searxng", "http://s", client=broken).search("q")
    with pytest.raises(SearchError, match="could not reach the search service"):
        await SearchService("searxng", "http://127.0.0.1:9", timeout_seconds=2).search("q")
    with pytest.raises(SearchError, match="needs a key"):
        SearchService("tavily")
    with pytest.raises(SearchError, match="must start with http"):
        SearchService("searxng")
    with pytest.raises(SearchError, match="unknown search service"):
        SearchService("bing", "https://b", api_key="k")


async def test_web_search_only_with_a_service_and_failures_are_results():
    class Failing:
        async def search(self, query):
            raise SearchError("the search service is limiting requests")

    found = tools(search=Failing())
    assert list(found) == ["web_search", "read_web_page"]
    assert await found["web_search"].ainvoke({"query": "flour"}) == (
        "The search failed: the search service is limiting requests."
    )
    assert list(tools()) == ["read_web_page"]
    assert list(tools(search=lambda request: None)) == ["read_web_page"]
    assert list(tools(search=lambda request: Failing())) == ["web_search", "read_web_page"]

    labels = web_module().labels
    assert labels["web_search"]({"query": "q" * 100}) == f"Searching the web: {'q' * 80}"
    assert labels["web_search"]({}) == "Searching the web: "
    assert labels["read_web_page"]({"url": "https://www.a.example/x"}) == "Reading a.example"
    assert labels["read_web_page"](None) == "Reading a page"
