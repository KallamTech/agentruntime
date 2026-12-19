"""ChromeBrowser and its proxy. The browser tests need Playwright and a Chrome on this computer;
AGENTRUNTIME_BROWSER_REQUIRED=1 fails them instead of skipping. AGENTRUNTIME_BROWSER_HEADED=1 also opens a window."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from agentruntime.browser import BrowserError
from agentruntime.chrome import NOT_STARTED, ChromeBrowser, PinningProxy, outline
from agentruntime.mcp import McpNetwork, McpPolicy

LOOPBACK = McpPolicy(allow_loopback=True, call_seconds=15)
DIRECT = McpNetwork(proxy_for=lambda url: None)

HOME = """<title>Mill shop</title><main>
<h1>Mill shop</h1>
<a href="/flour">Flour</a>
<a href="{other}/elsewhere?account=7">Our bank</a>
<a href="/flour" target="_blank">Flour in a new window</a>
<form action="/found"><label>Find <input name="q"></label><button>Search</button></form>
<label>Year <select name="year"><option>2024</option><option>2025</option></select></label>
<label>Password <input type="password" name="p"></label>
<img src="http://169.254.169.254/latest">
</main>"""


async def _site(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
    except (asyncio.IncompleteReadError, OSError):
        writer.close()
        return
    target = head.split(" ", 2)[1]
    port = writer.get_extra_info("sockname")[1]
    other = f"http://localhost:{port}"
    parts = urlsplit(target)
    status, location, body, cookie = "200 OK", "", "", ""
    if parts.path == "/":
        body = HOME.format(other=other)
    elif parts.path == "/flour":
        body = "<title>Flour</title><p>T55 costs EUR 0.84 per kg.</p>"
    elif parts.path == "/found":
        found = parse_qs(parts.query).get("q", [""])[0]
        body = f"<title>Found</title><p>Results for {found}</p>"
    elif parts.path == "/elsewhere":
        body = "<title>Bank</title><p>Elsewhere.</p>"
    elif parts.path == "/cookie":
        sent = next((h for h in head.split("\r\n") if h.lower().startswith("cookie:")), "none")
        body, cookie = f"<title>Cookie</title><p>{sent}</p>", "visit=1; Path=/"
    elif parts.path == "/moved":
        status, location = "302 Found", f"{other}/elsewhere"
    elif parts.path == "/hop":
        status, location = "302 Found", "/flour"
    else:
        status = "404 Not Found"
    data = body.encode()
    lines = [
        f"HTTP/1.1 {status}",
        "content-type: text/html; charset=utf-8",
        f"content-length: {len(data)}",
        "connection: close",
        *([f"location: {location}"] if location else []),
        *([f"set-cookie: {cookie}"] if cookie else []),
    ]
    writer.write("\r\n".join(lines).encode() + b"\r\n\r\n" + data)
    await writer.drain()
    writer.close()


@pytest.fixture
async def site():
    server = await asyncio.start_server(_site, "127.0.0.1", 0)
    yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    server.close()


async def _through(port: int, request: bytes, then: bytes = b"") -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    if then:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(then)
    data = await asyncio.wait_for(reader.read(-1), 10)
    writer.close()
    return data


async def test_proxy_forwards_a_checked_address_and_refuses_the_rest(site):
    proxy = PinningProxy(LOOPBACK, DIRECT)
    port = await proxy.start()
    host = site.removeprefix("http://")
    try:
        plain = await _through(
            port,
            f"GET {site}/flour HTTP/1.1\r\nhost: {host}\r\nproxy-connection: keep-alive\r\n\r\n".encode(),
        )
        assert b"T55 costs" in plain
        tunnelled = await _through(
            port,
            f"CONNECT {host} HTTP/1.1\r\nhost: {host}\r\n\r\n".encode(),
            f"GET /flour HTTP/1.1\r\nhost: {host}\r\n\r\n".encode(),
        )
        assert b"T55 costs" in tunnelled
        private = await _through(port, b"CONNECT 10.0.0.7:443 HTTP/1.1\r\n\r\n")
        assert private.startswith(b"HTTP/1.1 403") and b"non-public" in private
        plain_http = await _through(port, b"GET http://169.254.169.254/latest HTTP/1.1\r\n\r\n")
        assert plain_http.startswith(b"HTTP/1.1 403")
        assert proxy.refused == ["https://10.0.0.7/", "http://169.254.169.254/latest"]
        assert await _through(port, b"nonsense\r\n\r\n") == b""
        dead = await _through(port, b"CONNECT 127.0.0.1:1 HTTP/1.1\r\n\r\n")
        assert dead.startswith(b"HTTP/1.1 502")
    finally:
        await proxy.close()


def test_outline_leaves_out_link_addresses():
    snapshot = '- link "Flour" [ref=e2]:\n  - /url: /flour\n- paragraph [ref=e3]: /url: kept'
    assert outline(snapshot) == '- link "Flour" [ref=e2]:\n- paragraph [ref=e3]: /url: kept'


def _chrome(tmp_path: Path) -> ChromeBrowser:
    required = os.environ.get("AGENTRUNTIME_BROWSER_REQUIRED") == "1"
    try:
        import playwright  # noqa: F401
    except ImportError:
        if required:
            raise
        pytest.skip("Playwright is not installed")
    return ChromeBrowser(tmp_path / "profile", policy=LOOPBACK, network=DIRECT, seconds=15)


async def _opened(browser: ChromeBrowser, url: str):
    try:
        return await browser.open(url)
    except BrowserError as err:
        if os.environ.get("AGENTRUNTIME_BROWSER_REQUIRED") == "1" or not str(err).startswith(
            NOT_STARTED
        ):
            raise
        await browser.close()
        pytest.skip(str(err))


def _ref(text: str, label: str) -> str:
    line = next(line for line in text.split("\n") if label in line)
    return line.split("[ref=")[1].split("]")[0]


async def test_chrome_reads_and_acts_and_stays_on_its_site(site, tmp_path):
    browser = _chrome(tmp_path)
    with pytest.raises(BrowserError) as none:
        await browser.click("e1")
    assert none.value.code == "no_page"
    assert await browser.view() is None and await browser.picture() is None
    home = await _opened(browser, site + "/")
    try:
        assert home.title == "Mill shop" and home.url == site + "/" and not home.blocked
        assert 'link "Flour" [ref=' in home.text and "/url:" not in home.text
        assert browser.proxy.refused == ["http://169.254.169.254/latest"]

        flour = await browser.click(_ref(home.text, 'link "Flour"'))
        assert flour.url == site + "/flour" and "T55 costs" in flour.text
        home = await browser.back()
        assert home.url == site + "/"

        new_window = await browser.click(_ref(home.text, "new window"))
        assert new_window.url == site + "/flour"
        home = await browser.back()

        found = await browser.fill(_ref(home.text, 'textbox "Find"'), "rye flour", True)
        assert found.url == site + "/found?q=rye+flour" and "Results for rye flour" in found.text
        home = await browser.back()

        chosen = await browser.select(_ref(home.text, "combobox"), "2025")
        assert chosen.url == site + "/"
        with pytest.raises(BrowserError) as missing:
            await browser.select(_ref(home.text, "combobox"), "1999")
        assert missing.value.code == "failed" and "no option 1999" in str(missing.value)
        with pytest.raises(BrowserError) as secret:
            await browser.fill(_ref(home.text, 'textbox "Password"'), "hunter2", False)
        assert secret.value.code == "secret"
        for ref in ("zz99", "not a ref"):
            with pytest.raises(BrowserError) as gone:
                await browser.click(ref)
            assert gone.value.code == "gone"

        stayed = await browser.click(_ref(home.text, "Our bank"))
        assert stayed.url == site + "/" and stayed.blocked.endswith("/elsewhere?account=7")
        assert (await browser.view()).blocked == ""

        scrolled = await browser.press("End")
        assert scrolled.url == site + "/"
        assert (await browser.picture())[:2] == b"\xff\xd8"

        moved = await browser.open(site + "/moved")
        assert moved.url == "about:blank" and moved.blocked.endswith("/elsewhere")
        hop = await browser.open(site + "/hop")
        assert hop.url == site + "/flour"
        with pytest.raises(BrowserError) as refused:
            await browser.open("https://10.0.0.7/")
        assert refused.value.code == "failed"

        assert await browser.view() is None

        if os.environ.get("AGENTRUNTIME_BROWSER_HEADED") == "1":
            await browser.open(site + "/cookie")
            await browser.show()
            await browser.show()
            assert "visit=1" in (await browser.hide()).text
            await browser.show()
            await browser._page.goto(site.replace("127.0.0.1", "localhost") + "/elsewhere")
            left = await browser.hide()
            assert left.url.endswith("/elsewhere") and "Elsewhere." in left.text
            assert (await browser.hide()).url == left.url
    finally:
        await browser.close()
    assert await browser.view() is None


@pytest.mark.skipif(os.environ.get("AGENTRUNTIME_BROWSER_HEADED") != "1", reason="opens a window")
async def test_a_visible_chrome_is_handed_over_and_back_without_starting_again(site, tmp_path):
    pytest.importorskip("playwright")
    browser = ChromeBrowser(
        tmp_path / "profile", policy=LOOPBACK, network=DIRECT, seconds=15, visible=True
    )
    try:
        opened = await browser.open(site + "/cookie")
        page = browser._page
        await browser.show()
        # Not started again: the same page, not loaded again.
        assert (await browser.hide()).text == opened.text
        assert browser._page is page
        assert "/elsewhere" in (await browser.open(site + "/moved")).blocked
    finally:
        await browser.close()


async def test_a_chrome_for_any_site_lets_the_page_move(site, tmp_path):
    pytest.importorskip("playwright")
    browser = ChromeBrowser(
        tmp_path / "profile", policy=LOOPBACK, network=DIRECT, seconds=15, any_site=True
    )
    try:
        moved = await _opened(browser, site + "/moved")
        assert not moved.blocked
        assert "/elsewhere" in moved.url
    finally:
        await browser.close()
