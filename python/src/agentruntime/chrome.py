"""A :class:`agentruntime.browser.Browser` on Chrome, driven with Playwright (SPEC §37.3).

Needs ``kallam-agentruntime[browser]`` and a Chrome on the computer (or Playwright's own Chromium).
Chrome reaches the network only through :class:`PinningProxy`, which checks every
address against the policy and connects to the address it checked.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentruntime.browser import BROWSER_SECONDS, BrowserError, PageView
from agentruntime.mcp import CONNECT_SECONDS, McpNetwork, McpPolicy, McpUrlBlocked, check_hop
from agentruntime.web import site_of

HEAD_BYTES = 64 * 1024
SETTLE_SECONDS = 2.0
NOT_STARTED = "Chrome could not be started"
_REF = re.compile(r"[A-Za-z0-9]{1,32}")
_HOP_HEADERS = ("proxy-connection", "proxy-authorization", "connection", "keep-alive")
# Links and forms that would open another window open in this one, where the site is checked.
_ONE_WINDOW = """
(() => {
  const here = (event) => {
    const el = event.target && event.target.closest && event.target.closest('a[target], form[target]');
    if (el) el.removeAttribute('target');
  };
  document.addEventListener('click', here, true);
  document.addEventListener('submit', here, true);
  window.open = (url) => { if (url) window.location.assign(url); return null; };
})();
"""
_IS_SECRET = "el => el instanceof HTMLInputElement && el.type === 'password'"


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (OSError, asyncio.IncompleteReadError):
        pass
    finally:
        try:
            writer.close()
        except OSError:
            pass


class PinningProxy:
    """An HTTP proxy on loopback: each request's address is checked with ``check_hop``,
    and the connection goes to the address that was checked."""

    def __init__(self, policy: McpPolicy, network: McpNetwork | None = None):
        self.policy = policy
        self.network = network or McpNetwork()
        self._server: asyncio.AbstractServer | None = None
        self.refused: list[str] = []

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    async def _upstream(self, url: str) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        hop = await check_hop(
            url, self.policy, resolve=self.network.resolve, proxy_for=self.network.proxy_for
        )
        if hop.proxy:
            raise McpUrlBlocked("an environment proxy would carry it")
        parts = urlsplit(url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        last: Exception = OSError("no address")
        for address in hop.addresses or (parts.hostname or "",):
            try:
                return await asyncio.wait_for(
                    asyncio.open_connection(address, port), CONNECT_SECONDS
                )
            except (OSError, asyncio.TimeoutError) as err:
                last = err
        raise last

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), CONNECT_SECONDS)
            lines = head[:-4].decode("latin-1").split("\r\n")
            method, target, _version = lines[0].split(" ", 2)
        except (
            OSError,
            ValueError,
            asyncio.TimeoutError,
            asyncio.LimitOverrunError,
            asyncio.IncompleteReadError,
        ):
            writer.close()
            return
        tunnel = method == "CONNECT"
        if tunnel:
            host, _, port = target.rpartition(":")
            url = f"https://{host}/" if port == "443" else f"https://{host}:{port}/"
        else:
            url = target
        try:
            up_reader, up_writer = await self._upstream(url)
        except McpUrlBlocked as err:
            self.refused.append(url)
            writer.write(f"HTTP/1.1 403 Forbidden\r\nconnection: close\r\n\r\n{err}".encode())
            writer.close()
            return
        except (OSError, asyncio.TimeoutError):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nconnection: close\r\n\r\n")
            writer.close()
            return
        if tunnel:
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        else:
            parts = urlsplit(url)
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            kept = [h for h in lines[1:] if h.split(":", 1)[0].strip().lower() not in _HOP_HEADERS]
            request = "\r\n".join([f"{method} {path} HTTP/1.1", *kept, "connection: close"])
            up_writer.write(request.encode("latin-1") + b"\r\n\r\n")
        await asyncio.gather(_pipe(reader, up_writer), _pipe(up_reader, writer))


def outline(snapshot: str) -> str:
    """The snapshot without its link addresses: an agent acts by ref."""
    return "\n".join(
        line for line in snapshot.split("\n") if not line.lstrip().startswith("- /url:")
    )


class ChromeBrowser:
    """One agent's Chrome, with its own profile in ``profile``.

    ``channel`` picks an installed browser (``chrome``, ``msedge``); ``executable`` a
    binary; neither, Playwright's own Chromium. The window is hidden until ``show()``.
    """

    def __init__(
        self,
        profile: str | Path,
        *,
        policy: McpPolicy | None = None,
        network: McpNetwork | None = None,
        channel: str | None = "chrome",
        executable: str | None = None,
        seconds: float = BROWSER_SECONDS,
        visible: bool = False,
        any_site: bool = False,
    ):
        self.profile = str(profile)
        self.visible = visible
        self.any_site = any_site
        self.policy = policy or McpPolicy(call_seconds=seconds)
        self.proxy = PinningProxy(self.policy, network)
        self.channel = channel
        self.executable = executable
        self.seconds = seconds
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self._port = 0
        self._site = ""
        self._blocked = ""
        self._shown = False
        self._frame = ""
        self._lock = asyncio.Lock()

    async def _launch(self, headless: bool, cookies: list | None = None) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as err:  # pragma: no cover
            raise BrowserError(
                "failed", "the browser needs Playwright: install kallam-agentruntime[browser]"
            ) from err
        if self._playwright is None:
            self._playwright = await async_playwright().start()
            self._port = await self.proxy.start()
        Path(self.profile).mkdir(parents=True, exist_ok=True)
        self._context = await self._playwright.chromium.launch_persistent_context(
            self.profile,
            headless=headless,
            # Chrome's own sandbox stays on (Playwright turns it off by default, and Chrome warns of it).
            chromium_sandbox=True,
            channel=None if self.executable else self.channel,
            executable_path=self.executable,
            accept_downloads=False,
            proxy={"server": f"http://127.0.0.1:{self._port}", "bypass": "<-loopback>"},
            args=["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
        )
        self._context.set_default_timeout(self.seconds * 1000)
        await self._context.add_init_script(_ONE_WINDOW)
        if cookies:
            await self._context.add_cookies(cookies)
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()
        self._context.on("page", self._extra_page)
        session = await self._context.new_cdp_session(self._page)
        self._frame = (await session.send("Page.getFrameTree"))["frameTree"]["frame"]["id"]
        session.on(
            "Fetch.requestPaused",
            lambda event: asyncio.ensure_future(self._paused(session, event)),
        )
        await session.send(
            "Fetch.enable", {"patterns": [{"resourceType": "Document", "requestStage": "Request"}]}
        )

    async def _start(self, headless: bool, cookies: list | None = None) -> None:
        try:
            await self._launch(headless, cookies)
        except BrowserError:
            raise
        except Exception as err:
            self._context = self._page = None
            raise BrowserError("failed", f"{NOT_STARTED}: {_reason(err)}") from None

    def _extra_page(self, page: Any) -> None:
        if page is not self._page:
            asyncio.ensure_future(page.close())

    async def _paused(self, session: Any, event: dict) -> None:
        """A document about to be requested: the top-level page stays on its site."""
        url = event["request"]["url"]
        top = event.get("frameId") == self._frame
        away = (
            not self.any_site
            and top
            and not self._shown
            and self._site
            and site_of(url) != self._site
        )
        try:
            if away:
                self._blocked = url
                # No content: the page stays as it is instead of showing an error page.
                await session.send(
                    "Fetch.fulfillRequest", {"requestId": event["requestId"], "responseCode": 204}
                )
            else:
                await session.send("Fetch.continueRequest", {"requestId": event["requestId"]})
        except Exception:
            pass

    def _open(self) -> bool:
        return (
            self._page is not None
            and not self._page.is_closed()
            and self._page.url not in ("", "about:blank")
        )

    async def _blank(self) -> None:
        """No page open, once whatever the failed page was doing has ended."""
        for _ in range(3):
            if self._page.url == "about:blank":
                return
            try:
                await self._page.wait_for_load_state("load", timeout=SETTLE_SECONDS * 1000)
                await self._page.goto("about:blank")
            except Exception:
                pass

    async def _settle(self) -> None:
        await self._page.wait_for_timeout(150)
        for state, seconds in (("load", self.seconds), ("networkidle", SETTLE_SECONDS)):
            try:
                await self._page.wait_for_load_state(state, timeout=seconds * 1000)
            except Exception:
                pass

    async def _view(self) -> PageView:
        blocked, self._blocked = self._blocked, ""
        text = outline(await self._page.aria_snapshot(mode="ai"))
        return PageView(self._page.url, await self._page.title(), text, blocked)

    async def _element(self, ref: str) -> Any:
        if not self._open():
            raise BrowserError("no_page")
        if not _REF.fullmatch(ref):
            raise BrowserError("gone")
        found = self._page.locator(f"aria-ref={ref}")
        try:
            if await found.count() != 1:
                raise BrowserError("gone")
        except BrowserError:
            raise
        except Exception:
            raise BrowserError("gone") from None
        return found

    async def _acted(self, action) -> PageView:
        try:
            await action
        except Exception as err:
            raise BrowserError("failed", _reason(err)) from None
        await self._settle()
        return await self._view()

    async def open(self, url: str) -> PageView:
        async with self._lock:
            if self._context is None:
                await self._start(headless=not self.visible)
            self._site, self._blocked = site_of(url), ""
            try:
                await self._page.goto(url, wait_until="load")
            except Exception as err:
                blocked, self._blocked = self._blocked, ""
                await self._blank()
                if blocked:
                    return PageView("about:blank", "", "", blocked)
                raise BrowserError("failed", _reason(err)) from None
            await self._settle()
            return await self._view()

    async def view(self) -> PageView | None:
        async with self._lock:
            return await self._view() if self._open() else None

    async def click(self, ref: str) -> PageView:
        async with self._lock:
            return await self._acted((await self._element(ref)).click())

    async def fill(self, ref: str, text: str, submit: bool) -> PageView:
        async with self._lock:
            found = await self._element(ref)
            if await found.evaluate(_IS_SECRET):
                raise BrowserError("secret")

            async def typed() -> None:
                await found.fill(text)
                if submit:
                    await found.press("Enter")

            return await self._acted(typed())

    async def select(self, ref: str, option: str) -> PageView:
        async with self._lock:
            found = await self._element(ref)
            try:
                await found.select_option(label=option, timeout=SETTLE_SECONDS * 1000)
            except Exception:
                raise BrowserError("failed", f"there is no option {option}") from None
            await self._settle()
            return await self._view()

    async def press(self, key: str) -> PageView:
        async with self._lock:
            if not self._open():
                raise BrowserError("no_page")
            return await self._acted(self._page.keyboard.press(key))

    async def back(self) -> PageView:
        async with self._lock:
            if not self._open():
                raise BrowserError("no_page")
            try:
                reply = await self._page.go_back(wait_until="load")
            except Exception as err:
                raise BrowserError("failed", _reason(err)) from None
            if reply is None and not self._open():
                await self._page.go_forward(wait_until="load")
                raise BrowserError("failed", "there is no earlier page")
            await self._settle()
            return await self._view()

    async def _relaunch(self, headless: bool) -> None:
        url = self._page.url if self._open() else ""
        try:
            cookies = (await self._context.storage_state())["cookies"]
            await self._context.close()
        except Exception:
            cookies = None
        await self._start(headless, cookies)
        if url:
            self._site = site_of(url)
            try:
                await self._page.goto(url, wait_until="load")
            except Exception:
                pass

    async def show(self) -> None:
        async with self._lock:
            if self._shown or self._context is None:
                return
            self._shown = True
            if not self.visible:
                await self._relaunch(headless=False)

    async def hide(self) -> PageView | None:
        async with self._lock:
            if self._shown:
                if not self.visible:
                    await self._relaunch(headless=True)
                self._shown = False
                self._blocked = ""
            return await self._view() if self._open() else None

    async def picture(self) -> bytes | None:
        """The page as the browser shows it now, as a JPEG."""
        async with self._lock:
            if not self._open():
                return None
            return await self._page.screenshot(type="jpeg", quality=60)

    async def close(self) -> None:
        async with self._lock:
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = self._page = None
            if self._playwright is not None:
                await self._playwright.stop()
                self._playwright = None
            await self.proxy.close()


def _reason(err: Exception) -> str:
    first = str(err).strip().split("\n", 1)[0]
    return first.rsplit(": ", 1)[-1] if first.startswith(("Page.", "Locator.")) else first


__all__ = ["NOT_STARTED", "ChromeBrowser", "PinningProxy", "outline"]
