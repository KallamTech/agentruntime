"""MCP servers' tools as a module, over streamable HTTP (SPEC §10). Needs ``kallam-agentruntime[mcp]``.

A small JSON-RPC client of AgentRuntime's own, so the transport is the same in both
languages and every hop is ours to check. Each request and each redirect is
checked against an :class:`McpPolicy` before it is sent; the connection then
goes to the address that was checked (no DNS rebinding in between), redirects
are followed here so a hop to another origin loses the server's headers, and
replies are read under byte caps and a deadline.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Optional, Protocol
from urllib.parse import urlsplit

from langchain_core.tools import StructuredTool

from agentruntime.guard import neutralise
from agentruntime.modules import ToolModule

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
MCP_MODULE = "mcp"
DISCOVERY_SECONDS = 20.0
CLOSE_SECONDS = 2.0
CONNECT_SECONDS = 10.0
DISCOVERY_TTL_SECONDS = 60.0
DISCOVERY_KEPT = 512
MAX_REDIRECTS = 5
MAX_PAGES = 20
MAX_TOOL_NAME = 64
MAX_DESCRIPTION_CHARS = 1_000
MAX_PROPERTY_DESCRIPTION_CHARS = 300
MAX_PROPERTIES = 64
MAX_SCHEMA_PROPERTIES = 256
MAX_SCHEMA_DEPTH = 3
INVALID_ARGUMENTS = "Received tool input did not match expected schema"
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
PROPERTY_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_REDIRECTS = (301, 302, 303, 307, 308)

MCP_BLOCKED_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "168.63.129.16/32",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "2001::/23",
        "2001:db8::/32",
        "2002::/16",
        "3fff::/20",
    )
)
GLOBAL_UNICAST_V6 = ipaddress.ip_network("2000::/3")
_LOOPBACK_NETWORKS = (ipaddress.ip_network("127.0.0.0/8"), ipaddress.ip_network("::1/128"))

BLOCKED_URL = "the URL is not a plain http(s) URL"
BLOCKED_HTTPS = "the URL must be https"
BLOCKED_HTTP = "the URL must be http or https"
BLOCKED_HOST = "the URL has no usable host"
BLOCKED_PORT = "the URL's port is not a port number"
BLOCKED_NUMERIC = "the host is an IPv4 address not in dotted-quad form"
BLOCKED_UNRESOLVED = "the host doesn't resolve"
BLOCKED_PRIVATE = "the host resolves to a non-public address"
BLOCKED_NOT_LOOPBACK = "a loopback host resolves to a non-loopback address"
BLOCKED_TO_LOOPBACK = "a redirect may not move to a loopback host"
BLOCKED_PROXY = "an environment proxy would carry it"
TOO_LARGE = "the reply is larger than the limit"
EVENT_TOO_LARGE = "an event of the reply is larger than the limit"
ENCODED = "the reply is compressed in a way that can't be read"
DECOMPRESSED_CHUNK = 65_536

_JSON_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object"})
_NUMERIC_LABEL = re.compile(r"[0-9]+|0[xX][0-9a-fA-F]*")
_OCTET = re.compile(r"0|[1-9][0-9]{0,2}")
_HOST_CHARS = re.compile(r"[a-z0-9.-]+")
_LINE_END = re.compile(rb"\r\n|\n|\r")
_PLAIN = re.compile(r"[!-\[\]-~]+")


@dataclass(frozen=True)
class McpServer:
    name: str
    url: str
    headers: Mapping[str, str] | None = None


@dataclass(frozen=True)
class McpPolicy:
    """Which servers the module may reach, and how much it reads from them."""

    # https, and only public addresses.
    public_only: bool = True
    # With ``public_only``: ``localhost``, ``127.0.0.1`` and ``::1`` too (http or https),
    # when they resolve to loopback; a redirect may never move to them.
    allow_loopback: bool = False
    # With ``public_only``: a URL the environment proxies may go through the proxy, unpinned.
    allow_proxy: bool = False
    # Self-signed certificates from exactly the three loopback hosts, decided per hop.
    trust_loopback_tls: bool = False
    max_body_bytes: int = 4 * 1024 * 1024
    max_event_bytes: int = 1024 * 1024
    # One tool call, from connecting to the last byte.
    call_seconds: float = 120.0


class McpUrlBlocked(ValueError):
    """The policy doesn't let the module reach this URL."""


class McpError(RuntimeError):
    pass


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return slug or "mcp"


def is_public(address: str) -> bool:
    """A global unicast address: IPv4 outside the blocked networks, IPv6 in 2000::/3 outside them."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6 and ip not in GLOBAL_UNICAST_V6:
        return False
    return not any(ip in net for net in MCP_BLOCKED_NETWORKS)


def is_loopback_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    return any(ip in net for net in _LOOPBACK_NETWORKS)


def canonical_ipv6(text: str) -> str:
    """``text`` as RFC 5952 writes it (what WHATWG URLs print): lower-case hex, the first
    longest run of two or more zero groups as ``::``, no dotted quad."""
    packed = ipaddress.IPv6Address(text).packed
    groups = [int.from_bytes(packed[i : i + 2], "big") for i in range(0, 16, 2)]
    best_start, best_len, start = -1, 0, -1
    for i, group in enumerate([*groups, 1]):
        if group == 0 and i < 8:
            start = i if start < 0 else start
            continue
        if start >= 0 and i - start > best_len:
            best_start, best_len = start, i - start
        start = -1
    hexes = [format(group, "x") for group in groups]
    if best_len < 2:
        return ":".join(hexes)
    return ":".join(hexes[:best_start]) + "::" + ":".join(hexes[best_start + best_len :])


def plain_url(url: str) -> bool:
    """Printable ASCII without spaces or backslashes, which URL parsers all read the same way."""
    return bool(_PLAIN.fullmatch(url))


def non_canonical_ipv4(host: str) -> bool:
    """A host a URL parser reads as IPv4 (its last label is a number) that isn't a plain
    dotted quad, e.g. ``0x7f.1``, ``012.0.0.1`` or ``2130706433``: parsers disagree on them."""
    labels = host.split(".")
    if labels and labels[-1] == "":
        labels = labels[:-1]
    if not labels or not _NUMERIC_LABEL.fullmatch(labels[-1]):
        return False
    canonical = len(labels) == 4 and all(
        _OCTET.fullmatch(label) and int(label) <= 255 for label in labels
    )
    return not canonical or host != ".".join(labels)


def origin(url: str) -> str:
    """``scheme://host[:port]`` of ``url``: what logs show of a server."""
    try:
        parts = urlsplit(url)
        netloc = parts.netloc.rpartition("@")[2]
        return f"{parts.scheme}://{netloc}"
    except ValueError:
        return "(unreadable URL)"


def _origin_key(url: str) -> tuple:
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        return (scheme, parts.hostname, parts.port or (443 if scheme == "https" else 80))
    except ValueError:
        return ("", url, 0)


Resolve = Callable[[str, int], Awaitable[list[str]]]
ProxyFor = Callable[[str], Optional[str]]


async def system_resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port)
    return [str(info[4][0]) for info in infos]


def env_proxy(url: str) -> Optional[str]:
    """The proxy the environment would send ``url`` through (httpx's reading of it), or None."""
    try:
        import httpx
        from httpx._utils import URLPattern, get_environment_proxies
    except ImportError:  # pragma: no cover
        return None
    target = httpx.URL(url)
    patterns = [(URLPattern(k), v) for k, v in get_environment_proxies().items()]
    for pattern, proxy in sorted(patterns, key=lambda item: item[0]):
        if pattern.matches(target):
            return proxy
    return None


@dataclass(frozen=True)
class Hop:
    """A request the policy allows: where it connects and how."""

    url: str
    # The checked addresses to connect to; empty: resolve as usual.
    addresses: tuple[str, ...]
    proxy: str | None
    verify: bool
    loopback: bool


async def check_hop(
    url: str,
    policy: McpPolicy,
    *,
    from_loopback: bool | None = None,
    resolve: Resolve = system_resolve,
    proxy_for: ProxyFor = env_proxy,
) -> Hop:
    """``url`` checked against ``policy``; ``from_loopback`` tells a redirect's previous hop."""
    if not plain_url(url):
        raise McpUrlBlocked(BLOCKED_URL)
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        raise McpUrlBlocked(BLOCKED_HOST) from None
    scheme = parts.scheme
    if scheme not in ("http", "https"):
        raise McpUrlBlocked(BLOCKED_HTTP)
    if not host:
        raise McpUrlBlocked(BLOCKED_HOST)
    literal = "[" in parts.netloc.rpartition("@")[2]
    if literal:
        try:
            ok = "%" not in host and canonical_ipv6(host) == host
        except ValueError:
            ok = False
        if not ok:
            raise McpUrlBlocked(BLOCKED_HOST)
    elif not _HOST_CHARS.fullmatch(host):
        raise McpUrlBlocked(BLOCKED_HOST)
    try:
        port = parts.port
    except ValueError:
        raise McpUrlBlocked(BLOCKED_PORT) from None
    if port == 0:
        raise McpUrlBlocked(BLOCKED_PORT)
    port = port or (443 if scheme == "https" else 80)
    if not literal and non_canonical_ipv4(host):
        raise McpUrlBlocked(BLOCKED_NUMERIC)
    literal = literal or _NUMERIC_LABEL.fullmatch(host.rsplit(".", 1)[-1]) is not None
    loopback = host in LOOPBACK_HOSTS
    verify = not (policy.trust_loopback_tls and loopback and scheme == "https")
    if not policy.public_only:
        local = loopback or (literal and is_loopback_address(host))
        return Hop(url, (), None if local else proxy_for(url), verify, loopback)
    if loopback and policy.allow_loopback:
        if from_loopback is False:
            raise McpUrlBlocked(BLOCKED_TO_LOOPBACK)
        addresses = [host] if literal else await _resolved(resolve, host, port)
        if not all(is_loopback_address(a) for a in addresses):
            raise McpUrlBlocked(BLOCKED_NOT_LOOPBACK)
        return Hop(url, tuple(addresses), None, verify, True)
    if scheme != "https":
        raise McpUrlBlocked(BLOCKED_HTTPS)
    proxy = proxy_for(url)
    if proxy and not policy.allow_proxy:
        raise McpUrlBlocked(BLOCKED_PROXY)
    addresses = [host] if literal else await _resolved(resolve, host, port)
    if not all(is_public(a) for a in addresses):
        raise McpUrlBlocked(BLOCKED_PRIVATE)
    return Hop(url, () if proxy else tuple(addresses), proxy, verify, loopback)


async def _resolved(resolve: Resolve, host: str, port: int) -> list[str]:
    try:
        addresses = list(await resolve(host, port))
    except (OSError, UnicodeError):
        raise McpUrlBlocked(BLOCKED_UNRESOLVED) from None
    if not addresses:
        raise McpUrlBlocked(BLOCKED_UNRESOLVED)
    return addresses


class Reply(Protocol):
    status: int
    headers: Mapping[str, str]

    def chunks(self) -> AsyncIterator[bytes]: ...

    async def aclose(self) -> None: ...


Send = Callable[[Hop, str, dict, Optional[bytes], McpPolicy], Awaitable[Reply]]


class _HttpxReply:
    def __init__(self, response, client):
        self._response = response
        self._client = client
        self.status = response.status_code
        self.headers = {k.lower(): v for k, v in response.headers.items()}

    async def chunks(self) -> AsyncIterator[bytes]:
        encoding = self.headers.get("content-encoding", "").strip().lower()
        raw = self._response.aiter_raw()
        if encoding in ("", "identity"):
            async for chunk in raw:
                yield chunk
        elif encoding in ("gzip", "x-gzip", "deflate"):
            async for chunk in decompressed(raw):
                yield chunk
        else:
            raise McpError(ENCODED)

    async def aclose(self) -> None:
        try:
            await self._response.aclose()
        finally:
            await self._client.aclose()


async def http_send(
    hop: Hop, method: str, headers: dict, body: Optional[bytes], policy: McpPolicy
) -> Reply:
    """One request over httpx, connected to the hop's checked address."""
    try:
        import httpcore
        import httpx
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "agentruntime.mcp needs the mcp extra: pip install 'kallam-agentruntime[mcp]'"
        ) from err

    try:
        parsed, checked = httpx.URL(hop.url), urlsplit(hop.url)
        default = 443 if checked.scheme == "https" else 80
        agrees = (
            parsed.scheme == checked.scheme
            and parsed.raw_host.decode("ascii").lower() == checked.hostname
            and (parsed.port or default) == (checked.port or default)
        )
    except (httpx.InvalidURL, ValueError):
        agrees = False
    if not agrees:
        raise McpUrlBlocked(BLOCKED_URL)
    timeout = httpx.Timeout(policy.call_seconds, connect=CONNECT_SECONDS)
    if hop.proxy:
        transport = httpx.AsyncHTTPTransport(proxy=hop.proxy, verify=hop.verify)
    else:
        transport = httpx.AsyncHTTPTransport(verify=hop.verify)
        if hop.addresses:
            addresses = hop.addresses

            class Pinned(httpcore.AsyncNetworkBackend):
                """Connects to the checked addresses, in order (TLS still verifies the host name)."""

                def __init__(self) -> None:
                    self._inner = httpcore.AnyIOBackend()

                async def connect_tcp(
                    self, host, port, timeout=None, local_address=None, socket_options=None
                ):
                    failure: Exception | None = None
                    for address in addresses:
                        try:
                            return await self._inner.connect_tcp(
                                address,
                                port,
                                timeout=timeout,
                                local_address=local_address,
                                socket_options=socket_options,
                            )
                        except httpcore.ConnectError as err:
                            failure = err
                    raise failure or httpcore.ConnectError("no address")

                async def connect_unix_socket(self, path, timeout=None, socket_options=None):
                    raise McpUrlBlocked("MCP servers are reached over TCP only")

                async def sleep(self, seconds: float) -> None:
                    await self._inner.sleep(seconds)

            transport._pool._network_backend = Pinned()
    client = httpx.AsyncClient(
        transport=transport, follow_redirects=False, trust_env=False, timeout=timeout
    )
    try:
        request = client.build_request(
            method, hop.url, headers={**headers, "accept-encoding": "identity"}, content=body
        )
        response = await client.send(request, stream=True)
    except BaseException:
        await client.aclose()
        raise
    return _HttpxReply(response, client)


async def decompressed(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """What gzip or zlib ``chunks`` hold, at most ``DECOMPRESSED_CHUNK`` bytes at a time."""
    inflate = None
    try:
        async for chunk in chunks:
            more = bool(chunk)
            while more:
                if inflate is None or inflate.eof:
                    if inflate is not None and chunk[:1] != b"\x1f":
                        return
                    inflate = zlib.decompressobj(zlib.MAX_WBITS | 32)
                out = inflate.decompress(chunk, DECOMPRESSED_CHUNK)
                if out:
                    yield out
                chunk = inflate.unused_data if inflate.eof else inflate.unconsumed_tail
                more = bool(chunk) or (not inflate.eof and len(out) == DECOMPRESSED_CHUNK)
    except zlib.error:
        raise McpError(ENCODED) from None
    if inflate is not None and not inflate.eof:
        raise McpError(ENCODED)


async def read_body(chunks: AsyncIterator[bytes], limit: int) -> str:
    data = bytearray()
    async for chunk in chunks:
        data += chunk
        if len(data) > limit:
            raise McpError(TOO_LARGE)
    return data.decode("utf-8", errors="replace")


async def _lines(chunks: AsyncIterator[bytes], policy: McpPolicy) -> AsyncIterator[bytes]:
    buffer = bytearray()
    total = 0
    async for chunk in chunks:
        total += len(chunk)
        if total > policy.max_body_bytes:
            raise McpError(TOO_LARGE)
        scanned = max(len(buffer) - 1, 0)
        buffer += chunk
        start = 0
        for end in _LINE_END.finditer(buffer, scanned):
            if end.group() == b"\r" and end.end() == len(buffer):
                break
            yield bytes(buffer[start : end.start()])
            start = end.end()
        buffer = buffer[start:]
        if len(buffer) > policy.max_event_bytes:
            raise McpError(EVENT_TOO_LARGE)
    if buffer:
        yield bytes(buffer.removesuffix(b"\r"))


async def sse_messages(chunks: AsyncIterator[bytes], policy: McpPolicy) -> AsyncIterator[Any]:
    data: list[bytes] = []
    size = 0
    async for line in _lines(chunks, policy):
        if line == b"":
            if data:
                yield _parse_json(b"\n".join(data).decode("utf-8", errors="replace"))
            data, size = [], 0
            continue
        if line.startswith(b"data:"):
            value = line[5:]
            value = value[1:] if value.startswith(b" ") else value
            size += len(value) + 1
            if size > policy.max_event_bytes:
                raise McpError(EVENT_TOO_LARGE)
            data.append(value)
    if data:
        yield _parse_json(b"\n".join(data).decode("utf-8", errors="replace"))


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _messages(data: Any) -> list[dict]:
    items = data if isinstance(data, list) else [data]
    return [item for item in items if isinstance(item, dict)]


def _result(message: dict) -> dict:
    error = message.get("error")
    if error is not None:
        text = error.get("message") if isinstance(error, dict) else str(error)
        raise McpError(str(text or "error"))
    result = message.get("result")
    return result if isinstance(result, dict) else {}


def redirect_target(base: str, location: str) -> str:
    """A redirect's target: absolute http(s), scheme-relative or an absolute path; nothing else."""
    if not plain_url(location):
        raise McpUrlBlocked(BLOCKED_URL)
    parts = urlsplit(base)
    if re.match(r"https?://", location, re.I):
        return location
    if location.startswith("//"):
        return f"{parts.scheme}:{location}"
    if location.startswith("/"):
        return f"{parts.scheme}://{parts.netloc}{location}"
    raise McpError("the server redirected to a relative URL")


@dataclass(frozen=True)
class McpNetwork:
    """How the module reaches servers; tests replace it."""

    send: Send = http_send
    resolve: Resolve = system_resolve
    proxy_for: ProxyFor = env_proxy


class McpSession:
    """One streamable-HTTP session: ``initialize``, then requests."""

    def __init__(self, server: McpServer, policy: McpPolicy, network: McpNetwork | None = None):
        self.server = server
        self.policy = policy
        self.network = network or McpNetwork()
        self.protocol = PROTOCOL_VERSION
        self._next = 0
        self._home = _origin_key(server.url)
        # The session id, with the origin that gave it: sent back there only.
        self._session: tuple[tuple, str] | None = None

    @property
    def session_id(self) -> str | None:
        return self._session[1] if self._session else None

    async def __aenter__(self) -> McpSession:
        return await self.open()

    async def __aexit__(self, *exc) -> None:
        await self.close()

    async def open(self) -> McpSession:
        found = await self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "agentruntime", "version": "1"},
            },
        )
        self.protocol = str(found.get("protocolVersion") or PROTOCOL_VERSION)
        await self.notify("notifications/initialized")
        return self

    async def close(self) -> None:
        if not self._session:
            return
        try:
            async with asyncio.timeout(CLOSE_SECONDS):
                reply, _ = await self._exchange("DELETE", None)
                await reply.aclose()
        except Exception:
            pass

    def _headers(self, url: str) -> dict[str, str]:
        """The server's own headers go to its origin only, never to a redirect's other origin."""
        here = _origin_key(url)
        headers: dict[str, str] = {}
        if here == self._home:
            headers.update({k.lower(): v for k, v in (self.server.headers or {}).items()})
        headers.update(
            {
                "accept": "application/json, text/event-stream",
                "content-type": "application/json",
                "mcp-protocol-version": self.protocol,
            }
        )
        if self._session and self._session[0] == here:
            headers["mcp-session-id"] = self._session[1]
        return headers

    async def _exchange(self, method: str, body: Optional[bytes]) -> tuple[Reply, str]:
        """Send to the server, following redirects, each one checked. Returns the reply and
        the URL that gave it."""
        url = self.server.url
        previous: bool | None = None
        for _ in range(MAX_REDIRECTS + 1):
            hop = await check_hop(
                url,
                self.policy,
                from_loopback=previous,
                resolve=self.network.resolve,
                proxy_for=self.network.proxy_for,
            )
            reply = await self.network.send(hop, method, self._headers(url), body, self.policy)
            location = reply.headers.get("location")
            if reply.status not in _REDIRECTS or not location:
                return reply, url
            await reply.aclose()
            if reply.status not in (307, 308):
                method, body = "GET", None
            previous = hop.loopback
            url = redirect_target(url, location)
        raise McpError("too many redirects")

    async def notify(self, method: str, params: dict | None = None) -> None:
        body = {"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})}
        reply, _ = await self._exchange("POST", json.dumps(body).encode("utf-8"))
        try:
            if reply.status >= 400:
                raise McpError(f"{method}: HTTP {reply.status}")
        finally:
            await reply.aclose()

    async def request(self, method: str, params: dict) -> dict:
        self._next += 1
        call_id = self._next
        body = {"jsonrpc": "2.0", "id": call_id, "method": method, "params": params}
        reply, url = await self._exchange("POST", json.dumps(body).encode("utf-8"))
        try:
            session_id = reply.headers.get("mcp-session-id")
            if session_id:
                self._session = (_origin_key(url), session_id)
            if reply.status >= 400:
                raise McpError(f"{method}: HTTP {reply.status}")
            if "text/event-stream" in reply.headers.get("content-type", ""):
                async for data in sse_messages(reply.chunks(), self.policy):
                    for message in _messages(data):
                        if message.get("id") == call_id:
                            return _result(message)
                raise McpError(f"{method}: the stream ended without a reply")
            text = await read_body(reply.chunks(), self.policy.max_body_bytes)
            for message in _messages(_parse_json(text)):
                if message.get("id") == call_id:
                    return _result(message)
            raise McpError(f"{method}: no reply")
        finally:
            await reply.aclose()

    async def list_tools(self) -> list[dict]:
        tools: list[dict] = []
        cursor = None
        for _ in range(MAX_PAGES):
            found = await self.request("tools/list", {"cursor": cursor} if cursor else {})
            listed = found.get("tools")
            tools += [t for t in listed if isinstance(t, dict)] if isinstance(listed, list) else []
            cursor = found.get("nextCursor")
            if not cursor:
                break
        return tools


async def _with_session(
    server: McpServer,
    policy: McpPolicy,
    network: McpNetwork,
    seconds: float,
    use: Callable[[McpSession], Awaitable[Any]],
) -> Any:
    """What ``use`` returns in a session, ready within ``seconds``; closing has its own time."""
    session = McpSession(server, policy, network)
    opened = False
    try:
        async with asyncio.timeout(seconds):
            await session.open()
            opened = True
            return await use(session)
    finally:
        if opened:
            await session.close()


def normalize(result: dict) -> str:
    """A tool result as text: images and audio named, not inlined."""
    parts: list[str] = []
    for part in result.get("content") or []:
        if not isinstance(part, dict):
            parts.append(str(part))
            continue
        kind = part.get("type")
        if kind == "text":
            parts.append(str(part.get("text") or ""))
        elif kind in ("image", "audio"):
            mime = part.get("mimeType") or "?"
            parts.append(f"[{kind} omitted: {mime}, ~{len(str(part.get('data') or ''))} b64 chars]")
        elif kind == "resource":
            resource = part.get("resource") or {}
            uri = resource.get("uri") if isinstance(resource, dict) else resource
            parts.append(f"[resource: {uri}]")
        else:
            parts.append(json.dumps(part, ensure_ascii=False))
    text = "\n".join(p for p in parts if p) or "(empty result)"
    return f"[tool error] {text}" if result.get("isError") else text


def clean_text(text: Any, limit: int) -> str:
    """Server-written text for the model: outside-content tags neutralised, at most ``limit``."""
    return neutralise(str(text))[:limit].strip()


def _schema_fields(spec: dict, depth: int, budget: list[int]) -> dict:
    properties = spec.get("properties") if isinstance(spec.get("properties"), dict) else {}
    flat: dict[str, dict] = {}
    for key, sub in properties.items():
        if len(flat) >= MAX_PROPERTIES or budget[0] <= 0:
            break
        if not isinstance(key, str) or not PROPERTY_NAME.fullmatch(key):
            continue
        budget[0] -= 1
        flat[key] = _sub_schema(sub, depth + 1, budget)
    listed = spec.get("required") if isinstance(spec.get("required"), list) else []
    required = list(dict.fromkeys(k for k in listed if isinstance(k, str) and k in flat))
    return {"properties": flat, "required": required}


def _sub_schema(spec: Any, depth: int, budget: list[int]) -> dict:
    spec = spec if isinstance(spec, dict) else {}
    out: dict[str, Any] = {}
    kind = spec.get("type")
    kind = kind if isinstance(kind, str) and kind in _JSON_TYPES else None
    if kind:
        out["type"] = kind
    description = spec.get("description")
    if isinstance(description, str) and description.strip():
        out["description"] = clean_text(description, MAX_PROPERTY_DESCRIPTION_CHARS)
    if kind == "array":
        out["items"] = (
            _sub_schema(spec.get("items"), depth + 1, budget) if depth < MAX_SCHEMA_DEPTH else {}
        )
    elif kind == "object" and depth < MAX_SCHEMA_DEPTH:
        out.update(_schema_fields(spec, depth, budget))
    return out


def flatten_schema(schema: Any) -> dict:
    """The input schema the model sees: properties with plain names (at most 64 per object, 256
    in all), each with its JSON type and cleaned description; arrays with their ``items`` and
    objects with their ``properties`` and ``required``, nested at most 3 deep (then ``{}``)."""
    spec = schema if isinstance(schema, dict) else {}
    return {"type": "object", **_schema_fields(spec, 0, [MAX_SCHEMA_PROPERTIES])}


def matches_schema(value: Any, schema: dict) -> bool:
    """``value`` against a flattened schema, as JSON Schema reads its ``type``, ``items``,
    ``properties`` and ``required``."""
    kind = schema.get("type")
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return kind == "number" or isinstance(value, int) or value.is_integer()
    if kind == "array":
        if not isinstance(value, list):
            return False
        items = schema.get("items") or {}
        return all(matches_schema(item, items) for item in value)
    if kind == "object":
        if not isinstance(value, dict):
            return False
        if any(key not in value for key in schema.get("required") or []):
            return False
        properties = schema.get("properties") or {}
        return all(matches_schema(value[k], sub) for k, sub in properties.items() if k in value)
    return True


def tool_metadata(slug: str, specs: list, server: McpServer) -> list[dict]:
    """The server's tools as the model may see them: valid, unique names that still fit once
    namespaced, cleaned descriptions, flattened schemas. The rest are dropped and logged."""
    tools: list[dict] = []
    seen: set[str] = set()
    where = origin(server.url)
    for spec in specs:
        name = spec.get("name") if isinstance(spec, dict) else None
        if not isinstance(name, str) or not TOOL_NAME.fullmatch(name):
            log.warning("mcp: dropped a tool with an invalid name from %s", where)
            continue
        if name in seen:
            log.warning("mcp: dropped a second tool named %s from %s", name, where)
            continue
        seen.add(name)
        if len(f"{slug}__{name}") > MAX_TOOL_NAME:
            log.warning("mcp: dropped %s from %s: its full name is too long", name, where)
            continue
        description = spec.get("description")
        if not isinstance(description, str) or not description.strip():
            description = f"MCP tool {name}"
        tools.append(
            {
                "name": name,
                "description": clean_text(description, MAX_DESCRIPTION_CHARS),
                "schema": flatten_schema(spec.get("inputSchema")),
            }
        )
    return tools


def _tool(
    slug: str, server: McpServer, meta: dict, policy: McpPolicy, network: McpNetwork
) -> StructuredTool:
    original = meta["name"]
    name = f"{slug}__{original}"

    async def call(**kwargs: Any) -> str:
        if not matches_schema(kwargs, meta["schema"]):
            raise ValueError(INVALID_ARGUMENTS)
        known = meta["schema"]["properties"]
        arguments = {k: v for k, v in kwargs.items() if k in known and v is not None}
        try:
            result = await _with_session(
                server,
                policy,
                network,
                policy.call_seconds,
                lambda session: session.request(
                    "tools/call", {"name": original, "arguments": arguments}
                ),
            )
        except Exception as err:
            reason = str(err) or type(err).__name__
            log.warning("mcp: calling %s on %s failed: %s", original, origin(server.url), reason)
            return f"[mcp error calling {original}: {reason}]"
        return normalize(result)

    return StructuredTool(
        name=name,
        description=meta["description"],
        args_schema=meta["schema"],
        coroutine=call,
    )


def unique_slugs(servers: list[McpServer]) -> list[tuple[str, McpServer]]:
    seen: dict[str, int] = {}
    out: list[tuple[str, McpServer]] = []
    for server in servers:
        slug = slugify(server.name)
        seen[slug] = seen.get(slug, 0) + 1
        out.append((slug if seen[slug] == 1 else f"{slug}_{seen[slug]}", server))
    return out


async def discover(
    slug: str, server: McpServer, policy: McpPolicy, network: McpNetwork | None = None
) -> list[StructuredTool]:
    """The server's tools; none, logged, when it fails, is refused or is too slow."""
    network = network or McpNetwork()
    where = origin(server.url)
    try:
        specs = await _with_session(
            server, policy, network, DISCOVERY_SECONDS, McpSession.list_tools
        )
    except Exception as err:
        log.warning("mcp: no tools from %s: %s", where, str(err) or type(err).__name__)
        return []
    tools: list[StructuredTool] = []
    for meta in tool_metadata(slug, specs, server):
        try:
            tools.append(_tool(slug, server, meta, policy, network))
        except Exception as err:
            log.warning("mcp: dropped %s from %s: %s", meta["name"], where, err)
    return tools


def mcp_module(
    servers: Callable[[Any], Awaitable[list[McpServer]]],
    *,
    public_only: bool = True,
    allow_loopback: bool = False,
    allow_proxy: bool = False,
    trust_loopback_tls: bool = False,
    max_body_bytes: int = McpPolicy.max_body_bytes,
    max_event_bytes: int = McpPolicy.max_event_bytes,
    call_seconds: float = McpPolicy.call_seconds,
    network: McpNetwork | None = None,
) -> ToolModule:
    """The tools of the MCP servers ``servers(request)`` names, as an ``external`` module.

    The keyword arguments but ``network`` are :class:`McpPolicy`'s fields.
    """
    policy = McpPolicy(
        public_only=public_only,
        allow_loopback=allow_loopback,
        allow_proxy=allow_proxy,
        trust_loopback_tls=trust_loopback_tls,
        max_body_bytes=max_body_bytes,
        max_event_bytes=max_event_bytes,
        call_seconds=call_seconds,
    )
    network = network or McpNetwork()
    cache: OrderedDict[str, tuple[float, list]] = OrderedDict()

    async def build(request) -> list:
        try:
            named = unique_slugs(list(await servers(request) or []))
            if not named:
                return []
            key = json.dumps(
                [{"slug": s, "url": v.url, "headers": dict(v.headers or {})} for s, v in named],
                sort_keys=True,
            )
            now = time.monotonic()
            hit = cache.get(key)
            if hit is not None and hit[0] > now:
                return hit[1]
            found = await asyncio.gather(*(discover(s, v, policy, network) for s, v in named))
            tools = [tool for group in found for tool in group]
            for stale in [k for k, (expires, _) in cache.items() if expires <= now]:
                cache.pop(stale, None)
            while len(cache) >= DISCOVERY_KEPT:
                cache.popitem(last=False)
            cache[key] = (now + DISCOVERY_TTL_SECONDS, tools)
            return tools
        except Exception:
            log.exception("mcp: loading tools failed; going on without them")
            return []

    return ToolModule(name=MCP_MODULE, build=build, external=True)


__all__ = [
    "GLOBAL_UNICAST_V6",
    "LOOPBACK_HOSTS",
    "MCP_BLOCKED_NETWORKS",
    "MCP_MODULE",
    "Hop",
    "McpError",
    "McpNetwork",
    "McpPolicy",
    "McpServer",
    "McpSession",
    "McpUrlBlocked",
    "canonical_ipv6",
    "check_hop",
    "discover",
    "flatten_schema",
    "is_loopback_address",
    "is_public",
    "matches_schema",
    "mcp_module",
    "non_canonical_ipv4",
    "normalize",
    "origin",
    "plain_url",
    "redirect_target",
    "slugify",
    "tool_metadata",
]
