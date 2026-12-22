"""The MCP module against a small streamable-HTTP server on loopback."""

import gzip
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("httpx")

from agentruntime.host import ToolRequest  # noqa: E402
from agentruntime.mcp import (  # noqa: E402
    BLOCKED_PROXY,
    ENCODED,
    EVENT_TOO_LARGE,
    TOO_LARGE,
    McpError,
    McpNetwork,
    McpPolicy,
    McpServer,
    McpUrlBlocked,
    check_hop,
    env_proxy,
    http_send,
    is_public,
    mcp_module,
    normalize,
    read_body,
    slugify,
    sse_messages,
)

TOOLS = [
    {
        "name": "lookup",
        "description": "Look a term up.",
        "inputSchema": {
            "type": "object",
            "properties": {"term": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["term"],
        },
    },
    {"name": "picture", "description": "A picture.", "inputSchema": {"type": "object"}},
]


class Handler(BaseHTTPRequestHandler):
    calls: list = []

    def log_message(self, *args):
        pass

    def _send(self, status, body=b"", headers=None):
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self):
        self._send(200)

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["content-length"])))
        Handler.calls.append((message.get("method"), self.headers.get("mcp-session-id")))
        if "id" not in message:
            return self._send(202)
        method, params = message["method"], message.get("params") or {}
        if method == "initialize":
            result = {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "serverInfo": {"name": "t"},
            }
            body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()
            return self._send(
                200, body, {"content-type": "application/json", "mcp-session-id": "s-1"}
            )
        if method == "tools/list":
            page = 2 if params.get("cursor") else 1
            result = {
                "tools": TOOLS[page - 1 : page],
                **({"nextCursor": "p2"} if page == 1 else {}),
            }
            body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()
            return self._send(200, body, {"content-type": "application/json"})
        if method == "tools/call" and params["name"] == "lookup":
            result = {"content": [{"type": "text", "text": f"Found {params['arguments']}"}]}
            events = (
                'event: message\ndata: {"jsonrpc": "2.0", "method": "notifications/progress"}\n\n'
                f"data: {json.dumps({'jsonrpc': '2.0', 'id': message['id'], 'result': result})}\n\n"
            )
            return self._send(200, events.encode(), {"content-type": "text/event-stream"})
        if method == "tools/call":
            result = {
                "content": [{"type": "image", "mimeType": "image/png", "data": "AAAA"}],
                "isError": True,
            }
            body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode()
            return self._send(200, body, {"content-type": "application/json"})
        body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "error": {"message": "nope"}})
        return self._send(200, body.encode(), {"content-type": "application/json"})


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    Handler.calls = []
    yield f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
    httpd.shutdown()


def _request() -> ToolRequest:
    return ToolRequest(configurable={}, store=None, sources=None, effort="thinking")


async def test_discovers_names_and_calls_tools(server):
    async def servers(request):
        return [McpServer("Acme Search!", server), McpServer("acme search", server)]

    module = mcp_module(servers, public_only=False)
    tools = await module.build(_request())

    assert module.external and module.name == "mcp"
    assert [t.name for t in tools] == [
        "acme_search__lookup",
        "acme_search__picture",
        "acme_search_2__lookup",
        "acme_search_2__picture",
    ]
    assert await tools[0].ainvoke({"term": "lease"}) == "Found {'term': 'lease'}"
    assert await tools[1].ainvoke({}) == "[tool error] [image omitted: image/png, ~4 b64 chars]"
    assert ("tools/call", "s-1") in Handler.calls
    assert await module.build(_request()) is tools


async def test_a_server_that_fails_gives_no_tools():
    async def servers(request):
        return [McpServer("down", "http://127.0.0.1:9/mcp")]

    assert await mcp_module(servers, public_only=False).build(_request()) == []


async def test_public_only_refuses_http_and_private_addresses():
    for url in (
        "http://example.com/mcp",
        "https://127.0.0.1/mcp",
        "https://10.1.2.3/",
        "https://[::1]/",
        "https://0x7f.1/",
    ):
        with pytest.raises(McpUrlBlocked):
            await check_hop(url, McpPolicy())
    with pytest.raises(McpUrlBlocked):
        await check_hop("ftp://example.com", McpPolicy(public_only=False))
    await check_hop("http://127.0.0.1:1/", McpPolicy(public_only=False))

    async def servers(request):
        return [McpServer("local", "http://127.0.0.1:1/mcp")]

    assert await mcp_module(servers).build(_request()) == []


async def test_loopback_servers_with_allow_loopback(server):
    async def servers(request):
        return [McpServer("local", server.replace("127.0.0.1", "localhost"))]

    tools = await mcp_module(servers, allow_loopback=True).build(_request())
    assert [t.name for t in tools] == ["local__lookup", "local__picture"]
    assert await tools[0].ainvoke({"term": "lease", "nope": 1}) == "Found {'term': 'lease'}"


async def test_an_env_proxy_fails_closed_unless_allowed(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    monkeypatch.setenv("NO_PROXY", "direct.example")
    assert env_proxy("https://example.com/mcp") == "http://proxy.internal:3128"
    assert env_proxy("https://direct.example/mcp") is None

    async def resolve(host, port):
        return ["93.184.216.34"]

    with pytest.raises(McpUrlBlocked, match=BLOCKED_PROXY):
        await check_hop("https://example.com/mcp", McpPolicy(), resolve=resolve)
    hop = await check_hop("https://example.com/mcp", McpPolicy(allow_proxy=True), resolve=resolve)
    assert hop.proxy == "http://proxy.internal:3128" and hop.addresses == ()
    hop = await check_hop("https://direct.example/mcp", McpPolicy(), resolve=resolve)
    assert hop.proxy is None and hop.addresses == ("93.184.216.34",)


async def _chunks(*parts: bytes):
    for part in parts:
        yield part


async def test_replies_are_read_under_caps():
    policy = McpPolicy(max_body_bytes=64, max_event_bytes=16)
    assert await read_body(_chunks(b"x" * 64), 64) == "x" * 64
    with pytest.raises(McpError, match=TOO_LARGE):
        await read_body(_chunks(b"x" * 40, b"x" * 25), 64)
    events = [
        m async for m in sse_messages(_chunks(b'data: {"a"', b":1}\r", b"\n\r\ndata: 2\n"), policy)
    ]
    assert events == [{"a": 1}, 2]
    with pytest.raises(McpError, match=EVENT_TOO_LARGE):
        [m async for m in sse_messages(_chunks(b"data: " + b"1" * 20 + b"\n\n"), policy)]
    with pytest.raises(McpError, match=EVENT_TOO_LARGE):
        [m async for m in sse_messages(_chunks(b"data: 12345678\ndata: 12345678\n\n"), policy)]
    with pytest.raises(McpError, match=TOO_LARGE):
        [m async for m in sse_messages(_chunks(*[b"data: 1\n\n"] * 10), policy)]


async def test_a_call_has_one_deadline():
    import asyncio

    started = []

    class Reply:
        status = 200

        def __init__(self, headers, body):
            self.headers = headers
            self._body = body

        async def chunks(self):
            yield self._body
            if b"tools/call" in self._body:
                started.append(True)
                await asyncio.sleep(30)

        async def aclose(self):
            pass

    async def send(hop, method, headers, body, policy):
        message = json.loads(body) if body else {}
        if "id" not in message:
            return Reply({}, b"")
        result = {"tools": TOOLS[:1]} if message["method"] == "tools/list" else {}
        reply = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result})
        if message["method"] == "tools/call":
            return Reply({"content-type": "text/event-stream"}, b"data: tools/call\n")
        return Reply({"content-type": "application/json"}, reply.encode())

    async def resolve(host, port):
        return ["93.184.216.34"]

    network = McpNetwork(send=send, resolve=resolve, proxy_for=lambda url: None)

    async def servers(request):
        return [McpServer("slow", "https://slow.example/mcp")]

    tools = await mcp_module(servers, call_seconds=0.2, network=network).build(_request())
    assert await tools[0].ainvoke({"term": "x"}) == "[mcp error calling lookup: TimeoutError]"
    assert started


async def test_event_lines_end_the_same_however_the_reply_is_cut():
    policy = McpPolicy()
    body = b"data: 1\r\n\r\ndata: 2\r\rdata: 3\n\ndata: 4\ndata: \r\n\ndata: 5\r"
    whole = [m async for m in sse_messages(_chunks(body), policy)]
    assert whole == [1, 2, 3, 4, 5]
    for size in range(1, len(body)):
        parts = [body[i : i + size] for i in range(0, len(body), size)]
        assert [m async for m in sse_messages(_chunks(*parts), policy)] == whole


async def test_a_reply_of_many_short_lines_is_read_in_linear_time():
    import time

    started = time.process_time()
    blank = b"\n" * 2_000_000
    assert [m async for m in sse_messages(_chunks(blank + b"data: 1\n\n"), McpPolicy())] == [1]
    assert time.process_time() - started < 20


async def test_a_compressed_reply_is_read_within_the_limits():
    asked = []

    class Compressed(Handler):
        def do_GET(self):
            asked.append(self.headers["accept-encoding"])
            encoding, _, what = self.path[1:].partition("/")
            headers = {"content-encoding": encoding} if encoding else {}
            self._send(200, bodies[what] if encoding else b"plain", headers)

    text = b"x" * 200_000
    bodies = {
        "text": gzip.compress(text),
        "zlib": zlib.compress(text),
        "two": gzip.compress(b"one ") + gzip.compress(b"two"),
        "cut": gzip.compress(text)[:-12],
        "none": b"",
        "bomb": gzip.compress(b"0" * 50_000_000),
    }

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Compressed)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    policy = McpPolicy(public_only=False)

    async def read(path):
        hop = await check_hop(f"http://127.0.0.1:{httpd.server_address[1]}/{path}", policy)
        reply = await http_send(hop, "GET", {}, None, policy)
        try:
            return await read_body(reply.chunks(), policy.max_body_bytes)
        finally:
            await reply.aclose()

    try:
        assert await read("") == "plain"
        assert await read("gzip/text") == await read("deflate/zlib") == text.decode()
        assert await read("x-gzip/two") == "one two"
        assert await read("gzip/none") == ""
        for path in ("br/text", "gzip/cut"):
            with pytest.raises(McpError, match=ENCODED):
                await read(path)
        with pytest.raises(McpError, match="larger than the limit"):
            await read("gzip/bomb")
    finally:
        httpd.shutdown()
    assert set(asked) == {"identity"}


async def test_a_session_that_is_slow_to_close_keeps_the_result(monkeypatch):
    import asyncio

    from agentruntime import mcp

    monkeypatch.setattr(mcp, "CLOSE_SECONDS", 0.05)
    closing = []

    class Reply:
        status = 200

        def __init__(self, result, call_id):
            self.headers = {"content-type": "application/json", "mcp-session-id": "s-1"}
            self._body = json.dumps({"jsonrpc": "2.0", "id": call_id, "result": result}).encode()

        async def chunks(self):
            yield self._body

        async def aclose(self):
            pass

    async def send(hop, method, headers, body, policy):
        if method == "DELETE":
            closing.append(headers["mcp-session-id"])
            await asyncio.sleep(3600)
        message = json.loads(body)
        result = {
            "tools/list": {"tools": TOOLS[:1]},
            "tools/call": {"content": [{"type": "text", "text": "sent"}]},
        }.get(message["method"], {})
        return Reply(result, message.get("id"))

    async def resolve(host, port):
        return ["93.184.216.34"]

    async def servers(request):
        return [McpServer("slow", "https://slow.example/mcp")]

    network = McpNetwork(send=send, resolve=resolve, proxy_for=lambda url: None)
    tools = await mcp_module(servers, call_seconds=10, network=network).build(_request())
    assert await tools[0].ainvoke({"term": "x"}) == "sent"
    assert closing == ["s-1", "s-1"]


def test_addresses_slugs_and_results():
    assert not is_public("169.254.169.254") and not is_public("::ffff:10.0.0.1")
    assert not is_public("168.63.129.16") and not is_public("fd00::1")
    assert is_public("93.184.216.34") and is_public("2606:4700::1111")
    assert slugify("  ") == "mcp" and slugify("Acme / Docs") == "acme_docs"
    assert normalize({}) == "(empty result)"
    assert normalize({"content": [{"type": "resource", "resource": {"uri": "file:///a"}}]}) == (
        "[resource: file:///a]"
    )


def _self_signed(tmp_path):
    import datetime
    import ipaddress as ip

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ip.ip_address("127.0.0.1"))]), False
        )
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


@pytest.fixture
def tls_server(tmp_path):
    import ssl

    pytest.importorskip("cryptography")
    cert, key = _self_signed(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"https://127.0.0.1:{httpd.server_address[1]}/mcp"
    httpd.shutdown()


async def test_loopback_tls_is_trusted_only_when_asked(tls_server):
    async def servers(request):
        return [McpServer("local", tls_server)]

    assert await mcp_module(servers, public_only=False).build(_request()) == []
    trusted = await mcp_module(servers, public_only=False, trust_loopback_tls=True).build(
        _request()
    )
    assert [t.name for t in trusted] == ["local__lookup", "local__picture"]


async def test_trusted_loopback_tls_with_allow_loopback(tls_server):
    async def servers(request):
        return [McpServer("local", tls_server)]

    assert await mcp_module(servers, allow_loopback=True).build(_request()) == []
    tools = await mcp_module(servers, allow_loopback=True, trust_loopback_tls=True).build(
        _request()
    )
    assert [t.name for t in tools] == ["local__lookup", "local__picture"]


def test_arguments_are_checked_as_json_schema_reads_them():
    from agentruntime.mcp import flatten_schema, matches_schema

    schema = flatten_schema(
        {
            "properties": {
                "n": {"type": "integer"},
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                    },
                },
            },
            "required": ["n"],
        }
    )
    assert matches_schema({"n": 3.0}, schema) and matches_schema(
        {"n": 3, "rows": [{"id": 1}]}, schema
    )
    assert not matches_schema({"n": True}, schema) and not matches_schema({"n": 2.5}, schema)
    assert not matches_schema({"n": 1, "rows": [{}]}, schema) and not matches_schema({}, schema)
