"""Connections between devices: length-prefixed JSON frames over TLS 1.3.

The device that is reached proves its key in the TLS handshake (its certificate is
pinned by id); the device that connects proves its key by signing the other's nonce
inside the channel. Then the connecting side sends JSON-RPC 2.0 requests.
"""

from __future__ import annotations

import _ssl
import asyncio
import hashlib
import hmac
import json
import os
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from agentruntime.peers.identity import (
    Identity,
    b64,
    certificate_key,
    key_bytes,
    peer_id,
    signature_bytes,
    verify,
)

ALPN = "kare-peer/1"
MAX_FRAME = 4 * 1024 * 1024
# Frames before the other side is authenticated.
MAX_HANDSHAKE_FRAME = 16 * 1024
MAX_HANDSHAKES = 64
# Of those, from one address at once.
MAX_HANDSHAKES_PER_ADDRESS = 4
TIMEOUT = 15.0
CLOSE_SECONDS = 2.0


class PeerError(Exception):
    pass


class NoRelayToken(PeerError):
    """The host gives no relay credential now: the relay is not dialled at all, so it learns
    neither this device's address nor its id."""


class MailHeld(PeerError):
    """Ratchet mail under an outgoing request's token that came before its accept (PEERS.md
    §5.2): not acknowledged, and handled once the accept has come."""


class RpcError(PeerError):
    def __init__(self, code: int, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


async def send_frame(writer: asyncio.StreamWriter, value: Any) -> None:
    data = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()
    if len(data) > MAX_FRAME:
        raise PeerError("frame too large")
    writer.write(len(data).to_bytes(4, "big") + data)
    await writer.drain()


async def recv_frame(
    reader: asyncio.StreamReader, timeout: float | None = TIMEOUT, limit: int = MAX_FRAME
) -> Any:
    async def read() -> Any:
        size = int.from_bytes(await reader.readexactly(4), "big")
        if size > limit:
            raise PeerError("frame too large")
        return json.loads(await reader.readexactly(size))

    return await asyncio.wait_for(read(), timeout) if timeout else await read()


def auth_message(server_id: str, nonce: str) -> bytes:
    return b"kare-peer-auth-v1\n" + server_id.encode() + b"\n" + nonce.encode()


def pair_proof(secret: bytes, joiner_id: str, nonce: str) -> str:
    message = b"kare-pair-v1\n" + joiner_id.encode() + b"\n" + nonce.encode()
    return b64(hmac.new(secret, message, hashlib.sha256).digest())


def _context(protocol: int) -> ssl.SSLContext:
    """The standard library's context, even when ``ssl.SSLContext`` was replaced process-wide
    (truststore's ``inject_into_ssl``): peers pin device keys, so the OS trust store must not
    judge their self-signed certificates, and a peer connecting in has none at all."""
    cls = next(
        (c for c in ssl.SSLContext.__mro__ if c.__module__ == "ssl" and c.__name__ == "SSLContext"),
        ssl.SSLContext,
    )
    return cls(protocol)


def _set(ctx: ssl.SSLContext, name: str, value) -> None:
    # The stdlib setters reach the C ones through the module's ``SSLContext`` name, which
    # loops once that name is rebound; set them on the C base directly, as truststore does.
    getattr(_ssl._SSLContext, name).__set__(ctx, value)


def server_context(identity: Identity, folder: Path) -> ssl.SSLContext:
    """The TLS key is made from the identity in memory. The standard library loads keys only
    from files, so it touches the disk encrypted under a password that never does, and only
    while it loads."""
    password = os.urandom(32).hex().encode()
    cert, key = identity.certificate_pem(password)
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    try:
        for path, data in ((cert_path, cert), (key_path, key)):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        ctx = _context(ssl.PROTOCOL_TLS_SERVER)
        _set(ctx, "minimum_version", ssl.TLSVersion.TLSv1_3)
        ctx.load_cert_chain(cert_path, key_path, password=password)
    finally:
        cert_path.unlink(missing_ok=True)
        key_path.unlink(missing_ok=True)
    ctx.set_alpn_protocols([ALPN])
    return ctx


def client_context() -> ssl.SSLContext:
    # No CA: the certificate is checked against the pinned id after the handshake.
    ctx = _context(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    _set(ctx, "verify_mode", ssl.CERT_NONE)
    _set(ctx, "minimum_version", ssl.TLSVersion.TLSv1_3)
    ctx.set_alpn_protocols([ALPN])
    return ctx


def check_alpn(writer: asyncio.StreamWriter) -> None:
    tls = writer.get_extra_info("ssl_object")
    if tls is None or tls.selected_alpn_protocol() != ALPN:
        raise PeerError("not an AgentRuntime peer connection")


def tls_peer_key(writer: asyncio.StreamWriter) -> bytes:
    tls = writer.get_extra_info("ssl_object")
    der = tls.getpeercert(binary_form=True) if tls else None
    if not der:
        raise PeerError("no certificate")
    return certificate_key(der)


def tls_peer_id(writer: asyncio.StreamWriter) -> str:
    return peer_id(tls_peer_key(writer))


def split_address(address: str) -> tuple[str, int]:
    host, _, port = address.rpartition(":")
    return host.strip("[]"), int(port)


async def start_tls_server(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ctx: ssl.SSLContext
) -> None:
    """Upgrade an outgoing connection (one a relay linked) to the server side of TLS."""
    # StreamWriter.start_tls takes the server side when the stream came from a server.
    writer._protocol._client_connected_cb = lambda *_: None  # type: ignore[attr-defined]
    await writer.start_tls(ctx)


@dataclass
class Link:
    """An authenticated connection to a peer; the side that connected makes the calls."""

    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    peer: str
    _next: int = 0

    async def call(self, method: str, params: dict, timeout: float = TIMEOUT) -> Any:
        self._next += 1
        await send_frame(
            self.writer, {"jsonrpc": "2.0", "id": self._next, "method": method, "params": params}
        )
        reply = await recv_frame(self.reader, timeout)
        if "error" in reply:
            error = reply["error"] or {}
            raise RpcError(int(error.get("code", -32000)), str(error.get("message", "")))
        return reply.get("result")

    async def close(self) -> None:
        self.writer.close()
        try:
            await asyncio.wait_for(self.writer.wait_closed(), CLOSE_SECONDS)
        except Exception:
            pass


async def open_tls(address: str, timeout: float = TIMEOUT):
    host, port = split_address(address)
    return await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=client_context(), server_hostname="kare-peer"),
        timeout,
    )


async def authenticate(
    reader,
    writer,
    me: Identity,
    expect: str,
    extra: dict | None = None,
    addresses: list[str] | None = None,
) -> dict:
    """The connecting side's handshake on an open TLS stream; returns the server's hello."""
    check_alpn(writer)
    if tls_peer_id(writer) != expect:
        raise PeerError("the device's key is not the one paired")
    hello = await recv_frame(reader)
    if hello.get("type") != "hello" or hello.get("id") != expect:
        raise PeerError("unexpected hello")
    nonce = str(hello.get("nonce") or "")
    await send_frame(
        writer,
        {
            "type": "pair" if extra else "auth",
            "id": me.id,
            "key": b64(me.public_key),
            "sig": b64(me.sign(auth_message(expect, nonce))),
            **({"addresses": list(addresses)} if addresses else {}),
            **(extra or {}),
        },
    )
    return hello


async def connect(
    me: Identity,
    address: str,
    expect: str,
    *,
    opener: Callable[..., Awaitable] | None = None,
    addresses: list[str] | None = None,
) -> Link:
    """An authenticated link to the device ``expect`` at ``address``; ``addresses`` are this
    device's own, sent so the other side can call back."""
    reader, writer = await (opener(address) if opener else open_tls(address))
    try:
        await authenticate(reader, writer, me, expect, addresses=addresses)
        answer = await recv_frame(reader)
        if answer.get("type") != "ok":
            raise PeerError(str(answer.get("error") or "refused"))
    except BaseException:
        writer.close()
        raise
    return Link(reader, writer, expect)


async def accept(reader, writer, me: Identity, is_paired: Callable[[str, bytes], bool]):
    """The reached side's handshake; returns ``(frame, nonce)``: the connecting device's
    verified ``auth`` or ``pair`` frame. An ``auth`` frame from an unpaired key is refused."""
    check_alpn(writer)
    nonce = b64(os.urandom(32))
    await send_frame(writer, {"type": "hello", "id": me.id, "nonce": nonce})
    frame = await recv_frame(reader, limit=MAX_HANDSHAKE_FRAME)
    if not isinstance(frame, dict):
        raise PeerError("authentication failed")
    try:
        key, sig = key_bytes(frame.get("key")), signature_bytes(frame.get("sig"))
    except ValueError:
        key, sig = b"", b""
    if (
        frame.get("type") not in ("auth", "pair")
        or len(key) != 32
        or peer_id(key) != frame.get("id")
        or not verify(key, sig, auth_message(me.id, nonce))
    ):
        await send_frame(writer, {"type": "error", "error": "authentication failed"})
        raise PeerError("authentication failed")
    if frame["type"] == "auth" and not is_paired(frame["id"], key):
        await send_frame(writer, {"type": "error", "error": "not paired"})
        raise PeerError(f"unpaired device {frame['id'][:12]}")
    return frame, nonce


async def serve_rpc(
    reader, writer, peer: str, handle: Callable[[str, str, dict], Awaitable[Any]]
) -> None:
    """Answer JSON-RPC requests from ``peer`` until it hangs up."""
    while True:
        try:
            request = await recv_frame(reader, timeout=300)
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError):
            return
        call_id = request.get("id")
        try:
            result = await handle(peer, str(request.get("method")), request.get("params") or {})
            reply = {"jsonrpc": "2.0", "id": call_id, "result": result}
        except RpcError as exc:
            reply = {
                "jsonrpc": "2.0",
                "id": call_id,
                "error": {"code": exc.code, "message": exc.message},
            }
        except Exception as exc:
            reply = {
                "jsonrpc": "2.0",
                "id": call_id,
                "error": {"code": -32603, "message": type(exc).__name__},
            }
        await send_frame(writer, reply)
