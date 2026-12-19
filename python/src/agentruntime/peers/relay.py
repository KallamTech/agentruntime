"""A relay for devices that can't reach each other directly, and a mailbox for ones offline.

The relay speaks TLS (``tls://host:port``, the certificate checked against the system's trust
store, or its key pinned with ``#spki=<b64>``); plain ``tcp://`` is for tests and local use, on
loopback only. Behind an HTTPS ingress it speaks WebSocket instead (``wss://host/path``,
``ws://`` on loopback only), carrying the same bytes. It forwards bytes between two devices after each proves its key; their own TLS
session runs end to end inside, so it sees who links to whom but nothing they say. Its mailbox
holds ratchet envelopes (``agentruntime.peers.ratchet``) until the recipient comes online, posted under
the recipient's delivery tokens with no sender identity (PEERS.md §8).

Run one with ``python -m agentruntime.peers --port 7300 --tls-cert CERT --tls-key KEY [--ws-port PORT
--ws-path PATH --ws-health PATH --trust-forwarded CIDR ...] [--data DIR --secret-file FILE]
[--allow FILE] [--token-file FILE] [--open]``; a host that embeds it can pass
``authorize`` to check an access token on register, connect and accept, and ``quota`` to size
each recipient's mailbox. ``--open`` lets devices in without an access token, each its own
account, and few new ones per IP address a day.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import datetime
import hashlib
import hmac
import inspect
import ipaddress
import json
import logging
import os
import socket
import sqlite3
import ssl
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Union

from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from agentruntime.peers import wire
from agentruntime.peers.identity import (
    Identity,
    b64,
    key_bytes,
    peer_id,
    signature_bytes,
    unb64,
    verify,
)
from agentruntime.peers.ratchet import MAIL_SECONDS  # devices keep skipped keys as long

log = logging.getLogger(__name__)

PROTOCOL = "kare-relay/1"
LINK_SECONDS = 10.0
# Before a device has said who it is (or what it posts), counted from the TCP accept through
# the TLS handshake: a short deadline, a small frame, few connections from one address and
# not many in all.
AUTH_SECONDS = 5.0
MAX_PREAUTH_PER_IP = 16
MAX_PREAUTH = 256
MAX_MAIL_ITEMS = 1000
MAX_ENVELOPE = 1024 * 1024
# The envelope's length prefix must come within this; its body then at least MIN_READ_RATE
# bytes a second after the first second, or the post is dropped.
ENVELOPE_SECONDS = 5.0
MIN_READ_RATE = 64 * 1024
READ_CHUNK = 64 * 1024
MAX_MAIL_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
# Without an ``account`` hook: above this share of the global cap, a token already holding
# 1/1024 of it is refused first.
HIGH_WATER = 0.9
# When the authorizer names accounts: the share of the global cap one account's boxes may hold
# together, the connections (registers, connects and the accepts they cause) one account may
# hold, of them the connects, and posts in flight to one account.
ACCOUNT_SHARE = 1 / 16
ACCOUNT_SLOTS = 32
ACCOUNT_CONNECTS = 8
ACCOUNT_POSTING = 8
# ``incoming`` notifications one device gets a minute from one account (or caller), and from
# everyone; more connects to it are refused.
INCOMING_PER_MINUTE = 10
INCOMING_PER_TARGET_MINUTE = 30
MAX_POSTING_PER_IP = 8
# A link lives at most this long (or as long as an authorization, with an authorizer).
MAX_LINK_SECONDS = 6 * 3600
# Mail frames stay well under a device's 4 MiB frame limit.
MAIL_BATCH_BYTES = 2 * 1024 * 1024
# Each registered token may hold its share of the recipient's box, and no less than this.
MIN_TOKEN_ITEMS = 10
MIN_TOKEN_BYTES = 512 * 1024
MAX_TOKEN_POSTS = 600
MAX_TOKENS = 512
# Callers a device lets connect to it without an access token: their ids, and one-time tickets.
MAX_CALLERS = 64
MAX_TICKETS = 8
MAX_CONNECTIONS = 1024
# Posts whose envelope is being read: in all, per recipient, and their buffered bytes.
# Bounded in bytes by ``MAX_BUFFERED``; well above what one account may hold.
MAX_POSTING = 1024
MAX_POSTING_PER_RECIPIENT = 4
MAX_BUFFERED = 32 * 1024 * 1024
# Of those, what posts to one recipient account, and from one IP address, may hold.
MAX_BUFFERED_PER_ACCOUNT = MAX_BUFFERED // 16
MAX_BUFFERED_PER_IP = MAX_BUFFERED // 16
REAUTH_SECONDS = 15 * 60
SWEEP_SECONDS = 3600.0
REPUSH_SECONDS = 60.0
RELOAD_SECONDS = 60.0
QUOTA_SECONDS = 60.0
AUTH_KINDS = ("register", "connect", "accept")
# An open relay holds one IP address to this many device ids it hasn't seen before, a day: an
# office behind one address brings a device per agent.
OPEN_NEW_IDS = 200
# WebSocket messages carry the stream in pieces of at most this; a larger one closes it.
WS_CHUNK = 64 * 1024
# A side that heard nothing for this long pings; it closes after this many pings go unanswered.
WS_PING_SECONDS = 30.0
WS_MISSED_PONGS = 2

# ``authorize(kind, device_id, token)``: False refuses; True allows; a positive int allows and
# is that device's mailbox quota in bytes; a dict ``{"allow", "account"?, "quota"?}`` allows
# when ``allow`` is true and names the account the connection counts against.
Authorizer = Callable[[str, str, Union[str, None]], Awaitable[Union[bool, int, dict]]]
# ``quota(recipient_device_id)``: the recipient's mailbox quota in bytes, asked at post time.
Quota = Callable[[str], Union[int, None, Awaitable[Union[int, None]]]]


def token_file(path: Path) -> Authorizer:
    """An authorizer that allows a device whose access token (``relay_token``) is a line of
    ``path``. The file is read again when it changes, so tokens rotate without a restart."""
    kept: dict = {"stamp": None, "tokens": []}

    async def authorize(kind: str, device: str, token: str | None) -> bool:
        stat = path.stat()
        if (stat.st_mtime_ns, stat.st_size) != kept["stamp"]:
            kept["tokens"] = [line.encode() for line in path.read_text().split()]
            kept["stamp"] = (stat.st_mtime_ns, stat.st_size)
        given = (token or "").encode()
        return bool(given) and any(hmac.compare_digest(given, t) for t in kept["tokens"])

    return authorize


def relay_auth_message(nonce: str, kind: str, target: str) -> bytes:
    return f"kare-relay-auth-v1\n{nonce}\n{kind}\n{target}".encode()


def _target(frame: dict) -> str:
    kind = frame.get("type")
    if kind == "connect":
        return str(frame.get("to") or "")
    if kind == "accept":
        return str(frame.get("link") or "")
    return ""


def _token_hash(text) -> str:
    return b64(hashlib.sha256(key_bytes(text)).digest())


def _callers(frame: dict) -> tuple[frozenset[str], frozenset[str]] | None:
    """A ``callers`` frame's ids (64 lowercase hex) and ticket hashes (canonical 32-byte b64), at
    most ``MAX_CALLERS`` and ``MAX_TICKETS``; None when malformed."""
    ids, tickets = frame.get("ids", []), frame.get("tickets", [])
    if not isinstance(ids, list) or len(ids) > MAX_CALLERS:
        return None
    if not all(
        isinstance(i, str) and len(i) == 64 and all(c in "0123456789abcdef" for c in i) for i in ids
    ):
        return None
    if not isinstance(tickets, list) or len(tickets) > MAX_TICKETS:
        return None
    try:
        for item in tickets:
            key_bytes(item)
    except ValueError:
        return None
    return frozenset(ids), frozenset(tickets)


def _hashes(value) -> list[str] | None:
    """Registered token hashes: canonical 32-byte b64 strings, at most ``MAX_TOKENS``."""
    if not isinstance(value, list) or len(value) > MAX_TOKENS:
        return None
    try:
        for item in value:
            key_bytes(item)
    except ValueError:
        return None
    return list(dict.fromkeys(value))


# ------------------------------------------------------------------ addresses


@dataclass(frozen=True)
class RelayAddress:
    scheme: str
    host: str
    port: int
    pin: bytes | None = None
    path: str = "/"

    @property
    def loopback(self) -> bool:
        if self.host == "localhost":
            return True
        try:
            return ipaddress.ip_address(self.host).is_loopback
        except ValueError:
            return False


def parse_relay(address: str) -> RelayAddress:
    """``tls://host:port[#spki=<b64>]``, ``wss://host[:port][/path]``, or ``tcp://host:port`` and
    ``ws://host[:port][/path]`` on loopback only; ValueError otherwise."""
    scheme, sep, rest = str(address).partition("://")
    if not sep or scheme not in ("tls", "tcp", "wss", "ws"):
        raise ValueError(
            f"a relay address is tls://host:port, wss://host/path or tcp://host:port: {address!r}"
        )
    if scheme in ("wss", "ws"):
        return _parse_ws(scheme, str(address))
    rest, _, fragment = rest.partition("#")
    pin = None
    if fragment:
        if scheme != "tls" or not fragment.startswith("spki="):
            raise ValueError(f"a relay pin is #spki=<b64>, on tls:// only: {address!r}")
        pin = key_bytes(fragment[len("spki=") :])
    host, port = wire.split_address(rest)
    if not host or not 0 < port < 65536:
        raise ValueError(f"not a relay address: {address!r}")
    relay = RelayAddress(scheme, host, port, pin)
    if scheme == "tcp" and not relay.loopback:
        raise ValueError(f"plain TCP relays are refused off loopback: {address!r}")
    return relay


def _parse_ws(scheme: str, address: str) -> RelayAddress:
    if any(c in address[len(scheme) + 3 :] for c in "#?@"):
        raise ValueError(f"a WebSocket relay address is {scheme}://host[:port][/path]: {address!r}")
    parts = urllib.parse.urlsplit(address)
    try:
        port = parts.port if parts.port is not None else (443 if scheme == "wss" else 80)
    except ValueError:
        port = 0
    if not parts.hostname or not 0 < port < 65536:
        raise ValueError(f"not a relay address: {address!r}")
    relay = RelayAddress(scheme, parts.hostname, port, None, parts.path or "/")
    if scheme == "ws" and not relay.loopback:
        raise ValueError(f"plain WebSocket relays are refused off loopback: {address!r}")
    return relay


def spki(der: bytes) -> bytes:
    """The DER SubjectPublicKeyInfo of a DER certificate."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    return (
        x509.load_der_x509_certificate(der)
        .public_key()
        .public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    )


def certificate_pin(der: bytes) -> str:
    """The ``#spki=`` pin of a DER certificate: the b64 SHA-256 of its public key, so it holds
    across renewals that keep the key."""
    return b64(hashlib.sha256(spki(der)).digest())


def pem_pin(pem: str) -> str:
    end = "-----END CERTIFICATE-----"
    return certificate_pin(ssl.PEM_cert_to_DER_cert(pem[: pem.index(end) + len(end)] + "\n"))


def make_self_signed(cert_path: Path, key_path: Path) -> str:
    """A self-signed relay certificate and key (PEM, the key mode 600); returns the pin to put
    in its address (``tls://host:port#spki=<pin>``)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "kare-relay")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .sign(key, hashes.SHA256())
    )
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    Path(cert_path).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return certificate_pin(cert.public_bytes(serialization.Encoding.DER))


# ------------------------------------------------------------------ client side


async def _dial(address: str):
    relay = parse_relay(address)
    if relay.scheme in ("wss", "ws"):
        return relay, *await _dial_ws(relay)
    if relay.scheme == "tcp":
        return relay, *await asyncio.wait_for(
            asyncio.open_connection(relay.host, relay.port), wire.TIMEOUT
        )
    if relay.pin is not None:
        ctx = wire._context(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        wire._set(ctx, "verify_mode", ssl.CERT_NONE)
    else:
        ctx = ssl.create_default_context()
    wire._set(ctx, "minimum_version", ssl.TLSVersion.TLSv1_2)
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(relay.host, relay.port, ssl=ctx, server_hostname=relay.host),
        wire.TIMEOUT,
    )
    if relay.pin is not None:
        der = writer.get_extra_info("ssl_object").getpeercert(binary_form=True)
        if not der or hashlib.sha256(spki(der)).digest() != relay.pin:
            writer.close()
            raise wire.PeerError("the relay's key is not the pinned one")
    return relay, reader, writer


async def _hello(address: str):
    relay, reader, writer = await _dial(address)
    try:
        hello = await wire.recv_frame(reader)
        if hello.get("type") != "hello" or hello.get("protocol") != PROTOCOL:
            raise wire.PeerError("not an AgentRuntime relay")
    except BaseException:
        writer.close()
        raise
    return relay, reader, writer, str(hello.get("nonce"))


async def _relay_hello(me: Identity, address: str, frame: dict, token: str | None = None):
    relay, reader, writer, nonce = await _hello(address)
    try:
        message = relay_auth_message(nonce, frame["type"], _target(frame))
        await wire.send_frame(
            writer,
            {
                **frame,
                "id": me.id,
                "key": b64(me.public_key),
                "sig": b64(me.sign(message)),
                **({"token": token} if token else {}),
            },
        )
        answer = await wire.recv_frame(reader, timeout=LINK_SECONDS + wire.TIMEOUT)
        if answer.get("type") not in ("ok", "linked"):
            raise wire.PeerError(str(answer.get("error") or "relay refused"))
    except BaseException:
        writer.close()
        raise
    return reader, writer, answer


async def relay_open(me: Identity, address: str, target: str, token: str | None = None):
    """A TLS stream to ``target`` through the relay (this side is the TLS client)."""
    reader, writer, _ = await _relay_hello(me, address, {"type": "connect", "to": target}, token)
    await writer.start_tls(wire.client_context(), server_hostname="kare-peer")
    return reader, writer


async def relay_check(me: Identity, address: str, token: str | None = None) -> None:
    """Register ``me`` once and hang up: the relay answered and took the access token."""
    _, writer, _ = await _relay_hello(me, address, {"type": "register"}, token)
    writer.close()


async def relay_post(address: str, to: str, token: str, envelope: dict) -> None:
    """Leave ``envelope`` for ``to``, presenting the delivery token it gave this device. The
    relay checks the token before it takes the envelope."""
    relay, reader, writer, _ = await _hello(address)
    try:
        await wire.send_frame(writer, {"type": "post", "to": to, "token": token})
        answer = await wire.recv_frame(reader)
        if answer.get("type") != "send":
            raise wire.PeerError(str(answer.get("error") or "relay refused"))
        await wire.send_frame(writer, envelope)
        answer = await wire.recv_frame(reader)
        if answer.get("type") != "ok":
            raise wire.PeerError(str(answer.get("error") or "relay refused"))
    finally:
        writer.close()


async def relay_register(node) -> None:
    """Hold ``node``'s control connection: take relayed links and mailbox messages, and give
    the relay a fresh access token before it asks again."""
    token = await node.relay_access()
    node.rotate_tokens()
    reader, writer, ok = await _relay_hello(node.identity, node.relay, {"type": "register"}, token)
    node._relay_link = (reader, writer)
    node._push_tokens()
    reauth = ok.get("reauth")
    renew = (
        asyncio.create_task(_reauthorize(node, writer, float(reauth)))
        if isinstance(reauth, (int, float)) and reauth > 0 and node.relay_token is not None
        else None
    )
    try:
        while True:
            frame = await wire.recv_frame(reader, timeout=None)
            if frame.get("type") == "incoming":
                node._spawn(_accept_link(node, str(frame.get("link"))))
            elif frame.get("type") == "mail":
                ids = []
                for item in frame.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    try:
                        await node.receive_mail(
                            str(item.get("token")), item.get("envelope"), item.get("id")
                        )
                    except wire.MailHeld as exc:
                        # Acknowledged once the request's accept has come.
                        log.debug("peers: %s", exc)
                        continue
                    except Exception:
                        # Not acknowledged: the relay offers it again.
                        log.warning("peers: a mailbox message could not be handled", exc_info=True)
                        continue
                    ids.append(item.get("id"))
                await wire.send_frame(writer, {"type": "ack", "ids": ids})
    finally:
        if renew is not None:
            renew.cancel()
        writer.close()


async def _reauthorize(node, writer, seconds: float) -> None:
    try:
        while True:
            await asyncio.sleep(seconds / 2)
            await wire.send_frame(writer, {"type": "auth", "token": await node.relay_access()})
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.debug("peers: relay re-authorisation ended the connection: %s", exc)
        writer.close()


async def _accept_link(node, link: str) -> None:
    try:
        reader, writer, _ = await _relay_hello(
            node.identity, node.relay, {"type": "accept", "link": link}, await node.relay_access()
        )
        # The relay links the caller only after this, so its first TLS bytes can't
        # already sit in the plain-text buffer when TLS starts.
        await wire.send_frame(writer, {"type": "ready"})
        if hasattr(node, "handle_link"):
            # A host that takes relayed links as raw bytes, without TLS (screens, PEERS.md §13).
            await node.handle_link(reader, writer)
            return
        await wire.start_tls_server(reader, writer, node._ctx)
    except Exception as exc:
        log.debug("peers: relayed link failed: %s", exc)
        return
    await node._handle(reader, writer, "relay")


# ------------------------------------------------------------------ WebSocket

# Bridges keep running after the call that made them returns; held here so they aren't collected.
_BRIDGES: set[asyncio.Task] = set()


async def _dial_ws(relay: RelayAddress):
    from websockets.asyncio.client import connect as ws_connect
    from websockets.exceptions import InvalidHandshake

    ctx = None
    if relay.scheme == "wss":
        ctx = ssl.create_default_context()
        wire._set(ctx, "minimum_version", ssl.TLSVersion.TLSv1_2)
    host = f"[{relay.host}]" if ":" in relay.host else relay.host
    try:
        ws = await asyncio.wait_for(
            ws_connect(
                f"{relay.scheme}://{host}:{relay.port}{relay.path}",
                ssl=ctx,
                proxy=None,
                compression=None,
                user_agent_header=None,
                max_size=WS_CHUNK,
                ping_interval=None,
                open_timeout=None,
            ),
            wire.TIMEOUT,
        )
    except InvalidHandshake as exc:
        raise wire.PeerError(f"the relay refused the WebSocket: {exc}") from exc
    reader, writer, _ = await _bridge(ws)
    return reader, writer


async def _bridge(ws):
    """A stream over ``ws``: each binary message carries the stream's next bytes, as TCP would
    (PEERS.md §8). The other end is a socket pair, so TLS can start over it like over TCP."""
    near, far = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=near)
    far_reader, far_writer = await asyncio.open_connection(sock=far)
    task = asyncio.create_task(_pump(ws, far_reader, far_writer))
    _BRIDGES.add(task)
    task.add_done_callback(_BRIDGES.discard)
    return reader, writer, task


async def _pump(ws, reader, writer) -> None:
    heard = [time.monotonic()]

    async def inbound() -> None:
        async for message in ws:
            if isinstance(message, str):
                await ws.close(1003)
                return
            heard[0] = time.monotonic()
            writer.write(message)
            await writer.drain()

    async def outbound() -> None:
        while data := await reader.read(WS_CHUNK):
            await ws.send(data)

    tasks = [
        asyncio.create_task(job)
        for job in (inbound(), outbound(), _keepalive(ws, heard, WS_PING_SECONDS))
    ]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        try:
            await ws.close()
        except Exception:
            pass


async def _keepalive(ws, heard: list[float], seconds: float) -> None:
    """Pings once nothing has come in for ``seconds``, so an ingress keeps an idle connection;
    closes it when ``WS_MISSED_PONGS`` pings in a row went unanswered."""
    missed = 0
    pong = None
    while True:
        await asyncio.sleep(seconds)
        if pong is not None and pong.done():
            missed = 0
        if time.monotonic() - heard[0] < seconds:
            missed = 0
            continue
        if missed >= WS_MISSED_PONGS:
            await ws.close(1011, "keepalive ping timeout")
            return
        pong = await ws.ping()
        missed += 1


def _ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(text.strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped
    return address


def client_ip(peer: str, forwarded: list[str], trusted: list) -> str:
    """The address a connection's per-IP limits count against: the TCP peer's, or, while that
    and each hop after it is in a ``trusted`` network, the next ``X-Forwarded-For`` hop to the
    left: the rightmost untrusted one."""
    hops = [hop.strip() for value in forwarded for hop in value.split(",")]
    client = peer
    while hops:
        address = _ip(client)
        if address is None or not any(address in network for network in trusted):
            break
        client = hops.pop()
    address = _ip(client)
    return str(address) if address is not None else (client.strip() or "?")


class _WsLog(logging.LoggerAdapter):
    """websockets' server logger, except that a client's failed opening handshake (a load
    balancer's TCP probe, a scanner, a browser) is one DEBUG line, not an error with a traceback:
    websockets before 17 logs those as errors."""

    def log(self, level, msg, *args, **kwargs):
        from websockets.exceptions import InvalidHandshake

        exc = sys.exc_info()[1] if kwargs.get("exc_info") is True else None
        if isinstance(exc, InvalidHandshake) or (exc is not None and level <= logging.DEBUG):
            cause = f" ({exc.__cause__})" if exc.__cause__ else ""
            self.logger.debug("relay WebSocket: %s: %s%s", msg % args if args else msg, exc, cause)
            return
        # websockets logs every non-upgrade answer as "connection rejected (status ...)"; a 2xx is
        # the health path answering a probe every few seconds, so it is not worth INFO.
        if level == logging.INFO and args and isinstance(args[0], int) and 200 <= args[0] < 300:
            level = logging.DEBUG
        self.logger.log(level, msg, *args, **kwargs)


async def serve_ws(
    host: str,
    port: int,
    relay: Relay,
    path: str = "/",
    trust_forwarded=(),
    health: str | None = "/healthz",
):
    """Plain HTTP/1.1 WebSocket, upgrading at ``path``, for a relay behind an ingress that ends
    TLS. ``trust_forwarded``: CIDRs whose ``X-Forwarded-For`` names the client (``client_ip``).
    A GET at ``health`` answers ``200 ok`` for probes (None: none)."""
    import http

    from websockets.asyncio.server import serve as ws_serve

    if health is not None and (not health.startswith("/") or health == path):
        raise ValueError(f"the health path must start with / and differ from {path!r}: {health!r}")
    trusted = [ipaddress.ip_network(cidr, strict=False) for cidr in trust_forwarded]

    def route(connection, request):
        target = urllib.parse.urlsplit(request.path).path
        if target == health:
            return connection.respond(http.HTTPStatus.OK, "ok\n")
        if target != path:
            return connection.respond(http.HTTPStatus.NOT_FOUND, "")
        return None

    async def handler(ws) -> None:
        peer = ws.remote_address
        ip = client_ip(
            str(peer[0]) if peer else "?", ws.request.headers.get_all("X-Forwarded-For"), trusted
        )
        reader, writer, bridge = await _bridge(ws)
        try:
            await relay.handle(reader, writer, ip=ip)
        finally:
            writer.close()
            await bridge

    return await ws_serve(
        handler,
        host,
        port,
        process_request=route,
        compression=None,
        server_header=None,
        max_size=WS_CHUNK,
        ping_interval=None,
        open_timeout=AUTH_SECONDS,
        logger=_WsLog(logging.getLogger("websockets.server")),
    )


# ------------------------------------------------------------------ the relay


def _day(t: float) -> float:
    return float(int(t // 86400) * 86400)


class _Paused(asyncio.StreamReaderProtocol):
    """Reads nothing until the relay has counted the connection and, for TLS, started the
    handshake itself: the client's first TLS bytes stay in the socket until then."""

    def connection_made(self, transport) -> None:
        transport.pause_reading()
        super().connection_made(transport)


class Relay:
    """``authorize(kind, device_id, token)`` decides ``register``, ``connect`` and ``accept``
    after the device proved its key (and again on a register stream every ``reauth_seconds``);
    ``post`` is governed by delivery tokens alone. ``quota(recipient_id)``, when given, sizes a
    recipient's mailbox at post time (cached ``QUOTA_SECONDS``, at most ``max_mail_bytes``), so a
    host can hold accounts to totals of its own. When the authorizer names an account (a dict
    result), every register, connect and the accept a connect causes counts against the
    account that authorized it, the caller's for an accept: at most ``account_slots`` at once,
    ``account_connects`` of them connects. A device's account at its last register sizes its
    mailbox's share: one account's boxes together hold at most ``account_share`` of the global
    cap, and at most ``account_posting`` posts to one account are in flight.

    ``open`` lets a device in without an access token (PEERS.md §8.3): a register, connect or
    accept with none is allowed, counted against an account of its own (its id), and one IP
    address registers at most ``open_new_ids`` ids not seen before a day. A token, when given,
    is still checked by the authorizer.

    Mail and tokens live in SQLite in ``data`` (in memory without it), on a worker thread,
    keyed by HMACs of device ids and token hashes under ``secret``: the database alone doesn't
    name devices. Without a ``secret`` a random one is made, so a kept mailbox is unreadable
    after a restart; pass the same secret to keep it."""

    def __init__(
        self,
        data: Path | None = None,
        allow: set[str] | None = None,
        authorize: Authorizer | None = None,
        *,
        tls_cert: Path | str | None = None,
        tls_key: Path | str | None = None,
        secret: bytes | None = None,
        quota: Quota | None = None,
        account_share: float = ACCOUNT_SHARE,
        account_slots: int = ACCOUNT_SLOTS,
        account_connects: int = ACCOUNT_CONNECTS,
        account_posting: int = ACCOUNT_POSTING,
        max_total_bytes: int = MAX_TOTAL_BYTES,
        max_mail_bytes: int = MAX_MAIL_BYTES,
        reauth_seconds: float = REAUTH_SECONDS,
        sweep_seconds: float = SWEEP_SECONDS,
        repush_seconds: float = REPUSH_SECONDS,
        reload_seconds: float = RELOAD_SECONDS,
        open: bool = False,
        open_new_ids: int = OPEN_NEW_IDS,
    ):
        self.data = data
        self.allow = allow
        self.authorize = authorize
        self.open = open
        self.open_new_ids = open_new_ids
        # By IP address: the day, and the device keys not seen before it registered that day.
        self.new_ids: dict[str, tuple[float, set[str]]] = {}
        self.quota = quota
        self.account_share = account_share
        self.account_slots = account_slots
        self.account_connects = account_connects
        self.account_posting = account_posting
        self.tls_cert, self.tls_key = tls_cert, tls_key
        self.max_total_bytes = max_total_bytes
        self.max_mail_bytes = max_mail_bytes
        self.reauth_seconds = reauth_seconds
        self.sweep_seconds = sweep_seconds
        self.repush_seconds = repush_seconds
        self.reload_seconds = reload_seconds
        self.secret = secret or os.urandom(32)
        self._row_key = hmac.new(self.secret, b"kare-relay-row-v1", hashlib.sha256).digest()
        self.control: dict[str, asyncio.StreamWriter] = {}
        self.waiting: dict[str, tuple[str, asyncio.Future]] = {}
        self.posts: dict[str, list[float]] = {}
        self.preauth: dict[str, int] = {}
        self.preauth_total = 0
        self.posting = 0
        self.posting_to: dict[str, int] = {}
        self.posting_ip: dict[str, int] = {}
        self.posting_account: dict[str, int] = {}
        self.account_links: dict[str, int] = {}
        self.account_connecting: dict[str, int] = {}
        self.account_bytes: dict[str, int] = {}
        self.incoming: dict[str, list[float]] = {}
        # Each device's account (key) at its last register.
        self.accounts: dict[str, str] = {}
        # Each device's waiting items, so a push touches only its own.
        self.by_device: dict[str, set[str]] = {}
        # When each waiting item was last pushed (monotonic), so it isn't pushed again soon.
        self.pushed: dict[str, float] = {}
        self.buffered = 0
        self.buffered_account: dict[str, int] = {}
        self.buffered_ip: dict[str, int] = {}
        self.connections = 0
        self.swept = 0.0
        self._quota_cache: dict[str, tuple[int | None, float]] = {}
        self._ctx: ssl.SSLContext | None = None
        self._ctx_checked = 0.0
        self._ctx_stamp: tuple | None = None
        # All of these are keyed by device key / token key (HMACs), and kept in step with the
        # database, so a post needs no query.
        self.tokens: dict[str, list[str]] = {}
        # By device key, while its control connection is up: the caller ids and ticket hashes it
        # lets ``connect`` to it without a credential of their own.
        self.callers: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self.quotas: dict[str, int | None] = {}
        self.seen: dict[str, float] = {}
        self.index: dict[str, tuple[str, str, int, float, str]] = {}
        self.box: dict[str, list[int]] = {}
        self.held: dict[str, list[int]] = {}
        self.total = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(
            1, thread_name_prefix="agentruntime-relay-db"
        )
        self._now(self._open)
        devices, mail = self._now(self._load)
        for device, tokens, quota, seen, account in devices:
            self.tokens[device], self.quotas[device], self.seen[device] = (
                json.loads(tokens),
                quota,
                seen,
            )
            if account:
                self.accounts[device] = account
        for item, device, token, size, at, account in mail:
            self._count(item, device, token, size, at, account)
        if tls_cert:
            self._tls()

    # ------------------------------------------------------------- keys, TLS

    def _hmac(self, kind: str, value: str) -> str:
        return hmac.new(self.secret, f"{kind}\n{value}".encode(), hashlib.sha256).hexdigest()

    def device_key(self, device: str) -> str:
        return self._hmac("device", device)

    def token_key(self, token_hash: str) -> str:
        return self._hmac("token", token_hash)

    def _seal_token(self, device_key: str, token_hash: str) -> str:
        nonce = os.urandom(12)
        ct = ChaCha20Poly1305(self._row_key).encrypt(
            nonce, token_hash.encode(), device_key.encode()
        )
        return b64(nonce + ct)

    def _open_token(self, device_key: str, sealed: str) -> str:
        data = unb64(sealed)
        return (
            ChaCha20Poly1305(self._row_key)
            .decrypt(data[:12], data[12:], device_key.encode())
            .decode()
        )

    def ssl_context(self) -> ssl.SSLContext | None:
        return self._tls()

    def _tls(self) -> ssl.SSLContext | None:
        """The TLS context, loaded again when the certificate or key file changed (checked
        at most every ``reload_seconds``), so renewing them needs no restart."""
        if not self.tls_cert:
            return None
        now = time.monotonic()
        if self._ctx is not None and now - self._ctx_checked < self.reload_seconds:
            return self._ctx
        self._ctx_checked = now
        try:
            stamp = tuple(
                (os.stat(p).st_mtime_ns, os.stat(p).st_size)
                for p in (self.tls_cert, self.tls_key or self.tls_cert)
            )
            if stamp != self._ctx_stamp:
                ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
                ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                ctx.load_cert_chain(str(self.tls_cert), str(self.tls_key) if self.tls_key else None)
                self._ctx, self._ctx_stamp = ctx, stamp
                log.info(
                    "relay: TLS certificate loaded (spki %s)",
                    pem_pin(Path(self.tls_cert).read_text()),
                )
        except Exception:
            if self._ctx is None:
                raise
            log.warning("relay: the TLS certificate could not be reloaded", exc_info=True)
        return self._ctx

    # ---------------------------------------------------------------- storage

    def _now(self, fn, *args):
        return self._pool.submit(fn, *args).result()

    async def _db(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    def _open(self) -> None:
        if self.data is None:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            self.data.mkdir(parents=True, exist_ok=True)
            path = self.data / "relay.db"
            os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
            os.chmod(path, 0o600)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA secure_delete=ON;"
            "CREATE TABLE IF NOT EXISTS mail (id TEXT PRIMARY KEY, device TEXT NOT NULL,"
            " token TEXT NOT NULL, sealed_token TEXT NOT NULL, at REAL NOT NULL,"
            " size INTEGER NOT NULL, envelope TEXT NOT NULL, account TEXT NOT NULL);"
            "CREATE INDEX IF NOT EXISTS mail_device ON mail (device, at);"
            "CREATE TABLE IF NOT EXISTS devices (device TEXT PRIMARY KEY, tokens TEXT NOT NULL,"
            " quota INTEGER, seen REAL NOT NULL, account TEXT NOT NULL);"
        )

    def _load(self):
        devices = self._conn.execute(
            "SELECT device, tokens, quota, seen, account FROM devices"
        ).fetchall()
        mail = self._conn.execute(
            "SELECT id, device, token, size, at, account FROM mail"
        ).fetchall()
        return devices, mail

    def _insert(self, row: tuple) -> None:
        self._conn.execute("INSERT INTO mail VALUES (?, ?, ?, ?, ?, ?, ?, ?)", row)
        self._conn.commit()

    def _delete(self, ids: list[str]) -> None:
        self._conn.executemany("DELETE FROM mail WHERE id = ?", [(i,) for i in ids])
        self._conn.commit()

    def _rows(self, device_key: str) -> list:
        return self._conn.execute(
            "SELECT id, sealed_token, at, size, envelope FROM mail WHERE device = ? ORDER BY at, rowid",
            (device_key,),
        ).fetchall()

    def _put_device(
        self, device_key: str, tokens: list[str], quota, seen: float, account: str
    ) -> None:
        self._conn.execute(
            "INSERT INTO devices (device, tokens, quota, seen, account) VALUES (?, ?, ?, ?, ?)"
            " ON CONFLICT (device) DO UPDATE SET tokens = excluded.tokens,"
            " quota = excluded.quota, seen = excluded.seen, account = excluded.account",
            (device_key, json.dumps(tokens), quota, seen, account),
        )
        self._conn.commit()

    def _drop_devices(self, keys: list[str]) -> None:
        self._conn.executemany("DELETE FROM devices WHERE device = ?", [(k,) for k in keys])
        self._conn.commit()
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _count(
        self, item: str, device: str, token: str, size: int, at: float, account: str, sign: int = 1
    ):
        if sign > 0:
            self.index[item] = (device, token, size, at, account)
            self.by_device.setdefault(device, set()).add(item)
        else:
            self.pushed.pop(item, None)
            items = self.by_device.get(device)
            if items is not None:
                items.discard(item)
                if not items:
                    del self.by_device[device]
        if account:
            self.account_bytes[account] = self.account_bytes.get(account, 0) + sign * size
            if self.account_bytes[account] <= 0:
                del self.account_bytes[account]
        for table, key in ((self.box, device), (self.held, token)):
            entry = table.setdefault(key, [0, 0])
            entry[0] += sign
            entry[1] += sign * size
            if entry[0] <= 0:
                del table[key]
        self.total += sign * size

    def _uncount(self, ids) -> list[str]:
        gone = []
        for item in ids:
            entry = self.index.pop(item, None)
            if entry is not None:
                self._count(item, *entry, sign=-1)
                gone.append(item)
        return gone

    async def _save_device(self, device_key: str) -> None:
        await self._db(
            self._put_device,
            device_key,
            self.tokens.get(device_key, []),
            self.quotas.get(device_key),
            self.seen.get(device_key, _day(time.time())),
            self.accounts.get(device_key, ""),
        )

    def registered(self, device: str) -> list[str]:
        """The token keys a device registered (for inspection; compare with ``token_key``)."""
        return list(self.tokens.get(self.device_key(device), []))

    def items(self, device: str) -> list[dict]:
        """A device's waiting mail (for inspection)."""
        key = self.device_key(device)
        return [
            {
                "id": i,
                "token": self._open_token(key, t),
                "at": at,
                "size": size,
                "envelope": json.loads(e),
            }
            for i, t, at, size, e in self._now(self._rows, key)
        ]

    async def sweep(self) -> None:
        """Mail older than 30 days goes, and so do the boxes and tokens of devices that
        haven't been back for as long; the freed pages are overwritten and the WAL truncated."""
        now = time.time()
        self.swept = now
        cutoff = now - MAIL_SECONDS
        gone = [d for d, seen in self.seen.items() if seen < cutoff and d not in self.control]
        drop = set(gone)
        ids = [i for i, (d, _, _, at, _) in self.index.items() if at < cutoff or d in drop]
        for device in gone:
            self.seen.pop(device, None)
            self.tokens.pop(device, None)
            self.quotas.pop(device, None)
            self.accounts.pop(device, None)
            self.incoming.pop(device, None)
        self.posts = {t: v for t, v in self.posts.items() if v and v[-1] > now - 3600}
        self.new_ids = {ip: v for ip, v in self.new_ids.items() if v[0] == _day(now)}
        self.incoming = {d: v for d, v in self.incoming.items() if v and v[-1] > now - 60}
        await self._db(self._delete, self._uncount(ids))
        await self._db(self._drop_devices, gone)

    # ------------------------------------------------------------- connections

    def _open_access(self, token) -> bool:
        """An open relay lets a device in without a token, or with one but no authorizer to
        check it."""
        return self.open and not (isinstance(token, str) and token and self.authorize is not None)

    def _new_id(self, ip: str, device: str) -> bool:
        """An open register: a device seen before always gets in; one IP address brings at most
        ``open_new_ids`` new ones a day."""
        key = self.device_key(device)
        if key in self.seen:
            return True
        today = _day(time.time())
        day, ids = self.new_ids.get(ip, (today, set()))
        if day != today:
            ids = set()
        if key not in ids:
            if len(ids) >= self.open_new_ids:
                return False
            ids.add(key)
        self.new_ids[ip] = (today, ids)
        return True

    async def _allowed(self, kind: str, device: str, token) -> tuple[bool, int | None, str]:
        """``(allowed, quota, account key)``; the account key is "" when none was named."""
        if self.allow is not None and device not in self.allow:
            return False, None, ""
        if self._open_access(token):
            # Its own account: the device's id.
            return True, None, self._hmac("account", f"device\n{device}")
        if self.authorize is None:
            return True, None, ""
        try:
            result = await self.authorize(kind, device, token if isinstance(token, str) else None)
        except Exception:
            log.warning("relay: the authorizer failed", exc_info=True)
            return False, None, ""
        if isinstance(result, bool):
            return result, None, ""
        if isinstance(result, int):
            return result > 0, result if result > 0 else None, ""
        if isinstance(result, dict) and result.get("allow") is True:
            quota = result.get("quota")
            account = result.get("account")
            return (
                True,
                quota
                if isinstance(quota, int) and not isinstance(quota, bool) and quota > 0
                else None,
                self._hmac("account", account) if isinstance(account, str) and account else "",
            )
        return False, None, ""

    def _invited(self, device: str, frame: dict) -> tuple[bool, str]:
        """A ``connect`` its online target lets in without a credential: the caller's id is one
        it registered, or the caller holds one of its tickets. It counts against the target's
        account."""
        target = self.device_key(str(frame.get("to") or ""))
        callers = self.callers.get(target)
        if callers is None or target not in self.control:
            return False, ""
        ids, tickets = callers
        if device in ids:
            return True, self.accounts.get(target, "")
        ticket = frame.get("ticket")
        if isinstance(ticket, str):
            try:
                hashed = _token_hash(ticket)
            except ValueError:
                return False, ""
            if hashed in tickets:
                # A ticket lets one connect in: the next must hold another, or be a named caller.
                self.callers[target] = (ids, tickets - {hashed})
                return True, self.accounts.get(target, "")
        return False, ""

    def _hold(self, table: dict[str, int], name: str, limit: int) -> bool:
        if table.get(name, 0) >= limit:
            return False
        table[name] = table.get(name, 0) + 1
        return True

    def _release(self, table: dict[str, int], name: str) -> None:
        table[name] -= 1
        if not table[name]:
            del table[name]

    async def handle(self, reader, writer, ip: str | None = None) -> None:
        """A connection to the raw listener (TLS when the relay has a certificate), or, with
        ``ip``, one that came over a WebSocket from that client address (TLS ended upstream)."""
        websocket = ip is not None
        if ip is None:
            peer = writer.get_extra_info("peername")
            ip = str(peer[0]) if isinstance(peer, tuple) and peer else "?"
        if (
            self.connections >= MAX_CONNECTIONS
            or self.preauth_total >= MAX_PREAUTH
            or self.preauth.get(ip, 0) >= MAX_PREAUTH_PER_IP
        ):
            writer.close()
            return
        self.connections += 1
        self.preauth[ip] = self.preauth.get(ip, 0) + 1
        self.preauth_total += 1
        preauth = True

        def authenticated() -> None:
            nonlocal preauth
            if preauth:
                preauth = False
                self.preauth_total -= 1
                self.preauth[ip] -= 1
                if not self.preauth[ip]:
                    del self.preauth[ip]

        try:
            if time.time() - self.swept > self.sweep_seconds:
                await self.sweep()
            ctx = None if websocket else self._tls()
            if ctx is not None:
                await asyncio.wait_for(writer.start_tls(ctx), AUTH_SECONDS)
            else:
                writer.transport.resume_reading()
            nonce = b64(os.urandom(32))
            await wire.send_frame(writer, {"type": "hello", "protocol": PROTOCOL, "nonce": nonce})
            frame = await wire.recv_frame(
                reader, timeout=AUTH_SECONDS, limit=wire.MAX_HANDSHAKE_FRAME
            )
            if not isinstance(frame, dict):
                return
            kind = frame.get("type")
            if kind == "post":
                await self._post(frame, reader, writer, authenticated, ip)
                return
            try:
                key = key_bytes(frame.get("key"))
                sig = signature_bytes(frame.get("sig"))
            except ValueError:
                key, sig = b"", b""
            device = str(frame.get("id") or "")
            allowed, quota, account = False, None, ""
            if (
                kind in AUTH_KINDS
                and len(key) == 32
                and peer_id(key) == device
                and verify(key, sig, relay_auth_message(nonce, str(kind), _target(frame)))
            ):
                allowed, quota, account = await self._allowed(str(kind), device, frame.get("token"))
                invited = False
                if not allowed and kind == "connect":
                    allowed, account = self._invited(device, frame)
                    invited = allowed
            if not allowed:
                await wire.send_frame(writer, {"type": "error", "error": "refused"})
                return
            opened = kind == "register" and self._open_access(frame.get("token"))
            if opened and not self._new_id(ip, device):
                await wire.send_frame(writer, {"type": "error", "error": "busy"})
                return
            authenticated()
            # A slot counts against the account that authorized the connection, whether or not
            # its device ever registered; an accept against the caller's, who caused it.
            charged = account
            if kind == "accept":
                charged = self.waiting.get(str(frame.get("link")), ("", None, ""))[2]
            held: list[dict[str, int]] = []
            try:
                if charged:
                    if not self._hold(self.account_links, charged, self.account_slots):
                        await wire.send_frame(writer, {"type": "error", "error": "busy"})
                        return
                    held.append(self.account_links)
                    if kind == "connect":
                        if not self._hold(self.account_connecting, charged, self.account_connects):
                            await wire.send_frame(writer, {"type": "error", "error": "busy"})
                            return
                        held.append(self.account_connecting)
                if kind == "register":
                    await self._register(device, quota, account, reader, writer, opened)
                elif kind == "connect":
                    # An invited caller is limited as itself, not as the target's account it is
                    # charged to: one can't use up the owner's own devices' connects.
                    await self._connect(
                        device, str(frame.get("to")), "" if invited else account, reader, writer
                    )
                else:
                    await self._accept(device, str(frame.get("link")), reader, writer)
            finally:
                for table in held:
                    self._release(table, charged)
        except Exception as exc:
            log.debug("relay: connection ended: %s", exc)
        finally:
            authenticated()
            self.connections -= 1
            writer.close()

    async def _register(
        self, device: str, quota, account: str, reader, writer, opened: bool = False
    ) -> None:
        key = self.device_key(device)
        old = self.control.pop(key, None)
        if old is not None:
            old.close()
        # Callers last as long as the connection that sent them: a device registering again
        # sends them again.
        self.callers.pop(key, None)
        self.control[key] = writer
        self.quotas[key] = quota
        if account:
            self.accounts[key] = account
        else:
            self.accounts.pop(key, None)
        self.seen[key] = _day(time.time())
        await self._save_device(key)
        # A device let in without a token by an open relay has none to renew.
        reauth = self.reauth_seconds if self.authorize is not None and not opened else None
        await wire.send_frame(writer, {"type": "ok", "reauth": reauth})
        await self._send_mail(key)
        deadline = [time.monotonic() + reauth if reauth else None]

        async def watch() -> None:
            # Mail not acknowledged within ``repush_seconds`` of its last push is offered again;
            # a stream not re-authorized in time ends.
            while True:
                await asyncio.sleep(
                    min(self.repush_seconds, max(reauth or self.repush_seconds, 0.05)) / 4
                )
                if deadline[0] is not None and time.monotonic() >= deadline[0]:
                    writer.close()
                    return
                await self._send_mail(key, stale=True)

        watcher = asyncio.create_task(watch())
        try:
            while True:
                frame = await wire.recv_frame(reader, timeout=None, limit=MAX_ENVELOPE)
                if not isinstance(frame, dict):
                    continue
                kind = frame.get("type")
                if kind == "ack" and isinstance(frame.get("ids"), list):
                    acked = [
                        i
                        for i in frame["ids"]
                        if isinstance(i, str) and self.index.get(i, ("",))[0] == key
                    ]
                    await self._db(self._delete, self._uncount(acked))
                elif kind == "tokens":
                    hashes = _hashes(frame.get("tokens"))
                    if hashes is None:
                        return
                    self.tokens[key] = [self.token_key(h) for h in hashes]
                    await self._save_device(key)
                elif kind == "callers":
                    callers = _callers(frame)
                    if callers is None:
                        return
                    self.callers[key] = callers
                elif kind == "auth" and deadline[0] is not None:
                    allowed, fresh, _ = await self._allowed("register", device, frame.get("token"))
                    if not allowed:
                        return
                    self.quotas[key] = fresh
                    self._quota_cache.pop(key, None)
                    await self._save_device(key)
                    deadline[0] = time.monotonic() + reauth
        finally:
            watcher.cancel()
            if self.control.get(key) is writer:
                del self.control[key]
                self.callers.pop(key, None)
            self.seen[key] = _day(time.time())
            # Not awaited: this runs while the connection's task may be torn down.
            self._pool.submit(
                self._put_device,
                key,
                self.tokens.get(key, []),
                self.quotas.get(key),
                self.seen[key],
                self.accounts.get(key, ""),
            )

    async def _send_mail(
        self, key: str, only: list[dict] | None = None, stale: bool = False
    ) -> None:
        """A device's mail, in frames well under a device's frame limit. ``stale``: only items
        not pushed within ``repush_seconds``."""
        writer = self.control.get(key)
        if writer is None:
            return
        now = time.monotonic()
        if only is None:
            cutoff = time.time() - MAIL_SECONDS
            mine = list(self.by_device.get(key, ()))
            old = [i for i in mine if self.index[i][3] < cutoff]
            if old:
                await self._db(self._delete, self._uncount(old))
            due = [
                i
                for i in self.by_device.get(key, ())
                if not (stale and now - self.pushed.get(i, -1e18) < self.repush_seconds)
            ]
            if not due:
                return
            wanted = set(due)
            items = [
                {"id": i, "token": self._open_token(key, t), "envelope": json.loads(e)}
                for i, t, _, _, e in await self._db(self._rows, key)
                if i in wanted
            ]
        else:
            items = only
        batch: list[dict] = []
        size = 0
        for item in items:
            length = len(json.dumps(item)) + 1
            if batch and size + length > MAIL_BATCH_BYTES:
                await wire.send_frame(writer, {"type": "mail", "items": batch})
                batch, size = [], 0
            batch.append(item)
            size += length
            self.pushed[item["id"]] = now
        if batch:
            await wire.send_frame(writer, {"type": "mail", "items": batch})

    async def _connect(self, device: str, target: str, account: str, reader, writer) -> None:
        key = self.device_key(target)
        control = self.control.get(key)
        if control is None:
            await wire.send_frame(writer, {"type": "error", "error": "offline"})
            return
        # Per caller account (or caller device) and target, so one account can't keep a
        # device off relayed links; per target as a backstop.
        now = time.time()
        pair = f"{account or self.device_key(device)}>{key}"
        recent = {k: [t for t in self.incoming.get(k, []) if t > now - 60] for k in (pair, key)}
        if (
            len(recent[pair]) >= INCOMING_PER_MINUTE
            or len(recent[key]) >= INCOMING_PER_TARGET_MINUTE
        ):
            self.incoming.update(recent)
            await wire.send_frame(writer, {"type": "error", "error": "busy"})
            return
        for k in (pair, key):
            self.incoming[k] = [*recent[k], now]
        link = str(uuid.uuid4())
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self.waiting[link] = (key, future, account)
        try:
            await wire.send_frame(control, {"type": "incoming", "link": link})
            other_reader, other_writer = await asyncio.wait_for(future, LINK_SECONDS)
        except Exception:
            await wire.send_frame(writer, {"type": "error", "error": "no answer"})
            return
        finally:
            self.waiting.pop(link, None)
        # Whatever happens from here (the caller reset its connection, say), the accepting side
        # is closed and its handler released.
        try:
            await wire.send_frame(other_writer, {"type": "linked"})
            try:
                ready = await wire.recv_frame(other_reader)
            except Exception:
                ready = {}
            if ready.get("type") != "ready":
                await wire.send_frame(writer, {"type": "error", "error": "no answer"})
                return
            await wire.send_frame(writer, {"type": "linked"})
            # A link lives no longer than an authorization does; the devices link again.
            try:
                await asyncio.wait_for(
                    _splice(reader, writer, other_reader, other_writer), self._link_seconds()
                )
            except asyncio.TimeoutError:
                pass
        finally:
            other_writer.close()

    def _link_seconds(self) -> float:
        return self.reauth_seconds if self.authorize is not None else MAX_LINK_SECONDS

    async def _accept(self, device: str, link: str, reader, writer) -> None:
        target, future, _ = self.waiting.get(link, (None, None, ""))
        if future is None or target != self.device_key(device) or future.done():
            await wire.send_frame(writer, {"type": "error", "error": "unknown link"})
            return
        done = asyncio.get_running_loop().create_future()
        future.set_result((reader, _Closing(writer, done)))
        try:
            await asyncio.wait_for(
                asyncio.shield(done), self._link_seconds() + LINK_SECONDS + wire.TIMEOUT
            )
        except asyncio.TimeoutError:
            writer.close()

    async def _box_quota(self, recipient: str, key: str) -> int:
        if self.quota is not None:
            cached = self._quota_cache.get(key)
            now = time.monotonic()
            if cached is None or cached[1] <= now:
                try:
                    value = self.quota(recipient)
                    if inspect.isawaitable(value):
                        value = await value
                except Exception:
                    log.warning("relay: the quota callable failed", exc_info=True)
                    value = None
                cached = (
                    value if isinstance(value, int) and not isinstance(value, bool) else None,
                    now + QUOTA_SECONDS,
                )
                self._quota_cache[key] = cached
            if cached[0] is not None:
                return min(max(cached[0], 0), self.max_mail_bytes)
        return min(self.quotas.get(key) or self.max_mail_bytes, self.max_mail_bytes)

    async def _read_envelope(self, reader, account: str, ip: str):
        """The envelope frame. Its bytes are reserved as they arrive, a chunk at a time, against
        the relay's, the recipient account's and the sender IP's budgets; a body slower than
        ``MIN_READ_RATE`` after its first second is dropped."""
        head = await asyncio.wait_for(reader.readexactly(4), ENVELOPE_SECONDS)
        size = int.from_bytes(head, "big")
        if size > MAX_ENVELOPE:
            return None, "too large"
        budgets = [
            (self.buffered_account, account, MAX_BUFFERED_PER_ACCOUNT),
            (self.buffered_ip, ip, MAX_BUFFERED_PER_IP),
        ]
        reserved = 0
        body = bytearray()
        start = time.monotonic()
        try:
            while len(body) < size:
                chunk = min(READ_CHUNK, size - len(body))
                more = max(len(body) + chunk - reserved, 0)
                if self.buffered + more > MAX_BUFFERED or any(
                    table.get(name, 0) + more > limit for table, name, limit in budgets
                ):
                    return None, "busy"
                self.buffered += more
                for table, name, _ in budgets:
                    table[name] = table.get(name, 0) + more
                reserved += more
                deadline = start + 1 + (len(body) + chunk) / MIN_READ_RATE
                try:
                    data = await asyncio.wait_for(
                        reader.read(chunk), max(deadline - time.monotonic(), 0.01)
                    )
                except asyncio.TimeoutError:
                    return None, "too slow"
                if not data:
                    raise asyncio.IncompleteReadError(bytes(body), size)
                body += data
            return json.loads(bytes(body)), None
        finally:
            self.buffered -= reserved
            for table, name, _ in budgets:
                if reserved:
                    self._release_bytes(table, name, reserved)

    @staticmethod
    def _release_bytes(table: dict[str, int], name: str, amount: int) -> None:
        table[name] -= amount
        if table[name] <= 0:
            del table[name]

    async def _post(self, frame: dict, reader, writer, authenticated, ip: str) -> None:
        """A post names no sender: it carries one of the recipient's delivery tokens, checked
        before the envelope may follow."""
        to = frame.get("to")
        try:
            token_hash = _token_hash(frame.get("token"))
        except ValueError:
            token_hash = ""
        key = self.device_key(to) if isinstance(to, str) else ""
        token = self.token_key(token_hash) if token_hash else ""
        tokens = self.tokens.get(key, [])
        if not token or token not in tokens:
            await wire.send_frame(writer, {"type": "error", "error": "refused"})
            return
        now = time.time()
        recent = [t for t in self.posts.get(token, []) if t > now - 3600]
        if len(recent) >= MAX_TOKEN_POSTS:
            self.posts[token] = recent
            await wire.send_frame(writer, {"type": "error", "error": "too many posts"})
            return
        account = self.accounts.get(key, "")
        if (
            self.posting >= MAX_POSTING
            or self.posting_to.get(key, 0) >= MAX_POSTING_PER_RECIPIENT
            or self.posting_ip.get(ip, 0) >= MAX_POSTING_PER_IP
            or (account and self.posting_account.get(account, 0) >= self.account_posting)
        ):
            await wire.send_frame(writer, {"type": "error", "error": "busy"})
            return
        self.posts[token] = [*recent, now]
        held = [(self.posting_to, key), (self.posting_ip, ip)]
        if account:
            held.append((self.posting_account, account))
        self.posting += 1
        for table, name in held:
            table[name] = table.get(name, 0) + 1
        try:
            authenticated()
            await wire.send_frame(writer, {"type": "send"})
            envelope, error = await self._read_envelope(reader, account or key, ip)
            size = len(json.dumps(envelope)) if error is None else 0
            if error is None and (not isinstance(envelope, dict) or size > MAX_ENVELOPE):
                error = "too large"
            if error is not None:
                await wire.send_frame(writer, {"type": "error", "error": error})
                return
            box_bytes = await self._box_quota(to, key)
            count, total = self.box.get(key, [0, 0])
            mine, mine_bytes = self.held.get(token, [0, 0])
            share = max(len(tokens), 1)
            cap = self.max_total_bytes
            if account:
                # Fairness by the recipient's account, which a poster can't multiply.
                crowded = self.account_bytes.get(account, 0) + size > cap * self.account_share
            else:
                crowded = self.total + size > cap * HIGH_WATER and mine_bytes >= cap // 1024
            if self.total + size > cap or crowded:
                await wire.send_frame(writer, {"type": "error", "error": "relay full"})
                return
            if (
                count >= MAX_MAIL_ITEMS
                or total + size > box_bytes
                or mine >= max(MIN_TOKEN_ITEMS, MAX_MAIL_ITEMS // share)
                or mine_bytes + size > max(MIN_TOKEN_BYTES, box_bytes // share)
            ):
                await wire.send_frame(writer, {"type": "error", "error": "mailbox full"})
                return
            item = str(uuid.uuid4())
            self._count(item, key, token, size, now, account)
            try:
                await self._db(
                    self._insert,
                    (
                        item,
                        key,
                        token,
                        self._seal_token(key, token_hash),
                        now,
                        size,
                        json.dumps(envelope),
                        account,
                    ),
                )
            except Exception:
                self._uncount([item])
                raise
            await wire.send_frame(writer, {"type": "ok"})
            await self._send_mail(
                key, only=[{"id": item, "token": token_hash, "envelope": envelope}]
            )
        finally:
            self.posting -= 1
            for table, name in held:
                table[name] -= 1
                if not table[name]:
                    del table[name]


class _Closing:
    """The accepting side's writer; its handler returns once the splice ends."""

    def __init__(self, writer, done: asyncio.Future):
        self._writer = writer
        self._done = done

    def __getattr__(self, name):
        return getattr(self._writer, name)

    def close(self) -> None:
        self._writer.close()
        if not self._done.done():
            self._done.set_result(None)


async def _splice(reader_a, writer_a, reader_b, writer_b) -> None:
    async def pipe(reader, writer) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    await asyncio.gather(pipe(reader_a, writer_b), pipe(reader_b, writer_a))


async def serve(host: str, port: int, relay: Relay) -> asyncio.base_events.Server:
    """Accepts plain TCP and lets ``Relay.handle`` count a connection before its TLS starts."""
    loop = asyncio.get_running_loop()
    return await loop.create_server(
        lambda: _Paused(asyncio.StreamReader(limit=2**16), relay.handle), host, port
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentRuntime peer relay")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument(
        "--port", type=int, default=None, help="raw TLS (or TCP) listener; 7300 without --ws-port"
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        default=None,
        help="plain HTTP WebSocket listener, behind TLS ingress",
    )
    parser.add_argument("--ws-path", default="/", help="the WebSocket upgrade path")
    parser.add_argument(
        "--ws-health", default="/healthz", help="path that answers a plain GET with 200 ok"
    )
    parser.add_argument(
        "--trust-forwarded",
        nargs="+",
        action="extend",
        default=[],
        metavar="CIDR",
        help="proxies whose X-Forwarded-For names the client",
    )
    parser.add_argument("--data", type=Path, default=None, help="folder that keeps the mailbox")
    parser.add_argument(
        "--secret-file", type=Path, default=None, help="32+ bytes keying the mailbox database"
    )
    parser.add_argument("--allow", type=Path, default=None, help="file of device ids, one a line")
    parser.add_argument(
        "--token-file", type=Path, default=None, help="access tokens devices must give, one a line"
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="let devices in without an access token, each its own account (PEERS.md §8.3)",
    )
    parser.add_argument("--tls-cert", type=Path, default=None, help="PEM certificate (chain)")
    parser.add_argument("--tls-key", type=Path, default=None, help="PEM private key")
    parser.add_argument(
        "--max-total-mb", type=int, default=MAX_TOTAL_BYTES // 2**20, help="all mail, in MiB"
    )
    args = parser.parse_args()
    if args.port is None and args.ws_port is None:
        args.port = 7300
    if not args.ws_path.startswith("/"):
        parser.error("--ws-path must start with /")
    if not args.ws_health.startswith("/") or args.ws_health == args.ws_path:
        parser.error("--ws-health must start with / and differ from --ws-path")
    try:
        for cidr in args.trust_forwarded:
            ipaddress.ip_network(cidr, strict=False)
    except ValueError as exc:
        parser.error(f"--trust-forwarded: {exc}")
    allow = set(args.allow.read_text().split()) if args.allow else None
    logging.basicConfig(level=logging.INFO)
    # It logs every connection opening and closing.
    logging.getLogger("websockets").setLevel(logging.WARNING)
    if args.port is not None and not args.tls_cert:
        log.warning("relay: no --tls-cert: plain TCP, for tests and local use only")
    secret = args.secret_file.read_bytes() if args.secret_file else None
    if secret is not None and len(secret) < 32:
        parser.error("--secret-file must hold at least 32 bytes")
    if args.data and secret is None:
        log.warning("relay: no --secret-file: the kept mailbox is unreadable after a restart")

    async def run() -> None:
        relay = Relay(
            args.data,
            allow,
            token_file(args.token_file) if args.token_file else None,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            secret=secret,
            max_total_bytes=args.max_total_mb * 2**20,
            open=args.open,
        )
        servers = []
        if args.port is not None:
            servers.append(await serve(args.host, args.port, relay))
            log.info(
                "relay listening on %s",
                ", ".join(str(s.getsockname()) for s in servers[-1].sockets),
            )
        if args.ws_port is not None:
            servers.append(
                await serve_ws(
                    args.host,
                    args.ws_port,
                    relay,
                    args.ws_path,
                    args.trust_forwarded,
                    args.ws_health,
                )
            )
            log.info(
                "relay WebSocket listening on %s at %s",
                ", ".join(str(s.getsockname()) for s in servers[-1].sockets),
                args.ws_path,
            )
        await asyncio.gather(*(server.serve_forever() for server in servers))

    asyncio.run(run())


if __name__ == "__main__":
    main()
