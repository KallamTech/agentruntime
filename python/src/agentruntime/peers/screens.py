"""Screens (PEERS.md §13): a device's owner opens it from another screen, such as a phone's
browser, through the relay. The screen pairs once by a code and then links with an end-to-end
encrypted channel that the relay only forwards. Everything here uses only what browsers' WebCrypto
has (Ed25519, X25519, HKDF-SHA256, AES-256-GCM), so a page can be the other side."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from agentruntime.peers import wire
from agentruntime.peers.identity import Identity, b64, key_bytes, one_line, peer_id, unb64, verify
from agentruntime.peers.relay import _relay_hello, relay_register
from agentruntime.peers.store import Generation, PeerStore

log = logging.getLogger(__name__)

SCREEN_CODE_PREFIX = "KARESCREEN1."
SCREEN_INVITE_SECONDS = 600
MAX_SCREEN_INVITES = 4
MAX_SCREENS = 32
HANDSHAKE_SECONDS = 10.0


def screen_code(code: dict) -> str:
    """``KARESCREEN1.`` + b64 of the code's JSON (``n``, ``id``, ``r``, ``t``, ``s``)."""
    return SCREEN_CODE_PREFIX + b64(
        json.dumps(code, separators=(",", ":"), ensure_ascii=False).encode()
    )


def read_screen_code(value: str) -> dict:
    trimmed = value.strip()
    if not trimmed.startswith(SCREEN_CODE_PREFIX):
        raise wire.PeerError("not a screen code")
    try:
        code = json.loads(unb64(trimmed[len(SCREEN_CODE_PREFIX) :]).decode())
    except Exception as exc:
        raise wire.PeerError("not a screen code") from exc
    if not isinstance(code, dict):
        raise wire.PeerError("not a screen code")
    n, id_, r, t, s = (code.get(k) for k in ("n", "id", "r", "t", "s"))
    if not (
        isinstance(n, str)
        and isinstance(id_, str)
        and len(id_) == 64
        and all(c in "0123456789abcdef" for c in id_)
        and isinstance(r, str)
        and isinstance(t, str)
        and isinstance(s, str)
    ):
        raise wire.PeerError("not a screen code")
    key_bytes(t)
    key_bytes(s)
    return {"n": one_line(n, 64), "id": id_, "r": r, "t": t, "s": s}


# ------------------------------------------------------------------ the handshake


def screen_pair_proof(secret: bytes, device_id: str, screen_id: str, screen_eph: str) -> str:
    """The screen's proof, on its first link, that it read the code: HMAC-SHA256 under its secret."""
    text = f"kare-screen-pair-v1\n{device_id}\n{screen_id}\n{screen_eph}".encode()
    return b64(hmac.new(secret, text, hashlib.sha256).digest())


def device_signed_text(device_id: str, screen_id: str, screen_eph: str, device_eph: str) -> bytes:
    return f"kare-screen-v1\n{device_id}\n{screen_id}\n{screen_eph}\n{device_eph}".encode()


def screen_signed_text(device_id: str, screen_id: str, screen_eph: str, device_eph: str) -> bytes:
    return f"kare-screen-auth-v1\n{device_id}\n{screen_id}\n{screen_eph}\n{device_eph}".encode()


def screen_keys(shared: bytes, screen_eph: str, device_eph: str) -> tuple[bytes, bytes]:
    """``(to the device, to the screen)``: HKDF-SHA256 over the X25519 secret, salted with both keys."""
    salt = hashlib.sha256(f"kare-screen-v1\n{screen_eph}\n{device_eph}".encode()).digest()
    keys = HKDF(
        algorithm=hashes.SHA256(), length=64, salt=salt, info=b"kare-screen-keys-v1"
    ).derive(shared)
    return keys[:32], keys[32:]


def _x25519() -> tuple[X25519PrivateKey, str]:
    private = X25519PrivateKey.generate()
    return private, b64(private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))


def _agree(mine: X25519PrivateKey, theirs: str) -> bytes:
    shared = mine.exchange(X25519PublicKey.from_public_bytes(key_bytes(theirs)))
    if not any(shared):
        raise wire.PeerError("a weak key")
    return shared


class Sealer:
    """One direction of the channel: AES-256-GCM, the nonce a counter from 0, the direction as AAD."""

    def __init__(self, key: bytes, direction: str) -> None:
        self._aead = AESGCM(key)
        self._aad = f"kare-screen-{direction}".encode()
        self._counter = 0

    def _nonce(self) -> bytes:
        nonce = (0).to_bytes(4, "big") + self._counter.to_bytes(8, "big")
        self._counter += 1
        return nonce

    def seal(self, value: dict) -> str:
        plain = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()
        return b64(self._aead.encrypt(self._nonce(), plain, self._aad))

    def open(self, sealed: Any) -> dict:
        if not isinstance(sealed, str):
            raise wire.PeerError("not a sealed message")
        data = unb64(sealed)
        if len(data) < 16:
            raise wire.PeerError("not a sealed message")
        try:
            plain = self._aead.decrypt(self._nonce(), data, self._aad)
        except Exception as exc:
            raise wire.PeerError("a message failed its check") from exc
        value = json.loads(plain)
        if not isinstance(value, dict):
            raise wire.PeerError("not a message")
        return value


class ScreenLink:
    """An open channel between a device and one of its screens."""

    def __init__(self, screen: dict, reader, writer, out: Sealer, back: Sealer) -> None:
        self.screen = screen
        self._reader = reader
        self._writer = writer
        self._out = out
        self._back = back

    async def send(self, value: dict) -> None:
        await wire.send_frame(self._writer, {"c": self._out.seal(value)})

    async def recv(self, seconds: float | None = None) -> dict | None:
        """The next message within ``seconds``; None when the link closed or nothing came. A
        message that fails its check closes the link."""
        try:
            frame = await wire.recv_frame(self._reader, timeout=seconds)
        except Exception:
            return None
        try:
            return self._back.open(frame.get("c") if isinstance(frame, dict) else None)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._writer.close()


# ------------------------------------------------------------------ the device


class ScreenHost:
    """A device's side: its own identity (apart from its agents'), its paired screens,
    invitations by code, and its relay registration, which tells the relay which screens and
    tickets may link in."""

    def __init__(
        self,
        folder: str | Path,
        *,
        name: str,
        relay: str,
        on_link: Callable[[ScreenLink], Awaitable[None]],
        relay_token: Callable[[], Awaitable[str | None]] | None = None,
        on_change: Callable[[], None] | None = None,
        on_relay: Callable[[str], None] | None = None,
        store_key: bytes | None = None,
        generation: Generation | None = None,
    ) -> None:
        self.store = PeerStore(folder, store_key, generation)
        self.identity, _ = self.store.identity(name)
        self.name = name
        self.relay = relay
        self.relay_token = relay_token
        self.on_link = on_link
        self.on_change = on_change
        self.on_relay = on_relay
        self._failures = 0
        self._link = None
        self._paired: list[dict] = self.store.load("screens", [])
        self._invites: list[dict] = []
        self._live: dict[str, set[ScreenLink]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._loop: asyncio.Task | None = None

    @property
    def id(self) -> str:
        return self.identity.id

    @property
    def connected(self) -> bool:
        return self._relay_link is not None

    @property
    def relay_state(self) -> str:
        """Its relay connection: ``connected``, ``unreachable`` (failed since it last held it) or ``connecting``."""
        if self._link is not None:
            return "connected"
        return "unreachable" if self._failures else "connecting"

    @property
    def _relay_link(self):
        return self._link

    @_relay_link.setter
    def _relay_link(self, link) -> None:
        was = self.relay_state
        self._link = link
        if link is not None:
            self._failures = 0
        self._told_relay(was)

    def _told_relay(self, was: str) -> None:
        if self.relay_state != was and self._loop is not None and self.on_relay:
            self.on_relay(self.relay_state)

    def start(self) -> None:
        if self._loop is None:
            self._loop = asyncio.create_task(self._hold())

    async def stop(self) -> None:
        if self._loop is not None:
            self._loop.cancel()
            await asyncio.gather(self._loop, return_exceptions=True)
            self._loop = None
        if self._relay_link is not None:
            self._relay_link[1].close()
            self._relay_link = None
        for links in self._live.values():
            for link in links:
                link.close()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _hold(self) -> None:
        wait = 1.0
        while True:
            try:
                await relay_register(self)
                wait = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("screens: relay connection ended: %s", exc)
                was = self.relay_state
                self._failures += 1
                self._told_relay(was)
            self._relay_link = None
            await asyncio.sleep(wait)
            wait = min(wait * 2, 60.0)

    def screens(self) -> list[dict]:
        return [dict(s) for s in self._paired]

    def invite(self) -> str:
        """A code a screen pairs with, for ``SCREEN_INVITE_SECONDS``: shown as a QR code by the host."""
        self._forget_expired()
        if len(self._invites) >= MAX_SCREEN_INVITES:
            self._invites.pop(0)
        invite = {
            "ticket": b64(os.urandom(32)),
            "secret": b64(os.urandom(32)),
            "expires": time.time() + SCREEN_INVITE_SECONDS,
        }
        self._invites.append(invite)
        self._push_tokens()
        return screen_code(
            {
                "n": self.name,
                "id": self.id,
                "r": self.relay,
                "t": invite["ticket"],
                "s": invite["secret"],
            }
        )

    def remove(self, screen_id: str) -> bool:
        before = len(self._paired)
        self._paired = [s for s in self._paired if s["id"] != screen_id]
        if len(self._paired) == before:
            return False
        self.store.save("screens", self._paired)
        for link in self._live.pop(screen_id, set()):
            link.close()
        self._push_tokens()
        if self.on_change:
            self.on_change()
        return True

    def _forget_expired(self) -> None:
        now = time.time()
        self._invites = [i for i in self._invites if i["expires"] > now]

    # The relay host side: a screen host takes no mail and gives out no delivery tokens.
    async def relay_access(self) -> str | None:
        return await self.relay_token() if self.relay_token is not None else None

    def rotate_tokens(self) -> list[str]:
        return []

    def _push_tokens(self) -> None:
        if self._relay_link is None:
            return
        self._forget_expired()
        writer = self._relay_link[1]
        self._spawn(wire.send_frame(writer, {"type": "tokens", "tokens": []}))
        self._spawn(
            wire.send_frame(
                writer,
                {
                    "type": "callers",
                    "ids": [s["id"] for s in self._paired],
                    "tickets": [
                        b64(hashlib.sha256(unb64(i["ticket"])).digest()) for i in self._invites
                    ],
                },
            )
        )

    async def receive_mail(self, token: str, envelope: Any, item: Any = None) -> None:
        return None

    def _spawn(self, coroutine) -> None:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def handle_link(self, reader, writer) -> None:
        """A relayed link a screen opened: the raw bytes, no TLS (a browser can't speak it there)."""
        try:
            link = await self._welcome(reader, writer)
        except Exception as exc:
            log.debug("screens: a link was refused: %s", exc)
            writer.close()
            return
        links = self._live.setdefault(link.screen["id"], set())
        links.add(link)
        try:
            await self.on_link(link)
        finally:
            link.close()
            links.discard(link)

    async def _welcome(self, reader, writer) -> ScreenLink:
        hello = await wire.recv_frame(reader, timeout=HANDSHAKE_SECONDS, limit=16 * 1024)
        if not isinstance(hello, dict) or hello.get("type") != "screen_hello":
            raise wire.PeerError("not a screen")
        key = key_bytes(hello.get("key"))
        screen_id = str(hello.get("id"))
        if peer_id(key) != screen_id:
            raise wire.PeerError("the screen's id is not its key's")
        screen_eph = str(hello.get("eph"))
        key_bytes(screen_eph)
        known = next((s for s in self._paired if s["id"] == screen_id), None)
        invite = None
        if known is None:
            self._forget_expired()
            proof = hello.get("pair") if isinstance(hello.get("pair"), str) else ""
            invite = next(
                (
                    i
                    for i in self._invites
                    if hmac.compare_digest(
                        screen_pair_proof(unb64(i["secret"]), self.id, screen_id, screen_eph), proof
                    )
                ),
                None,
            )
            if invite is None:
                await wire.send_frame(writer, {"type": "error", "error": "not paired"})
                raise wire.PeerError("not paired")
        elif known["key"] != b64(key):
            raise wire.PeerError("a paired screen's key changed")
        mine, mine_public = _x25519()
        shared = _agree(mine, screen_eph)
        await wire.send_frame(
            writer,
            {
                "type": "screen_welcome",
                "id": self.id,
                "key": b64(self.identity.public_key),
                "eph": mine_public,
                "sig": b64(
                    self.identity.sign(
                        device_signed_text(self.id, screen_id, screen_eph, mine_public)
                    )
                ),
            },
        )
        auth = await wire.recv_frame(reader, timeout=HANDSHAKE_SECONDS, limit=16 * 1024)
        if not (
            isinstance(auth, dict)
            and auth.get("type") == "screen_auth"
            and isinstance(auth.get("sig"), str)
            and verify(
                key,
                unb64(auth["sig"]),
                screen_signed_text(self.id, screen_id, screen_eph, mine_public),
            )
        ):
            raise wire.PeerError("the screen did not prove its key")
        if invite is not None:
            # Only now, with the key proved: the code works once.
            self._invites = [i for i in self._invites if i is not invite]
            if len(self._paired) >= MAX_SCREENS:
                self._paired.pop(0)
            known = {
                "id": screen_id,
                "key": b64(key),
                "name": one_line(str(hello.get("name") or ""), 64) or "A screen",
                "paired_at": time.time(),
            }
            self._paired.append(known)
            self.store.save("screens", self._paired)
            self._push_tokens()
            if self.on_change:
                self.on_change()
        to_device, to_screen = screen_keys(shared, screen_eph, mine_public)
        link = ScreenLink(
            {"id": known["id"], "name": known["name"]},
            reader,
            writer,
            Sealer(to_screen, "d2s"),
            Sealer(to_device, "s2d"),
        )
        await link.send({"t": "welcome", "name": self.name, "paired": invite is not None})
        return link


# ------------------------------------------------------------------ a screen


async def link_screen(
    me: Identity,
    *,
    code: dict | None = None,
    device: str | None = None,
    relay: str | None = None,
    name: str = "A screen",
) -> tuple[ScreenLink, dict]:
    """A screen's side: link to the device a code, or an earlier pairing (``device``, ``relay``),
    names. A page does the same with WebCrypto."""
    device_id = code["id"] if code else str(device)
    address = code["r"] if code else str(relay)
    frame = {"type": "connect", "to": device_id, **({"ticket": code["t"]} if code else {})}
    reader, writer, _ = await _relay_hello(me, address, frame)
    try:
        mine, mine_public = _x25519()
        await wire.send_frame(
            writer,
            {
                "type": "screen_hello",
                "id": me.id,
                "key": b64(me.public_key),
                "eph": mine_public,
                "name": name,
                **(
                    {"pair": screen_pair_proof(unb64(code["s"]), device_id, me.id, mine_public)}
                    if code
                    else {}
                ),
            },
        )
        welcome = await wire.recv_frame(reader, timeout=HANDSHAKE_SECONDS)
        if not isinstance(welcome, dict) or welcome.get("type") != "screen_welcome":
            raise wire.PeerError(str((welcome or {}).get("error") or "refused"))
        device_key = key_bytes(welcome.get("key"))
        if welcome.get("id") != device_id or peer_id(device_key) != device_id:
            raise wire.PeerError("not the device the code names")
        theirs = str(welcome.get("eph"))
        if not isinstance(welcome.get("sig"), str) or not verify(
            device_key,
            unb64(welcome["sig"]),
            device_signed_text(device_id, me.id, mine_public, theirs),
        ):
            raise wire.PeerError("the device did not prove its key")
        shared = _agree(mine, theirs)
        await wire.send_frame(
            writer,
            {
                "type": "screen_auth",
                "sig": b64(me.sign(screen_signed_text(device_id, me.id, mine_public, theirs))),
            },
        )
        to_device, to_screen = screen_keys(shared, mine_public, theirs)
        link = ScreenLink(
            {"id": device_id, "name": ""},
            reader,
            writer,
            Sealer(to_device, "s2d"),
            Sealer(to_screen, "d2s"),
        )
        first = await link.recv(HANDSHAKE_SECONDS)
        if not first or first.get("t") != "welcome":
            raise wire.PeerError("the device did not welcome the screen")
        return link, first
    except BaseException:
        writer.close()
        raise
