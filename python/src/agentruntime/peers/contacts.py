"""Addresses and requests (PEERS.md §5.2).

A device publishes an address, as a phone number, and another device holding it sends a request
through the relay's mailbox. The owner allows it, and the accept goes back the same way.
Requests and accepts are sealed to a key the address (or the request) pins, and signed by the
sender's device key.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from agentruntime.peers.identity import (
    Identity,
    b64,
    canonical,
    checked_key,
    key_bytes,
    peer_id,
    signature_bytes,
    strict_unb64,
    verify,
)
from agentruntime.peers.ratchet import _safe_int, dh, generate, public_of, well_formed
from agentruntime.peers.wire import PeerError

ADDRESS_PREFIX = "KARE2."
ADDRESS_CONTEXT = "kare-address-v1"
REQUEST_VERSION = "kare-request-v1"
ACCEPT_VERSION = "kare-accept-v1"
# Characters of the note a request carries.
MAX_NOTE_CHARS = 500
# Characters of a request's id.
MAX_REQUEST_ID = 128
# A request is kept pending this long, and one dated earlier is dropped.
REQUEST_SECONDS = 7 * 24 * 3600
# Pending requests and blocked devices kept, the oldest giving way.
MAX_PENDING = 64
MAX_BLOCKED = 1024
# Outgoing requests kept, the oldest giving way: each holds a delivery token at the relay.
MAX_OUTGOING = 64

NONCE_BYTES = 12
ADDRESS_FIELDS = frozenset({"v", "n", "id", "k", "x", "t", "r", "at", "sig"})
REQUEST_FIELDS = frozenset(
    {
        "v",
        "id",
        "from",
        "key",
        "name",
        "to",
        "at",
        "rb",
        "nb",
        "token",
        "discovery",
        "addresses",
        "note",
        "sig",
    }
)
ACCEPT_FIELDS = frozenset(
    {"v", "request", "from", "to", "at", "ra", "na", "token", "discovery", "addresses", "sig"}
)
_LABELS = {"req": REQUEST_VERSION, "acc": ACCEPT_VERSION}


@dataclass(frozen=True)
class ContactAddress:
    """A device's address as read: keys and the token are b64."""

    name: str
    id: str
    # The device's Ed25519 key, its contact key's public half (requests are sealed to it), and
    # its request token (requests are posted under it).
    key: str
    contact: str
    token: str
    relay: str
    at: int


def _text(value) -> bool:
    return isinstance(value, str) and well_formed(value)


def _is_key(value) -> bool:
    return checked_key(value) != ""


def note_valid(value) -> bool:
    """A note a request can carry: a string of at most ``MAX_NOTE_CHARS`` characters, with a
    UTF-8 form."""
    return _text(value) and len(value) <= MAX_NOTE_CHARS


def _is_signature(value) -> bool:
    try:
        signature_bytes(value)
    except ValueError:
        return False
    return True


def signed(identity: Identity, context: str, body: dict) -> dict:
    """``body`` with ``sig``: the identity's signature over ``<context>\\n`` + its canonical
    JSON."""
    return {**body, "sig": b64(identity.sign(f"{context}\n".encode() + canonical(body)))}


def signature_valid(context: str, value: dict, key: bytes) -> bool:
    """Whether ``value``'s ``sig`` is ``key``'s over ``<context>\\n`` + the canonical JSON
    without it."""
    body = {k: v for k, v in value.items() if k != "sig"}
    try:
        return verify(
            key, signature_bytes(value.get("sig")), f"{context}\n".encode() + canonical(body)
        )
    except (ValueError, UnicodeEncodeError):
        return False


def make_address(identity: Identity, contact: bytes, token: bytes, relay: str, at: int) -> str:
    """The address of ``identity``: ``KARE2.`` + b64 of its signed canonical JSON."""
    body = {
        "v": 2,
        "n": identity.name,
        "id": identity.id,
        "k": b64(identity.public_key),
        "x": b64(contact),
        "t": b64(token),
        "r": relay,
        "at": at,
    }
    return ADDRESS_PREFIX + b64(canonical(signed(identity, ADDRESS_CONTEXT, body)))


def read_address(address: str, relay: str | None) -> ContactAddress:
    """An address checked as PEERS.md §5.2 says, ``relay`` being this device's own; raises a
    :class:`PeerError` that says what is wrong."""
    text = str(address).strip()
    if not text.startswith(ADDRESS_PREFIX):
        raise PeerError("not an AgentRuntime address")
    try:
        value = json.loads(strict_unb64(text[len(ADDRESS_PREFIX) :]).decode())
    except ValueError:
        raise PeerError("the address is damaged: it does not decode") from None
    if not (
        isinstance(value, dict)
        and set(value) == ADDRESS_FIELDS
        and value["v"] == 2
        and _safe_int(value["v"])
        and _text(value["n"])
        and _text(value["id"])
        and _is_key(value["k"])
        and _is_key(value["x"])
        and _is_key(value["t"])
        and _text(value["r"])
        and _safe_int(value["at"])
        and _is_signature(value["sig"])
    ):
        raise PeerError("the address is damaged: its fields are not an address's")
    key = key_bytes(value["k"])
    if peer_id(key) != value["id"]:
        raise PeerError("the address is damaged: its id is not its key's")
    if not signature_valid(ADDRESS_CONTEXT, value, key):
        raise PeerError("the address is damaged: its signature does not check out")
    if not relay:
        raise PeerError("this device has no relay: an address is reached only through its relay")
    if value["r"] != relay:
        raise PeerError(
            f"the address is reached through another relay ({value['r']}), "
            f"not this device's ({relay})"
        )
    return ContactAddress(
        name=value["n"],
        id=value["id"],
        key=value["k"],
        contact=value["x"],
        token=value["t"],
        relay=value["r"],
        at=value["at"],
    )


def _key(shared: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=b"", info=info).derive(shared)


def seal_to(
    kind: str,
    recipient: bytes,
    plaintext: dict,
    ephemeral: bytes | None = None,
    nonce: bytes | None = None,
) -> dict:
    """A request (``req``) or an accept (``acc``) sealed to ``recipient``: ChaCha20-Poly1305
    under HKDF-SHA256 of X25519(e, recipient), info ``<version>\\n`` ‖ e ‖ recipient, with
    e ‖ n as associated data. ``ephemeral`` and ``nonce`` are made when not given."""
    ephemeral = ephemeral if ephemeral is not None else generate()
    nonce = nonce if nonce is not None else os.urandom(NONCE_BYTES)
    e = public_of(ephemeral)
    key = _key(dh(ephemeral, recipient), f"{_LABELS[kind]}\n".encode() + e + recipient)
    ct = ChaCha20Poly1305(key).encrypt(nonce, canonical(plaintext), e + nonce)
    return {kind: 1, "e": b64(e), "n": b64(nonce), "ct": b64(ct)}


def open_sealed(kind: str, own: bytes, envelope) -> dict:
    """The JSON object sealed in ``envelope`` to the key pair of ``own`` (private); raises
    :class:`PeerError` when it is not one or doesn't open."""
    if not isinstance(envelope, dict) or envelope.get(kind) != 1 or envelope.get(kind) is True:
        raise PeerError("not a sealed message")
    try:
        e = key_bytes(envelope.get("e"))
        nonce = strict_unb64(envelope.get("n"))
        ct = strict_unb64(envelope.get("ct"))
        if len(nonce) != NONCE_BYTES or len(ct) < 16:
            raise ValueError("bad sizes")
        recipient = public_of(own)
        key = _key(dh(own, e), f"{_LABELS[kind]}\n".encode() + e + recipient)
        value = json.loads(ChaCha20Poly1305(key).decrypt(nonce, ct, e + nonce).decode())
        if not isinstance(value, dict):
            raise ValueError("not an object")
    except Exception:
        raise PeerError("the sealed message does not open") from None
    return value


def _addresses(value) -> bool:
    return isinstance(value, list) and all(_text(a) for a in value)


def request_fields(value: dict) -> bool:
    """A request's fields have the right types (PEERS.md §5.2, §8.1's checks); the signature
    and who it is from and to are checked apart."""
    return (
        set(value) == REQUEST_FIELDS
        and value["v"] == REQUEST_VERSION
        and _text(value["id"])
        and 0 < len(value["id"]) <= MAX_REQUEST_ID
        and _text(value["from"])
        and _is_key(value["key"])
        and _text(value["name"])
        and _text(value["to"])
        and _safe_int(value["at"])
        and _is_key(value["rb"])
        and _is_key(value["nb"])
        and _is_key(value["token"])
        and _is_key(value["discovery"])
        and _addresses(value["addresses"])
        and note_valid(value["note"])
        and _is_signature(value["sig"])
    )


def accept_fields(value: dict) -> bool:
    """An accept's fields have the right types."""
    return (
        set(value) == ACCEPT_FIELDS
        and value["v"] == ACCEPT_VERSION
        and _text(value["request"])
        and _text(value["from"])
        and _text(value["to"])
        and _safe_int(value["at"])
        and _is_key(value["ra"])
        and _is_key(value["na"])
        and _is_key(value["token"])
        and _is_key(value["discovery"])
        and _addresses(value["addresses"])
        and _is_signature(value["sig"])
    )


__all__ = [
    "ADDRESS_PREFIX",
    "ContactAddress",
    "accept_fields",
    "make_address",
    "open_sealed",
    "read_address",
    "request_fields",
    "seal_to",
    "signature_valid",
    "signed",
]
