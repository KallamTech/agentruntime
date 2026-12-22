"""The Double Ratchet with header encryption (Signal's specification, §4) for messages that
wait in a relay's mailbox.

PEERS.md §8.1. A pair's session is seeded at pairing from a transcript of it; each message gets
its own key and a random nonce, and its header (ratchet key and counters) is encrypted, so the
relay sees neither and can't link chains.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from typing import Callable

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from agentruntime.peers.identity import b64, canonical, key_bytes, strict_unb64, unb64

VERSION = "kare-ratchet-v1"
RK_INFO = b"kare-ratchet-root-v1"
MESSAGE_INFO = b"kare-ratchet-msg-v1"
MAX_SKIP = 1000
MAX_SKIPPED = 1000
# A relay keeps mail this long, so a skipped key for mail still on its way lives as long.
MAIL_SECONDS = 30 * 24 * 3600
# Skipped keys go once this many more DH steps were taken on mailbox mail (not on healing).
MAX_STEPS = 5
HEADER_BYTES = 40
NONCE_BYTES = 12
ENC_HEADER_BYTES = NONCE_BYTES + HEADER_BYTES + 16
MAX_SAFE_INTEGER = 2**53 - 1
INNER_FIELDS = frozenset({"from", "to", "id", "at", "body"})


class RatchetError(Exception):
    pass


def generate() -> bytes:
    """A new X25519 private key, raw."""
    return X25519PrivateKey.generate().private_bytes(
        Encoding.Raw, PrivateFormat.Raw, NoEncryption()
    )


def public_of(private: bytes) -> bytes:
    key = X25519PrivateKey.from_private_bytes(private).public_key()
    return key.public_bytes(Encoding.Raw, PublicFormat.Raw)


def dh(private: bytes, public: bytes) -> bytes:
    try:
        shared = X25519PrivateKey.from_private_bytes(private).exchange(
            X25519PublicKey.from_public_bytes(public)
        )
    except ValueError as exc:
        raise RatchetError("bad ratchet key") from exc
    if shared == bytes(32):
        raise RatchetError("bad ratchet key")
    return shared


def hkdf(ikm: bytes, salt: bytes, info: bytes, length: int) -> bytes:
    return HKDF(hashes.SHA256(), length, salt=salt, info=info).derive(ikm)


def transcript(
    id_a: str,
    key_a: bytes,
    id_b: str,
    key_b: bytes,
    nonce_a: bytes,
    nonce_b: bytes,
    ratchet_a: bytes,
    ratchet_b: bytes,
) -> bytes:
    """The pairing the session is bound to: A invited, B joined; keys are public."""
    return canonical(
        {
            "v": VERSION,
            "a": id_a,
            "b": id_b,
            "ka": b64(key_a),
            "kb": b64(key_b),
            "na": b64(nonce_a),
            "nb": b64(nonce_b),
            "ra": b64(ratchet_a),
            "rb": b64(ratchet_b),
        }
    )


def root_secrets(
    own_private: bytes, their_public: bytes, nonce_a: bytes, nonce_b: bytes, record: bytes
) -> tuple[bytes, bytes, bytes]:
    """The root key and the two shared header keys (A's first sending one, B's next one)."""
    out = hkdf(
        dh(own_private, their_public), nonce_a + nonce_b, hashlib.sha256(record).digest(), 96
    )
    return out[:32], out[32:64], out[64:]


def kdf_rk(rk: bytes, dh_out: bytes) -> tuple[bytes, bytes, bytes]:
    """The next root key, a chain key and the next header key."""
    out = hkdf(dh_out, rk, RK_INFO, 96)
    return out[:32], out[32:64], out[64:]


def kdf_ck(ck: bytes) -> tuple[bytes, bytes]:
    """The next chain key and this message's key."""
    return (
        hmac.new(ck, b"\x02", hashlib.sha256).digest(),
        hmac.new(ck, b"\x01", hashlib.sha256).digest(),
    )


def message_key(mk: bytes) -> bytes:
    return hkdf(mk, b"", MESSAGE_INFO, 32)


def encode_header(public: bytes, pn: int, n: int) -> bytes:
    return public + pn.to_bytes(4, "big") + n.to_bytes(4, "big")


def decode_header(header: bytes) -> tuple[bytes, int, int]:
    if len(header) != HEADER_BYTES:
        raise RatchetError("malformed header")
    return header[:32], int.from_bytes(header[32:36], "big"), int.from_bytes(header[36:], "big")


def hencrypt(hk: bytes, header: bytes, nonce: bytes) -> bytes:
    return nonce + ChaCha20Poly1305(hk).encrypt(nonce, header, None)


def hdecrypt(hk: bytes | None, enc_header: bytes) -> bytes | None:
    if hk is None or len(enc_header) != ENC_HEADER_BYTES:
        return None
    try:
        return ChaCha20Poly1305(hk).decrypt(
            enc_header[:NONCE_BYTES], enc_header[NONCE_BYTES:], None
        )
    except Exception:
        return None


def _b(value: bytes | None) -> str | None:
    return None if value is None else b64(value)


def _u(value: str | None) -> bytes | None:
    return None if value is None else unb64(value)


class Ratchet:
    """One side of a pair's session. ``generate`` makes ratchet keys, ``random`` nonces and
    ``clock`` times (tests script them); skipped keys older than ``max_age`` are dropped.
    ``steps`` counts receiving DH steps taken on mailbox mail; steps taken on a ``kare/Ratchet``
    (``heal``) don't count, so healing alone never ages out the keys of mail still on its
    way."""

    def __init__(
        self,
        *,
        generate: Callable[[], bytes] = generate,
        random: Callable[[int], bytes] = os.urandom,
        clock: Callable[[], float] = time.time,
        max_age: float = MAIL_SECONDS,
    ):
        self.dhs: bytes = b""
        self.dhr: bytes | None = None
        self.rk: bytes = b""
        self.cks: bytes | None = None
        self.ckr: bytes | None = None
        self.hks: bytes | None = None
        self.hkr: bytes | None = None
        self.nhks: bytes | None = None
        self.nhkr: bytes | None = None
        self.ns = self.nr = self.pn = 0
        # Receiving DH steps taken, and when the last one was.
        self.steps = 0
        self.stepped_at = 0.0
        # (header key, n) -> (message key, when skipped, step it was skipped at); oldest first.
        self.skipped: dict[tuple[bytes, int], tuple[bytes, float, int]] = {}
        self.generate, self.random, self.clock, self.max_age = generate, random, clock, max_age

    @classmethod
    def first_sender(
        cls, secrets: tuple[bytes, bytes, bytes], own_private: bytes, their_public: bytes, **kw
    ) -> Ratchet:
        """The inviting device: it sends first, with its pairing ratchet key."""
        sk, hka, nhkb = secrets
        r = cls(**kw)
        r.dhs, r.dhr = own_private, their_public
        r.rk, r.cks, r.nhks = kdf_rk(sk, dh(own_private, their_public))
        r.hks, r.nhkr = hka, nhkb
        r.stepped_at = r.clock()
        return r

    @classmethod
    def first_receiver(
        cls, secrets: tuple[bytes, bytes, bytes], own_private: bytes, their_public: bytes, **kw
    ) -> Ratchet:
        """The joining device: it takes the step a header from ``their_public`` would cause,
        so it can send at once too."""
        sk, hka, nhkb = secrets
        r = cls(**kw)
        r.dhs, r.rk, r.nhks, r.nhkr = own_private, sk, nhkb, hka
        r._dh_ratchet(their_public)
        return r

    def encrypt(self, plaintext: bytes) -> tuple[bytes, bytes, bytes]:
        """``(encrypted header, nonce, ciphertext)``."""
        if self.cks is None or self.hks is None:
            raise RatchetError("no sending chain")
        self.cks, mk = kdf_ck(self.cks)
        header = encode_header(public_of(self.dhs), self.pn, self.ns)
        self.ns += 1
        enc_header = hencrypt(self.hks, header, self.random(NONCE_BYTES))
        nonce = self.random(NONCE_BYTES)
        ct = ChaCha20Poly1305(message_key(mk)).encrypt(nonce, plaintext, enc_header + nonce)
        return enc_header, nonce, ct

    def decrypt(
        self, enc_header: bytes, nonce: bytes, ciphertext: bytes, heal: bool = False
    ) -> bytes:
        """The plaintext; on any failure the session stays as it was."""
        saved = self.to_json()
        try:
            return self._decrypt(enc_header, nonce, ciphertext, heal)
        except Exception as exc:
            self.load(saved)
            if isinstance(exc, RatchetError):
                raise
            raise RatchetError("cannot decrypt") from exc

    def _open(self, mk: bytes, enc_header: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
        if len(nonce) != NONCE_BYTES:
            raise RatchetError("malformed nonce")
        return ChaCha20Poly1305(message_key(mk)).decrypt(nonce, ciphertext, enc_header + nonce)

    def _decrypt(self, enc_header: bytes, nonce: bytes, ciphertext: bytes, heal: bool) -> bytes:
        self.prune()
        tried: dict[bytes, bytes | None] = {}
        for hk, n in list(self.skipped):
            if hk not in tried:
                tried[hk] = hdecrypt(hk, enc_header)
            header = tried[hk]
            if header is not None and decode_header(header)[2] == n:
                mk = self.skipped.pop((hk, n))[0]
                return self._open(mk, enc_header, nonce, ciphertext)
        header = hdecrypt(self.hkr, enc_header)
        step = header is None
        if step:
            header = hdecrypt(self.nhkr, enc_header)
            if header is None:
                raise RatchetError("cannot decrypt the header")
        public, pn, n = decode_header(header)
        if step:
            self._skip(pn)
            self._dh_ratchet(public, count=not heal)
        self._skip(n)
        self.ckr, mk = kdf_ck(self.ckr)
        self.nr += 1
        return self._open(mk, enc_header, nonce, ciphertext)

    def prune(self) -> None:
        """Skipped keys go after ``max_age``, and once ``MAX_STEPS`` mailbox DH steps old."""
        now = self.clock()
        self.skipped = {
            k: v
            for k, v in self.skipped.items()
            if now - v[1] <= self.max_age and self.steps - v[2] < MAX_STEPS
        }

    def _skip(self, until: int) -> None:
        if self.nr + MAX_SKIP < until:
            raise RatchetError("too many skipped messages")
        if self.ckr is None:
            return
        while self.nr < until:
            self.ckr, mk = kdf_ck(self.ckr)
            self.skipped[(self.hkr, self.nr)] = (mk, self.clock(), self.steps)
            self.nr += 1
            while len(self.skipped) > MAX_SKIPPED:
                del self.skipped[next(iter(self.skipped))]

    def _dh_ratchet(self, public: bytes, count: bool = True) -> None:
        self.pn, self.ns, self.nr = self.ns, 0, 0
        self.hks, self.hkr, self.dhr = self.nhks, self.nhkr, public
        self.rk, self.ckr, self.nhkr = kdf_rk(self.rk, dh(self.dhs, self.dhr))
        self.dhs = self.generate()
        self.rk, self.cks, self.nhks = kdf_rk(self.rk, dh(self.dhs, self.dhr))
        self.steps += 1 if count else 0
        self.stepped_at = self.clock()
        self.prune()

    def to_json(self) -> dict:
        return {
            "dhs": b64(self.dhs),
            "dhr": _b(self.dhr),
            "rk": b64(self.rk),
            "cks": _b(self.cks),
            "ckr": _b(self.ckr),
            "hks": _b(self.hks),
            "hkr": _b(self.hkr),
            "nhks": _b(self.nhks),
            "nhkr": _b(self.nhkr),
            "ns": self.ns,
            "nr": self.nr,
            "pn": self.pn,
            "steps": self.steps,
            "stepped_at": self.stepped_at,
            "skipped": [
                [b64(hk), n, b64(mk), at, step] for (hk, n), (mk, at, step) in self.skipped.items()
            ],
        }

    def load(self, data: dict) -> None:
        self.dhs, self.dhr, self.rk = unb64(data["dhs"]), _u(data["dhr"]), unb64(data["rk"])
        self.cks, self.ckr = _u(data["cks"]), _u(data["ckr"])
        self.hks, self.hkr = _u(data["hks"]), _u(data["hkr"])
        self.nhks, self.nhkr = _u(data["nhks"]), _u(data["nhkr"])
        self.ns, self.nr, self.pn = data["ns"], data["nr"], data["pn"]
        self.steps, self.stepped_at = data["steps"], data["stepped_at"]
        self.skipped = {
            (unb64(hk), n): (unb64(mk), at, step) for hk, n, mk, at, step in data["skipped"]
        }

    @classmethod
    def from_json(cls, data: dict, **kw) -> Ratchet:
        r = cls(**kw)
        r.load(data)
        return r


def seal(ratchet: Ratchet, sender: str, recipient: str, message_id: str, at: int, body: dict):
    """A mailbox envelope ``{h, n, ct}`` for ``body``; advances ``ratchet``."""
    inner = {"from": sender, "to": recipient, "id": message_id, "at": at, "body": body}
    enc_header, nonce, ct = ratchet.encrypt(canonical(inner))
    return {"h": b64(enc_header), "n": b64(nonce), "ct": b64(ct)}


def well_formed(text: str) -> bool:
    """No lone surrogates: only such text has a UTF-8 form both implementations agree on."""
    return not any(0xD800 <= ord(c) <= 0xDFFF for c in text)


def _safe_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) <= MAX_SAFE_INTEGER


def open_envelope(ratchet: Ratchet, me: str, peer: str, envelope, heal: bool = False) -> dict:
    """The inner message of an envelope from ``peer``; advances ``ratchet`` only when it
    checks out. ``heal``: it came as a ``kare/Ratchet``."""
    if not isinstance(envelope, dict):
        raise RatchetError("malformed envelope")
    try:
        enc_header = strict_unb64(envelope.get("h"))
        nonce = strict_unb64(envelope.get("n"))
        ciphertext = strict_unb64(envelope.get("ct"))
    except ValueError as exc:
        raise RatchetError("malformed envelope") from exc
    saved = ratchet.to_json()
    plaintext = ratchet.decrypt(enc_header, nonce, ciphertext, heal)
    try:
        inner = json.loads(plaintext)
    except (ValueError, RecursionError):
        inner = None
    if not (
        isinstance(inner, dict)
        and set(inner) == INNER_FIELDS
        and all(isinstance(inner[k], str) and well_formed(inner[k]) for k in ("from", "to", "id"))
        and _safe_int(inner["at"])
        and isinstance(inner["body"], dict)
        and inner["from"] == peer
        and inner["to"] == me
    ):
        ratchet.load(saved)
        raise RatchetError("the message is not from this session's peer to this device")
    return inner


def new_token() -> bytes:
    return os.urandom(32)


def token_hash(token: str) -> str:
    """The b64 SHA-256 a relay keeps of a b64 delivery token."""
    return b64(hashlib.sha256(key_bytes(token)).digest())


__all__ = [
    "MAIL_SECONDS",
    "MAX_SKIP",
    "MAX_SKIPPED",
    "Ratchet",
    "RatchetError",
    "decode_header",
    "dh",
    "encode_header",
    "generate",
    "hdecrypt",
    "hencrypt",
    "kdf_ck",
    "kdf_rk",
    "message_key",
    "new_token",
    "open_envelope",
    "public_of",
    "root_secrets",
    "seal",
    "token_hash",
    "transcript",
    "well_formed",
]
