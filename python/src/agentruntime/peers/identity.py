"""Device identity: an Ed25519 key; its id is the key's SHA-256."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import unicodedata
from dataclasses import dataclass

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.x509.oid import NameOID

_RAW = serialization.Encoding.Raw
_RAW_PUB = serialization.PublicFormat.Raw
_RAW_PRIV = serialization.PrivateFormat.Raw


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def strict_unb64(text) -> bytes:
    """Peer-sent base64url: canonical (it re-encodes to the same text), or ValueError."""
    if not isinstance(text, str) or not text.isascii():
        raise ValueError("not base64")
    data = unb64(text)
    if b64(data) != text:
        raise ValueError("not canonical base64")
    return data


def key_bytes(text) -> bytes:
    data = strict_unb64(text)
    if len(data) != 32:
        raise ValueError("not a 32-byte key")
    return data


def checked_key(text) -> str:
    """A 32-byte key (or token) as a peer sent it, or "" when it isn't one."""
    try:
        key_bytes(text)
    except ValueError:
        return ""
    return text


def signature_bytes(text) -> bytes:
    if not isinstance(text, str) or len(text) != 86:
        raise ValueError("not an Ed25519 signature")
    return strict_unb64(text)


def canonical(value) -> bytes:
    """The bytes a signature covers: JSON with sorted keys and no spaces."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def one_line(text: str, limit: int) -> str:
    """Peer-written text shown in a prompt: one line, so it can't add sections of its own,
    and without control or format characters (bidi overrides, zero-width marks) that could
    disguise it."""
    text = "".join(
        " " if unicodedata.category(c) == "Cc" else c
        for c in str(text)
        if unicodedata.category(c) != "Cf"
    )
    return " ".join(text.split())[:limit]


def peer_id(public_key: bytes) -> str:
    """A device's id: the SHA-256 of its raw Ed25519 public key, in hex."""
    return hashlib.sha256(public_key).hexdigest()


def verify(public_key: bytes, signature: bytes, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, data)
    except Exception:
        return False
    return True


@dataclass(frozen=True)
class Identity:
    name: str
    signing: Ed25519PrivateKey

    @classmethod
    def generate(cls, name: str) -> Identity:
        return cls(name, Ed25519PrivateKey.generate())

    @classmethod
    def from_json(cls, data: dict) -> Identity:
        return cls(data["name"], Ed25519PrivateKey.from_private_bytes(unb64(data["ed25519"])))

    def to_json(self) -> dict:
        none = serialization.NoEncryption()
        return {
            "name": self.name,
            "ed25519": b64(self.signing.private_bytes(_RAW, _RAW_PRIV, none)),
        }

    @property
    def public_key(self) -> bytes:
        return self.signing.public_key().public_bytes(_RAW, _RAW_PUB)

    @property
    def id(self) -> str:
        return peer_id(self.public_key)

    def sign(self, data: bytes) -> bytes:
        return self.signing.sign(data)

    def certificate_pem(self, password: bytes) -> tuple[bytes, bytes]:
        """A self-signed TLS certificate over the signing key, and the key as PEM encrypted
        with ``password``."""
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "kare-peer")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(self.signing.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=3650))
            .sign(self.signing, None)
        )
        key = self.signing.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(password),
        )
        return cert.public_bytes(serialization.Encoding.PEM), key


def certificate_key(der: bytes) -> bytes:
    """The raw Ed25519 public key of a DER certificate; ValueError for any other key."""
    key = x509.load_der_x509_certificate(der).public_key()
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("not an Ed25519 certificate")
    return key.public_bytes(_RAW, _RAW_PUB)


def check_number(id_a: str, id_b: str, nonce_a: bytes, nonce_b: bytes) -> str:
    """The six digits both users compare when pairing; ``a`` is the device that invited."""
    digest = hashlib.sha256(
        b"kare-check-v1\n" + id_a.encode() + b"\n" + id_b.encode() + b"\n" + nonce_a + nonce_b
    ).digest()
    return f"{int.from_bytes(digest[:4], 'big') % 1_000_000:06d}"


SAFETY_VERSION = 0
SAFETY_ITERATIONS = 5200


def _safety_digits(public_key: bytes, device_id: str) -> str:
    digest = SAFETY_VERSION.to_bytes(2, "big") + public_key + device_id.encode()
    for _ in range(SAFETY_ITERATIONS):
        digest = hashlib.sha512(digest + public_key).digest()
    return "".join(
        f"{int.from_bytes(digest[i : i + 5], 'big') % 100_000:05d}" for i in range(0, 30, 5)
    )


def safety_number(key_a: bytes, key_b: bytes) -> str:
    """The 60 digits two paired devices both show (Signal's numeric fingerprint), in 12
    groups of 5; the same whichever device computes it."""
    digits = "".join(sorted(_safety_digits(k, peer_id(k)) for k in (key_a, key_b)))
    return " ".join(digits[i : i + 5] for i in range(0, 60, 5))


__all__ = [
    "Identity",
    "b64",
    "canonical",
    "certificate_key",
    "check_number",
    "one_line",
    "key_bytes",
    "signature_bytes",
    "strict_unb64",
    "peer_id",
    "safety_number",
    "unb64",
    "verify",
]
