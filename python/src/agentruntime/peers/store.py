"""A device's peer state: JSON files in one folder, each written atomically, and encrypted
when the host gives a store key (PEERS.md §3.1). With a key, every write takes the next store
generation, bound into the file; a host that keeps the latest generation outside the store
(``generation``) has an older copy of the store, or of one file, refused."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from agentruntime.peers.identity import Identity, b64, unb64


class PeerStoreError(Exception):
    pass


def _sync(fd: int) -> None:
    """To the disk itself: plain fsync on macOS leaves the data in the drive's cache."""
    if sys.platform == "darwin":
        import fcntl

        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


def _sync_folder(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        _sync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


MANIFEST = "generation"
Generation = tuple[Callable[[], "int | None"], Callable[[int], None]]


def _ad(name: str, generation: int) -> bytes:
    return f"{name}\n{generation}".encode()


def encrypt_file(key: bytes, name: str, data: bytes, generation: int = 0) -> bytes:
    """The generation (8 bytes, big-endian), a random nonce, then ChaCha20-Poly1305 over
    ``data`` with the file name and the generation as associated data."""
    nonce = os.urandom(12)
    return (
        generation.to_bytes(8, "big")
        + nonce
        + ChaCha20Poly1305(key).encrypt(nonce, data, _ad(name, generation))
    )


def decrypt_file(key: bytes, name: str, data: bytes) -> tuple[int, bytes]:
    generation = int.from_bytes(data[:8], "big")
    try:
        return generation, ChaCha20Poly1305(key).decrypt(
            data[8:20], data[20:], _ad(name, generation)
        )
    except (InvalidTag, ValueError):
        raise PeerStoreError(
            f"cannot decrypt {name}: the peers store key is wrong, or the file was written "
            "without one"
        ) from None


class PeerStore:
    """``identity``, ``peers``, ``outbox``, ``asked``, ``answering``, ``rooms``."""

    def __init__(
        self, folder: str | Path, key: bytes | None = None, generation: Generation | None = None
    ):
        if key is not None and len(key) != 32:
            raise ValueError("the peers store key must be 32 bytes")
        if generation is not None and key is None:
            raise ValueError("a store generation needs a store key")
        self.key = key
        self.generation = generation
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        os.chmod(self.folder, 0o700)
        # The store's generation, and each file's as last written (``generation.json``).
        self.gen = 0
        self.files: dict[str, int] = {}
        if key is not None:
            path = self.folder / f"{MANIFEST}.json"
            if path.exists():
                self.gen, data = decrypt_file(key, path.name, path.read_bytes())
                self.files = json.loads(data)["files"]
        if generation is not None:
            stored = generation[0]()
            # Generation 1 with no count is a first write whose count wasn't saved (a crash
            # between them): it holds nothing older to roll back to.
            if stored is None and self.gen > 1:
                raise PeerStoreError(
                    f"the peers store is rolled back: generation {self.gen}, and the host keeps none"
                )
            kept = stored or 0
            if self.gen < kept:
                raise PeerStoreError(
                    f"the peers store is rolled back: generation {self.gen}, last written {kept}"
                )
            if self.gen > kept:
                generation[1](self.gen)

    def load(self, name: str, default: Any) -> Any:
        path = self.folder / f"{name}.json"
        if not path.exists():
            if self.generation is not None and self.files.get(path.name):
                raise PeerStoreError(f"the peers store is rolled back: {path.name} is missing")
            return default
        data = path.read_bytes()
        if self.key is not None:
            generation, data = decrypt_file(self.key, path.name, data)
            if self.generation is not None and generation < self.files.get(path.name, 0):
                raise PeerStoreError(f"the peers store is rolled back: {path.name} is older")
        try:
            return json.loads(data)
        except ValueError:
            raise PeerStoreError(
                f"{path.name} is not JSON: it is encrypted (pass the peers store key) or damaged"
            ) from None

    def save(self, name: str, value: Any) -> None:
        data = json.dumps(value, ensure_ascii=False, indent=1).encode()
        if self.key is None:
            self._write(f"{name}.json", data)
            return
        generation = self.gen + 1
        self._write(f"{name}.json", encrypt_file(self.key, f"{name}.json", data, generation))
        files = {**self.files, f"{name}.json": generation}
        manifest = json.dumps({"files": files}).encode()
        self._write(
            f"{MANIFEST}.json", encrypt_file(self.key, f"{MANIFEST}.json", manifest, generation)
        )
        self.gen, self.files = generation, files
        if self.generation is not None:
            self.generation[1](generation)

    def _write(self, filename: str, data: bytes) -> None:
        path = self.folder / filename
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            _sync(f.fileno())
        os.replace(tmp, path)
        _sync_folder(self.folder)

    def identity(self, name: str, rename: bool = False) -> tuple[Identity, bytes]:
        """This device's identity (made on first use; ``rename``: kept under ``name``) and its
        discovery secret."""
        data = self.load("identity", None)
        if data is None:
            data = {**Identity.generate(name).to_json(), "discovery": b64(os.urandom(32))}
            self.save("identity", data)
        elif rename and data["name"] != name:
            data = {**data, "name": name}
            self.save("identity", data)
        return Identity.from_json(data), unb64(data["discovery"])
