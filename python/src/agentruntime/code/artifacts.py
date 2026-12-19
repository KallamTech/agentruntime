"""The interpreters the sandbox runs: pinned builds, checked by digest (SPEC §24.2).

They are not shipped in the package. ``python -m agentruntime.code fetch`` downloads
them once; the sandbox reads them from a directory and refuses a file whose
SHA-256 is not the pinned one.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

DIR_ENV = "AGENTRUNTIME_CODE_DIR"
CHUNK = 1 << 20


@dataclass(frozen=True)
class Artifact:
    name: str
    file: str
    url: str
    sha256: str
    size: int
    # For a zip archive: the interpreter inside it, and the folder of files it
    # reads at run time with where the guest finds that folder. Neither: the
    # file is the interpreter.
    wasm: str | None = None
    library: tuple[str, str] | None = None


PYTHON = Artifact(
    name="python",
    file="python-3.15.2-wasi_sdk-33.zip",
    url=(
        "https://github.com/brettcannon/cpython-wasi-build/releases/download/"
        "v3.15.2/python-3.15.2-wasi_sdk-33.zip"
    ),
    sha256="b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888",
    size=15528008,
    wasm="python.wasm",
    library=("lib/", "lib/"),
)

QUICKJS = Artifact(
    name="quickjs",
    file="qjs-wasi-0.18.0.wasm",
    url="https://github.com/quickjs-ng/quickjs/releases/download/v0.18.0/qjs-wasi.wasm",
    sha256="2c218412cb8b17e46ee91bea7556ec38f5b9b6bd6312fddd3ceeed14aa71eaaa",
    size=1571399,
)

ARTIFACTS = (PYTHON, QUICKJS)

# The scripts run inside QuickJS (built by sandbox/build.mjs), by SHA-256.
SCRIPTS = {
    "prelude.js": "700fe27695d8dc0207ac32cddfcedc0750a01291f72ae1874d4a0b587f412c0d",
    "ts_strip.js": "19dc673ae5f921e094af16d3664769c5cb5be5885542dd422304d5518673bf0f",
}


class ArtifactError(Exception):
    pass


def default_dir() -> Path:
    """``AGENTRUNTIME_CODE_DIR``, else ``~/.cache/agentruntime/code``."""
    named = os.environ.get(DIR_ENV)
    return Path(named) if named else Path.home() / ".cache" / "agentruntime" / "code"


def verified(artifact: Artifact, data: bytes) -> bytes:
    if len(data) != artifact.size or hashlib.sha256(data).hexdigest() != artifact.sha256:
        raise ArtifactError(
            f"{artifact.file} is not the pinned build (sha256 {artifact.sha256}). "
            "Delete it and run `python -m agentruntime.code fetch`."
        )
    return data


def load(artifact: Artifact, directory: Path) -> bytes:
    """The artifact's bytes from ``directory``, checked against its pin."""
    path = Path(directory) / artifact.file
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise ArtifactError(
            f"{path} is missing. Run `python -m agentruntime.code fetch` to download it."
        ) from None
    return verified(artifact, data)


def unpacked(artifact: Artifact, data: bytes) -> tuple[bytes, dict[str, bytes]]:
    """The interpreter in a verified artifact, and the files it reads, by guest path."""
    if artifact.wasm is None:
        return data, {}
    files: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            wasm = archive.read(artifact.wasm)
            if artifact.library is not None:
                inside, mounted = artifact.library
                for name in archive.namelist():
                    if name.startswith(inside) and name != inside:
                        # A name ending in "/" is a folder, kept even when empty.
                        files[mounted + name[len(inside) :]] = (
                            b"" if name.endswith("/") else archive.read(name)
                        )
    except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError, EOFError) as error:
        raise ArtifactError(f"{artifact.file} can't be unpacked: {error}") from error
    return wasm, files


def script(name: str) -> str:
    """A packaged sandbox script, checked against its pin."""
    data = resources.files("agentruntime.code").joinpath(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SCRIPTS[name]:
        raise ArtifactError(f"{name} is not the pinned script")
    return data.decode("utf-8")


def _https(url: str) -> str:
    if not url.startswith("https://"):
        raise ArtifactError(f"refusing to download over anything but https: {url}")
    return url


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, _https(newurl))


_opener = urllib.request.build_opener(_HttpsRedirects)


def _download(url: str, limit: int) -> bytes:
    with _opener.open(_https(url), timeout=120) as response:
        return response.read(limit + 1)


def fetch(
    directory: Path | None = None,
    artifacts: tuple[Artifact, ...] = ARTIFACTS,
    *,
    download: Callable[[str, int], bytes] = _download,
) -> list[Path]:
    """Downloads the artifacts ``directory`` doesn't hold yet; returns their paths."""
    directory = Path(directory) if directory else default_dir()
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for artifact in artifacts:
        path = directory / artifact.file
        paths.append(path)
        if path.exists():
            load(artifact, directory)
            continue
        data = verified(artifact, download(artifact.url, artifact.size))
        handle, partial = tempfile.mkstemp(dir=directory, prefix=artifact.file + ".")
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(data)
            os.replace(partial, path)
        except BaseException:
            Path(partial).unlink(missing_ok=True)
            raise
    return paths
