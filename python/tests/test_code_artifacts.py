import hashlib
from pathlib import Path

import pytest

from agentruntime.code import artifacts
from agentruntime.code.artifacts import (
    ARTIFACTS,
    SCRIPTS,
    Artifact,
    ArtifactError,
    fetch,
    load,
    script,
)

DATA = b"\0asm fake interpreter"
FAKE = Artifact(
    name="fake",
    file="fake.wasm",
    url="https://example.test/fake.wasm",
    sha256=hashlib.sha256(DATA).hexdigest(),
    size=len(DATA),
)
REPO = Path(__file__).resolve().parents[2]


class TestLoad:
    def test_returns_the_pinned_bytes(self, tmp_path):
        (tmp_path / FAKE.file).write_bytes(DATA)

        assert load(FAKE, tmp_path) == DATA

    def test_a_missing_file_says_how_to_get_it(self, tmp_path):
        with pytest.raises(
            ArtifactError, match="is missing. Run `python -m agentruntime.code fetch`"
        ):
            load(FAKE, tmp_path)

    @pytest.mark.parametrize("data", [DATA + b"x", DATA[:-1] + b"!", b""])
    def test_any_other_file_is_refused(self, tmp_path, data):
        (tmp_path / FAKE.file).write_bytes(data)

        with pytest.raises(ArtifactError, match="is not the pinned build"):
            load(FAKE, tmp_path)


class TestFetch:
    def test_downloads_what_is_missing(self, tmp_path):
        asked = []

        def download(url, limit):
            asked.append((url, limit))
            return DATA

        paths = fetch(tmp_path / "new", (FAKE,), download=download)

        assert paths == [tmp_path / "new" / FAKE.file]
        assert paths[0].read_bytes() == DATA
        assert asked == [(FAKE.url, FAKE.size)]
        assert [p.name for p in (tmp_path / "new").iterdir()] == [FAKE.file]

    def test_keeps_a_good_file(self, tmp_path):
        (tmp_path / FAKE.file).write_bytes(DATA)

        assert fetch(tmp_path, (FAKE,), download=lambda url, limit: pytest.fail("downloaded"))

    def test_refuses_a_bad_file_already_there(self, tmp_path):
        (tmp_path / FAKE.file).write_bytes(b"tampered")

        with pytest.raises(ArtifactError):
            fetch(tmp_path, (FAKE,), download=lambda url, limit: DATA)

        assert (tmp_path / FAKE.file).read_bytes() == b"tampered"

    def test_a_download_that_is_not_the_pin_is_not_saved(self, tmp_path):
        with pytest.raises(ArtifactError):
            fetch(tmp_path, (FAKE,), download=lambda url, limit: DATA + b"x")

        assert list(tmp_path.iterdir()) == []

    def test_a_failed_write_leaves_nothing_behind(self, tmp_path, monkeypatch):
        def fail(source, target):
            raise OSError("disk full")

        monkeypatch.setattr(artifacts.os, "replace", fail)

        with pytest.raises(OSError, match="disk full"):
            fetch(tmp_path, (FAKE,), download=lambda url, limit: DATA)

        assert list(tmp_path.iterdir()) == []

    def test_only_https(self):
        with pytest.raises(ArtifactError, match="https"):
            artifacts._download("http://example.test/x.wasm", 10)

    def test_download_reads_no_more_than_the_size_and_one(self, monkeypatch):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, limit):
                return b"x" * limit

        monkeypatch.setattr(artifacts._opener, "open", lambda url, timeout: Response())

        assert artifacts._download("https://example.test/x.wasm", 10) == b"x" * 11

    def test_a_redirect_off_https_is_refused(self):
        handler = artifacts._HttpsRedirects()
        request = artifacts.urllib.request.Request("https://example.test/x.wasm")

        with pytest.raises(ArtifactError, match="https"):
            handler.redirect_request(request, None, 302, "Found", {}, "http://example.test/x")
        followed = handler.redirect_request(
            request, None, 302, "Found", {}, "https://cdn.example.test/x"
        )
        assert followed.full_url == "https://cdn.example.test/x"


class TestUnpacked:
    def archive(self) -> bytes:
        import io
        import zipfile

        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("python.wasm", b"\0asm interpreter")
            archive.writestr("LICENSE", b"terms")
            archive.writestr("lib/", b"")
            archive.writestr("lib/python/os.py", b"import sys\n" * 50)
            archive.writestr("lib/python/empty/", b"")
            archive.writestr(zipfile.ZipInfo("lib/python/stored.txt"), b"as is")
        return data.getvalue()

    def test_a_plain_artifact_is_its_own_interpreter(self):
        assert artifacts.unpacked(FAKE, DATA) == (DATA, {})

    def test_an_archive_gives_the_interpreter_and_its_library(self):
        packed = Artifact(
            "p", "p.zip", "https://x", "0", 1, wasm="python.wasm", library=("lib/", "lib/")
        )

        wasm, files = artifacts.unpacked(packed, self.archive())

        assert wasm == b"\0asm interpreter"
        assert files == {
            "lib/python/os.py": b"import sys\n" * 50,
            "lib/python/empty/": b"",
            "lib/python/stored.txt": b"as is",
        }

    @pytest.mark.parametrize(
        "damage",
        [
            lambda data: data[:40],
            lambda data: b"not an archive",
            lambda data: data.replace(b"as is", b"as_is", 1),
        ],
    )
    def test_an_archive_that_cannot_be_read_is_an_artifact_error(self, damage):
        packed = Artifact(
            "p", "p.zip", "https://x", "0", 1, wasm="python.wasm", library=("lib/", "lib/")
        )

        with pytest.raises(ArtifactError, match="p.zip can't be unpacked"):
            artifacts.unpacked(packed, damage(self.archive()))

    def test_an_archive_without_its_interpreter_is_an_artifact_error(self):
        packed = Artifact("p", "p.zip", "https://x", "0", 1, wasm="missing.wasm")

        with pytest.raises(ArtifactError, match="can't be unpacked"):
            artifacts.unpacked(packed, self.archive())

    def test_the_library_can_be_mounted_elsewhere_or_left_out(self):
        moved = Artifact(
            "p", "p.zip", "https://x", "0", 1, wasm="python.wasm", library=("lib/python/", "usr/")
        )
        bare = Artifact("p", "p.zip", "https://x", "0", 1, wasm="python.wasm")

        assert sorted(artifacts.unpacked(moved, self.archive())[1]) == [
            "usr/empty/",
            "usr/os.py",
            "usr/stored.txt",
        ]
        assert artifacts.unpacked(bare, self.archive()) == (b"\0asm interpreter", {})


class TestDefaultDir:
    def test_environment_names_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENTRUNTIME_CODE_DIR", str(tmp_path))

        assert artifacts.default_dir() == tmp_path

    def test_else_the_user_cache(self, monkeypatch):
        monkeypatch.delenv("AGENTRUNTIME_CODE_DIR", raising=False)

        assert artifacts.default_dir() == Path.home() / ".cache" / "agentruntime" / "code"

    def test_fetch_uses_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENTRUNTIME_CODE_DIR", str(tmp_path))

        assert fetch(artifacts=(FAKE,), download=lambda url, limit: DATA) == [tmp_path / FAKE.file]


class TestPins:
    def test_artifacts_are_pinned_https_downloads(self):
        for artifact in ARTIFACTS:
            assert artifact.url.startswith("https://github.com/")
            assert len(artifact.sha256) == 64
            assert artifact.size > 0

    @pytest.mark.parametrize(
        ("name", "source"), [("prelude.js", "prelude.js"), ("ts_strip.js", "ts-strip.js")]
    )
    def test_packaged_scripts_are_the_built_ones(self, name, source):
        built = (REPO / "sandbox" / source).read_bytes()

        assert hashlib.sha256(built).hexdigest() == SCRIPTS[name]
        assert script(name) == built.decode()

    def test_a_changed_script_is_refused(self, monkeypatch):
        monkeypatch.setitem(SCRIPTS, "prelude.js", "0" * 64)

        with pytest.raises(ArtifactError, match="not the pinned script"):
            script("prelude.js")
