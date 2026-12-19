import io
import struct
import time
import zipfile
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from agentruntime.attachments import Attachments
from agentruntime.files import FileError, Limits, loader, parse, read_sheets, render_pages
from agentruntime.files.docx import MAX_XML_BYTES
from agentruntime.files.errors import requires
from agentruntime.files.sheets import sniff_delimiter, split_csv

FILES = Path(__file__).resolve().parents[2] / "conformance" / "cases" / "files"


def read(name: str) -> bytes:
    return (FILES / name).read_bytes()


def test_missing_module_names_the_extra():
    with pytest.raises(ImportError, match=r"install kallam-agentruntime\[files\]"):
        requires("agentruntime_no_such_module")


def test_docx_bomb_is_refused_before_unzipping():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", b" " * (MAX_XML_BYTES + 1))
    with pytest.raises(FileError, match="too large"):
        parse(buf.getvalue(), "docx")


def test_rendered_pages_follow_dpi():
    pages, total = render_pages(read("scanned.pdf"), 1, dpi=72)
    width, height = struct.unpack(">II", pages[0][16:24])
    assert (total, width, height) == (3, 612, 792)


def test_csv_quotes_and_line_endings():
    assert split_csv('a,"b,""c"""\r\nd,"e\nf"\rg', ",") == [
        ["a", 'b,"c"'],
        ["d", "e\nf"],
        ["g"],
    ]
    assert sniff_delimiter("a|b|c\n1|2|3\n") == "|"
    assert sniff_delimiter("just one column\nmore\n") == ","


async def test_loader_feeds_attachments_and_caches():
    fetched: list[str] = []

    async def fetch(att):
        fetched.append(att["id"])
        return read(att["file"])

    attachments = Attachments(loader(fetch, limits=Limits(hint="see Documents")))
    messages = [HumanMessage("Summarize", additional_kwargs={"message_id": "m1"})]
    att = {"id": "a1", "kind": "csv", "filename": "t.csv", "file": "tabs.csv", "message_id": "m1"}
    first = await attachments.inline(messages, [att], vision=False)
    again = await attachments.inline(messages, [att], vision=False)
    assert first[0].content == again[0].content
    assert first[0].content.startswith('<attachment id="a1" kind="csv" filename="t.csv">\na\tb\tc')
    assert fetched == ["a1"]


def test_huge_page_renders_within_the_pixel_cap():
    pages, _ = render_pages(read("huge_page.pdf"), 1)
    assert max(struct.unpack(">II", pages[0][16:24])) <= 3000


def test_quote_runs_stay_linear():
    started = time.monotonic()
    read_sheets(b"h1,h2\nx" + b'"' * 400_000 + b"\n", "csv")
    assert time.monotonic() - started < 3


def test_scan_folder_skips_links_and_counts_milliseconds(tmp_path):
    import os

    from agentruntime.files import scan_folder

    root = tmp_path / "root"
    outside = tmp_path / "outside"
    (root / "docs").mkdir(parents=True)
    outside.mkdir()
    (outside / "secret.txt").write_text("not here")
    (root / "docs" / "a.txt").write_text("a")
    os.utime(root / "docs" / "a.txt", ns=(1_700_000_000_123_400_000, 1_700_000_000_123_400_000))
    (root / "linked").symlink_to(outside, target_is_directory=True)
    (root / "secret.txt").symlink_to(outside / "secret.txt")
    scan = scan_folder(root)
    assert scan["files"] == [{"path": "docs/a.txt", "size": 1, "modified": 1_700_000_000_123}]
    assert scan_folder(root / "missing") == {
        "files": [],
        "too_large": [],
        "more": False,
        "unread": [""],
    }


def test_scan_folder_stops_inside_a_folder_and_passes_over_other_entries(tmp_path):
    import os

    from agentruntime.files import scan_folder

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_text("x")
    (tmp_path / "a" / "y.txt").write_text("y")
    (tmp_path / "b.txt").write_text("b")
    os.mkfifo(tmp_path / "a" / "pipe")
    scan = scan_folder(tmp_path, max_files=1)
    assert scan == {
        "files": [{"path": "a/x.txt", "size": 1, "modified": scan["files"][0]["modified"]}],
        "too_large": [],
        "more": True,
        "unread": [],
    }


def test_scan_folder_names_a_folder_it_cannot_open(tmp_path):
    from agentruntime.files import scan_folder

    (tmp_path / "shut").mkdir()
    (tmp_path / "shut" / "x.txt").write_text("x")
    (tmp_path / "y.txt").write_text("y")
    (tmp_path / "shut").chmod(0o000)
    try:
        scan = scan_folder(tmp_path)
    finally:
        (tmp_path / "shut").chmod(0o755)
    assert [f["path"] for f in scan["files"]] == ["y.txt"]
    assert scan["unread"] == ["shut"]
