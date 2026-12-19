import asyncio
import io
import random
import struct
import subprocess
import sys
import threading
import zipfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from agentruntime import files
from agentruntime.attachments import Attachments, fence
from agentruntime.files import (
    EmptyFile,
    FileError,
    FileTooLarge,
    Limits,
    UnsupportedFile,
    detect,
    isolate,
    loader,
    matches,
    parse,
    read_sheets,
    render_pages,
    sniff,
)
from agentruntime.files import archive as archive_mod
from agentruntime.files import sheets as sheets_mod
from agentruntime.files import xlsx as xlsx_mod
from agentruntime.files.archive import Archive
from agentruntime.files.docx import parse_docx
from agentruntime.files.errors import requires
from agentruntime.files.pdf import parse_pdf, render_pdf
from agentruntime.files.sheets import _csv_rows, build_sheet, format_cell, render_sheet
from agentruntime.files.text import decode, lines
from agentruntime.files.xmlscan import scan_xml

FILES = Path(__file__).resolve().parents[2] / "conformance" / "cases" / "files"
HERE = Limits(isolate=False)
W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
M_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG = "http://schemas.openxmlformats.org/package/2006/relationships"


def read(name: str) -> bytes:
    return (FILES / name).read_bytes()


def zipped(parts: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    return buf.getvalue()


def docx(body: str) -> bytes:
    return zipped(
        {"word/document.xml": f"<w:document {W_NS}><w:body>{body}</w:body></w:document>".encode()}
    )


def xlsx(
    sheet: str, strings: str | None = None, styles: str | None = None, book: str = ""
) -> bytes:
    rels = f'<Relationship Id="rId1" Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/>'
    parts = {
        "xl/workbook.xml": (
            f'<workbook xmlns="{M_NS}" xmlns:r="{REL}">{book}<sheets>'
            '<sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ).encode(),
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{M_NS}">{sheet}</worksheet>'.encode(),
    }
    if strings is not None:
        rels += f'<Relationship Id="rId2" Type="{REL}/sharedStrings" Target="sharedStrings.xml"/>'
        parts["xl/sharedStrings.xml"] = f'<sst xmlns="{M_NS}">{strings}</sst>'.encode()
    if styles is not None:
        rels += f'<Relationship Id="rId3" Type="{REL}/styles" Target="styles.xml"/>'
        parts["xl/styles.xml"] = f'<styleSheet xmlns="{M_NS}">{styles}</styleSheet>'.encode()
    parts["xl/_rels/workbook.xml.rels"] = (
        f'<Relationships xmlns="{PKG}">{rels}</Relationships>'.encode()
    )
    return zipped(parts)


def rows_of(data: bytes) -> list[list[str]]:
    return read_sheets(data, "xlsx", HERE)[0].display


# zip structure


def _end(data: bytes) -> int:
    return data.rindex(b"PK\x05\x06")


def _patch(data: bytes, at: int, fmt: str, *values) -> bytes:
    out = bytearray(data)
    struct.pack_into(fmt, out, at, *values)
    return bytes(out)


def test_zip_structure_is_checked():
    good = zipped({"a.xml": b"<a/>"})
    end = _end(good)
    central = good.rindex(b"PK\x01\x02")
    bad = {
        "multi-disk": _patch(good, end + 4, "<H", 1),
        "short directory": _patch(good, end + 12, "<I", 10),
        "not a central entry": _patch(good, central, "<I", 0),
        "name runs past": _patch(good, central + 28, "<H", 200),
        "local header elsewhere": _patch(good, central + 42, "<I", end),
        "body past directory": _patch(good, central + 20, "<I", 5000),
        "bad utf-8 name": _patch(good, central + 8, "<H", 0x800).replace(b"a.xml", b"\xff.xml"),
        "deflate method 9": _patch(good, central + 10, "<H", 9),
    }
    for why, data in bad.items():
        with pytest.raises(FileError) as err:
            Archive(data, "docx", 1 << 20)
        assert err.value.code == "unreadable", why


def test_zip_with_too_many_entries_is_too_large():
    good = zipped({"a.xml": b"<a/>"})
    data = _patch(good, _end(good) + 8, "<HH", 10_001, 10_001)
    with pytest.raises(FileTooLarge):
        Archive(data, "docx", 1 << 20)


def test_zip_parts_inflate_exactly():
    stored = Archive(zipped({"a.xml": b"<a/>"}, zipfile.ZIP_STORED), "docx", 1 << 20)
    assert stored.read("a.xml", 100) == b"<a/>"
    with pytest.raises(FileError, match="a part is missing"):
        stored.read("b.xml", 100)

    payload = b"x" * 5000
    packed = zipped({"a.xml": payload})
    central = packed.rindex(b"PK\x01\x02")
    liar = _patch(packed, central + 24, "<I", 10)
    with pytest.raises(FileTooLarge):
        Archive(liar, "docx", 1 << 20).read("a.xml", 100)

    archive = Archive(packed, "docx", 6000)
    archive.read("a.xml", 1 << 20)
    with pytest.raises(FileTooLarge):
        archive.read("a.xml", 1 << 20)

    name_len, extra_len = struct.unpack_from("<HH", packed, 26)
    body = 30 + name_len + extra_len
    garbage = packed[:body] + b"\xff" * 4 + packed[body + 4 :]
    with pytest.raises(FileError, match="bad deflate data|bad CRC|truncated"):
        Archive(garbage, "docx", 1 << 20).read("a.xml", 1 << 20)

    (size,) = struct.unpack_from("<I", packed, central + 20)
    cut = _patch(packed, central + 20, "<I", size - 2)
    cut = _patch(cut, 18, "<I", size - 2)
    with pytest.raises(FileError, match="truncated part|bad deflate"):
        Archive(cut, "docx", 1 << 20).read("a.xml", 1 << 20)


def test_stored_part_must_match_its_crc():
    data = zipped({"a.xml": b"<a/>"}, zipfile.ZIP_STORED)
    flipped = data.replace(b"<a/>", b"<b/>", 1)
    with pytest.raises(FileError, match="bad CRC"):
        Archive(flipped, "docx", 1 << 20).read("a.xml", 100)


def test_zip_reader_matches_zipfile_on_random_archives():
    rng = random.Random(7)
    for _ in range(30):
        parts = {
            f"p{i}/{rng.randrange(1000)}.xml": bytes(
                rng.randrange(256) for _ in range(rng.randrange(300))
            )
            for i in range(rng.randrange(1, 5))
        }
        data = zipped(parts, rng.choice([zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED]))
        archive = Archive(data, "xlsx", 1 << 20)
        for name, body in parts.items():
            assert archive.read(name, 1 << 20) == body


# XML


class Collect:
    def __init__(self):
        self.events = []

    def open(self, tag, attrs):
        self.events.append(("open", tag, attrs))

    def close(self, tag):
        self.events.append(("close", tag))

    def text(self, text):
        self.events.append(("text", text))


def test_xml_scan_names_and_caps():
    found = Collect()
    count = scan_xml(b'<a xmlns="urn:x" xmlns:p="urn:p" p:k="v" k="w">t<b/></a>', found, "docx", 10)
    assert count == 2
    assert found.events[0] == ("open", "{urn:x}a", {"{urn:p}k": "v", "k": "w"})
    with pytest.raises(FileTooLarge, match="too many XML elements"):
        scan_xml(b"<a><b/><b/></a>", Collect(), "docx", 2)
    with pytest.raises(FileError, match="nested too deeply"):
        scan_xml(b"<a>" * 300 + b"</a>" * 300, Collect(), "docx", 1000)
    with pytest.raises(FileError, match="DTDs are not allowed"):
        scan_xml(b'<!DOCTYPE a [<!ENTITY e "x">]><a>&e;</a>', Collect(), "docx", 10)
    with pytest.raises(FileError) as err:
        scan_xml(b"<a>&undefined;</a>", Collect(), "docx", 10)
    assert err.value.code == "unreadable"
    with pytest.raises(FileError):
        scan_xml("<a>café</a>".encode("latin-1"), Collect(), "docx", 10)


def test_xml_is_fed_in_chunks(monkeypatch):
    from agentruntime.files import xmlscan

    monkeypatch.setattr(xmlscan, "_CHUNK", 3)
    found = Collect()
    scan_xml(b"<a>hello<b/>world</a>", found, "docx", 10)
    text = "".join(e[1] for e in found.events if e[0] == "text")
    assert text == "helloworld"


# docx


def test_docx_tables_wrappers_and_props():
    body = (
        "<w:tbl><w:tblPr/><w:sdt><w:sdtContent><w:tr>"
        '<w:tc><w:tcPr><w:gridSpan w:val="2"/><w:gridSpan w:val="5"/><w:vMerge w:val="restart"/>'
        "<w:vMerge/></w:tcPr><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>"
        "<w:customXml><w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:customXml>"
        "<w:trPr/></w:tr></w:sdtContent></w:sdt>"
        "<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p><w:r><w:t>gone</w:t></w:r></w:p></w:tc>"
        '<w:tc><w:tcPr/><w:tcPr><w:gridSpan w:val="3"/></w:tcPr><w:p><w:r><w:t>c</w:t></w:r></w:p></w:tc></w:tr>'
        "</w:tbl>"
        "<w:ins><w:p><w:r><w:t>inserted</w:t></w:r></w:p></w:ins>"
        "<w:p><w:r><w:t>x<w:y/>lost</w:t><w:tab><w:t>no</w:t></w:tab><w:noBreakHyphen/>"
        '<w:br w:type="column"/><w:cr/></w:r><w:del><w:r><w:t>deleted</w:t></w:r></w:del></w:p>'
        "<w:sectPr><w:p><w:r><w:t>ignored</w:t></w:r></w:p></w:sectPr>"
    )
    xml = f"<w:document {W_NS}><w:body>{body}</w:body><w:body><w:p><w:r><w:t>second</w:t></w:r></w:p></w:body></w:document>"
    text, stopped = parse_docx(zipped({"word/document.xml": xml.encode()}), 1000)
    assert text == "a\ta\tb\n\tc\ninserted\nx\t-\n"
    assert not stopped


def test_docx_without_body_or_document():
    xml = f"<w:document {W_NS}/>".encode()
    assert parse_docx(zipped({"word/document.xml": xml}), 100) == ("", False)
    with pytest.raises(FileError, match="no word/document.xml"):
        parse_docx(zipped({"other.xml": b"<a/>"}), 100)


def test_docx_text_cap_is_absolute(monkeypatch):
    from agentruntime.files import docx as docx_mod

    monkeypatch.setattr(docx_mod, "MAX_TEXT_CHARS", 10)
    with pytest.raises(FileTooLarge, match="docx text is too large"):
        parse_docx(docx("<w:p><w:r><w:t>" + "x" * 20 + "</w:t></w:r></w:p>"), 1000)


# xlsx


def test_xlsx_values_of_every_type():
    sheet = (
        "<sheetData>"
        '<row r="1"><c r="A1" t="inlineStr"><is><t>H1</t></is></c><c r="B1" t="inlineStr"><is><t>H2</t></is></c>'
        '<c r="C1" t="inlineStr"><is><t>H3</t></is></c><c r="D1" t="inlineStr"><is><t>H4</t></is></c></row>'
        '<row><c t="b"><v>1</v></c><c t="e"><v>#N/A</v></c><c t="d"><v>2024-01-02T03:04:05+01:00</v></c>'
        '<c t="d"><v>not a date</v></c></row>'
        '<row r="x"><c t="str"><v>formula text<x/>tail</v></c><c t="inlineStr"><is><r><t>ru</t></r><t>n</t>'
        '<rPh><t>phonetic</t></rPh></is><is><t>second</t></is></c><c s="99999999999"><v>2</v></c>'
        '<c t="d"><v>' + "9" * 70 + "</v></c></row>"
        "</sheetData>"
    )
    found = rows_of(xlsx(sheet))
    assert found[0] == ["true", "", "2024-01-02 02:04", "not a date"]
    assert found[1][:3] == ["formula text", "run", "2"]
    assert found[1][3] == "9" * 70


def test_xlsx_formulas_are_shared_and_capped():
    long = "A" * 9000
    sheet = (
        "<sheetData>"
        '<row r="1"><c r="A1" t="inlineStr"><is><t>Total</t></is></c><c r="B1" t="inlineStr"><is><t>Other</t></is></c></row>'
        f'<row r="2"><c r="A2"><f t="shared" si="0" ref="A2:A4">{long}</f><v>1</v></c><c r="B2"><f>B1</f><v>2</v></c></row>'
        '<row r="3"><c r="A3"><f t="shared" si="0"/><v>1</v></c><c r="B3"><v>3</v></c></row>'
        '<row r="4"><c r="A4"><f t="shared" si="9"/></c></row>'
        "</sheetData>"
    )
    sheet_obj = read_sheets(xlsx(sheet), "xlsx", HERE)[0]
    assert sheet_obj.column_formulas[0]["role"] == "formula"
    assert sheet_obj.column_formulas[0]["formula_preview"] == "=" + "A" * 119
    assert sheet_obj.column_formulas[1]["role"] == "mixed"


def test_xlsx_bounds(monkeypatch):
    cell = '<row r="1"><c r="A1" t="inlineStr"><is><t>Head</t></is></c></row>'
    with pytest.raises(FileError, match="column out of range"):
        rows_of(xlsx(f'<sheetData>{cell}<row r="2"><c r="XFE2"><v>1</v></c></row></sheetData>'))
    with pytest.raises(FileError, match="shared string is missing"):
        rows_of(
            xlsx('<sheetData><row><c t="s"><v>x</v></c></row></sheetData>', "<si><t>a</t></si>")
        )
    with pytest.raises(FileTooLarge, match="too many cells"):
        read_sheets(
            xlsx("<sheetData><row><c><v>1</v></c><c><v>2</v></c><c><v>3</v></c></row></sheetData>"),
            "xlsx",
            Limits(isolate=False, cells=2),
        )
    with pytest.raises(FileTooLarge, match="too many cells"):
        read_sheets(
            xlsx('<sheetData><row><c r="A1"><v>1</v></c><c r="Z1"><v>2</v></c></row></sheetData>'),
            "xlsx",
            Limits(isolate=False, cells=5),
        )
    with pytest.raises(FileTooLarge, match="too many strings"):
        read_sheets(
            xlsx("<sheetData/>", "<si><t>a</t></si>" * 3), "xlsx", Limits(isolate=False, cells=2)
        )
    monkeypatch.setattr(xlsx_mod, "MAX_STRING_CHARS", 5)
    with pytest.raises(FileTooLarge, match="too much text"):
        rows_of(xlsx("<sheetData/>", "<si><t>abcdef</t></si>"))
    monkeypatch.setattr(xlsx_mod, "MAX_SHEET_CHARS", 5)
    with pytest.raises(FileTooLarge, match="too much text"):
        rows_of(xlsx('<sheetData><row><c t="str"><v>abcdef</v></c></row></sheetData>'))
    monkeypatch.setattr(xlsx_mod, "MAX_RELATIONSHIPS", 0)
    with pytest.raises(FileTooLarge, match="too many relationships"):
        rows_of(xlsx("<sheetData/>"))


def test_xlsx_without_workbook_or_with_styles():
    with pytest.raises(FileError, match="no workbook"):
        read_sheets(zipped({"x.xml": b"<a/>"}), "xlsx", HERE)
    styles = (
        '<numFmts><numFmt numFmtId="164" formatCode="0.0"/><numFmt numFmtId="x" formatCode="y"/>'
        '<numFmt numFmtId="164" formatCode="0.000"/></numFmts><numFmts><numFmt numFmtId="165" formatCode="yyyy"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="165"/><xf numFmtId="bad"/></cellXfs>'
    )
    sheet = (
        '<sheetData><row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c>'
        '<c t="inlineStr"><is><t>C</t></is></c></row>'
        '<row r="2"><c s="1"><v>1.23456</v></c><c s="2"><v>45000</v></c><c s="3"><v>2.5</v></c></row></sheetData>'
    )
    assert rows_of(xlsx(sheet, styles=styles)) == [["1.235", "45000", "2.5"]]


def test_xlsx_cap_on_styles(monkeypatch):
    monkeypatch.setattr(xlsx_mod, "MAX_STYLES", 1)
    styles = (
        '<numFmts><numFmt numFmtId="164" formatCode="0.0"/><numFmt numFmtId="165" formatCode="0.00"/></numFmts>'
        '<cellXfs><xf numFmtId="164"/><xf numFmtId="165"/></cellXfs>'
    )
    sheet = (
        '<sheetData><row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c>'
        '<c t="inlineStr"><is><t>C</t></is></c></row>'
        '<row r="2"><c s="0"><v>1.25</v></c><c s="1"><v>1.25</v></c><c><v>1</v></c></row></sheetData>'
    )
    assert rows_of(xlsx(sheet, styles=styles)) == [["1.2", "1.25", "1"]]


def test_unescaped_cells_are_clean():
    assert xlsx_mod.clean("a\x00b\ud800c") == "abc"
    assert xlsx_mod.clean("😀") == "\U0001f600"
    assert xlsx_mod.clean("plain") == "plain"


def test_targets_resolve_inside_the_package():
    assert xlsx_mod._target("xl/workbook.xml", "worksheets/./a.xml") == "xl/worksheets/a.xml"
    assert xlsx_mod._target("xl/workbook.xml", "/xl//b.xml") == "xl/b.xml"
    assert xlsx_mod._target("xl/workbook.xml", "../../c.xml") is None
    assert xlsx_mod._target("", "xl/workbook.xml") == "xl/workbook.xml"


# sheets


def _reference_csv(text: str, delimiter: str) -> list[list[str]]:
    rows, row, cell = [], [], []
    filled = quoted = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if quoted:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    cell.append('"')
                    filled = True
                    i += 1
                else:
                    quoted = False
            else:
                cell.append(ch)
                filled = filled or not ch.isspace()
        elif ch == '"' and not filled:
            cell = []
            quoted = True
        elif ch == delimiter:
            row.append("".join(cell))
            cell, filled = [], False
        elif ch in "\r\n":
            row.append("".join(cell))
            rows.append(row)
            row, cell, filled = [], [], False
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 1
        else:
            cell.append(ch)
            filled = filled or not ch.isspace()
        i += 1
    if cell or row:
        row.append("".join(cell))
        rows.append(row)
    return rows


def test_csv_splitter_matches_the_reference():
    rng = random.Random(11)
    alphabet = ['"', ",", ";", "\r", "\n", " ", "\t", "a", "b", "é"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(25)))
        for delimiter in (",", ";"):
            assert list(_csv_rows(text, delimiter)) == _reference_csv(text, delimiter), repr(text)


def test_lines_match_splitlines():
    rng = random.Random(3)
    alphabet = ["a", "\r", "\n", "\x0b", "\x0c", "\x1c", "\x85", " ", " ", " "]
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(12)))
        assert list(lines(text)) == text.splitlines()


def test_csv_caps():
    with pytest.raises(FileTooLarge, match="too many cells"):
        read_sheets(b"a,b\n1,2\n3,4\n", "csv", Limits(isolate=False, cells=3))
    with pytest.raises(FileError, match="not decodable"):
        read_sheets(b"\xff\xfe\x00\xd8", "csv", HERE)
    with pytest.raises(FileError, match="not decodable"):
        parse(b"\xff\xfe\x00\xd8", "text", HERE)
    with pytest.raises(FileError, match="not decodable"):
        parse(b"\xff\xfe\x00\xd8", "csv", HERE)
    assert decode(b"\xff\xfe\x00\xd8") is None


def test_read_sheets_refuses_other_kinds_and_wraps_bugs(monkeypatch):
    with pytest.raises(FileError, match="not a spreadsheet kind"):
        read_sheets(b"x", "pdf", HERE)
    with pytest.raises(FileError, match="not a spreadsheet kind"):
        sheets_mod.read_sheets_here(b"x", "pdf", HERE)
    with pytest.raises(FileTooLarge):
        sheets_mod.read_sheets_here(b"xxxx", "csv", Limits(isolate=False, max_bytes=2))

    def boom(*_args):
        raise KeyError("bug")

    monkeypatch.setattr(sheets_mod, "_read_csv", boom)
    with pytest.raises(FileError, match="unreadable csv") as err:
        read_sheets(b"a,b\n", "csv", HERE)
    assert "bug" not in str(err.value)


def test_parse_xlsx_across_sheets_and_cut():
    two = (
        '<sheetData><row r="1"><c t="inlineStr"><is><t>Name</t></is></c><c t="inlineStr"><is><t>Value</t></is></c></row>'
        + "".join(
            f'<row r="{n}"><c t="inlineStr"><is><t>r{n}</t></is></c><c><v>{n}</v></c></row>'
            for n in range(2, 6)
        )
        + "</sheetData>"
    )
    rels = "".join(
        f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in (1, 2, 3)
    )
    data = zipped(
        {
            "xl/workbook.xml": (
                f'<workbook xmlns="{M_NS}" xmlns:r="{REL}"><sheets>'
                + "".join(f'<sheet name="S{i}" r:id="rId{i}"/>' for i in (1, 2, 3))
                + "</sheets></workbook>"
            ).encode(),
            "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{PKG}">{rels}</Relationships>'.encode(),
            **{
                f"xl/worksheets/sheet{i}.xml": f'<worksheet xmlns="{M_NS}">{two}</worksheet>'.encode()
                for i in (1, 2, 3)
            },
        }
    )
    found = parse(data, "xlsx", Limits(isolate=False, rows=4))
    assert found["truncated"]
    assert "# Sheet: S1" in found["parsed_text"]
    assert "# Sheet: S2" not in found["parsed_text"]
    found = parse(data, "xlsx", Limits(isolate=False, rows=6, text_chars=60))
    assert found["truncated"] and found["parsed_text"].endswith("(truncated)")
    found = parse(data, "xlsx", Limits(isolate=False, text_chars=25))
    assert found["parsed_text"].endswith("(truncated)")


def test_wide_rows_are_cut_while_rendering():
    found = sheets_mod._row_text(["a" * 10, "b" * 10, "c" * 10, "", ""], 15)
    assert found == "a" * 10 + "\t" + "b" * 10
    assert sheets_mod._row_text(["", ""], 10) == ""


def test_format_cell_edges():
    assert format_cell(date(2024, 1, 2)) == "2024-01-02"
    assert format_cell(1.5, "0." + "0" * 40) == "1.5"
    assert format_cell(1.23456, "0" * 300 + ".000") == "1.23"
    assert format_cell(object.__new__(type("X", (), {"__str__": lambda self: "x"}))) == "x"


def test_header_rows_above_and_below():
    rows = [
        ["Report"],
        ["G1", None, "G2", None, "G3", None],
        ["A", "B", "C", "D", "E", "F"],
        ["u1", "u2", None, None, None, None],
        *[[1, 2, 3, 4, 5, 6] for _ in range(6)],
    ]
    sheet = build_sheet("S", 1, rows)
    assert sheet is not None
    assert sheet.header[:2] == ["G1 / A / u1", "G1 / B / u2"]
    assert sheet.preamble == ["Report"]
    assert build_sheet("S", 1, []) is None
    assert "# Sheet: S" in render_sheet(sheet)


# text, pdf


def test_text_caps_and_note():
    found = parse(b"x" * 50, "text", Limits(isolate=False, text_chars=10, hint="see docs"))
    assert found["parsed_text"] == "x" * 10 + "\n… (truncated; see docs)"
    found = parse(b"a\n" * 30, "csv", Limits(isolate=False, rows=5, text_chars=4))
    assert found["truncated"] and found["parsed_text"].endswith("(25 more rows truncated)")


def test_pdf_reading_stops_at_the_text_cap():
    text, pages, failed = parse_pdf(read("four_pages.pdf"), 50, 10)
    assert pages == 4 and failed == 0 and text.count("Page") == 1


def test_pdf_errors(monkeypatch):
    pypdf = requires("pypdf")

    class Broken:
        def __init__(self, *_a, **_k):
            raise pypdf.errors.DependencyError("cryptography>=3.1 is required")

    monkeypatch.setattr(pypdf, "PdfReader", Broken)
    with pytest.raises(ImportError, match=r"install kallam-agentruntime\[files\]"):
        parse_pdf(read("text.pdf"), 50, 1000)

    class NoPages:
        is_encrypted = False

        def __init__(self, *_a, **_k):
            pass

        @property
        def pages(self):
            raise ValueError("no tree")

    monkeypatch.setattr(pypdf, "PdfReader", NoPages)
    with pytest.raises(FileError, match="no page tree"):
        parse_pdf(read("text.pdf"), 50, 1000)

    class Page:
        def extract_text(self):
            raise ValueError("bad page")

    class AllFail(NoPages):
        pages = [Page(), Page()]

    monkeypatch.setattr(pypdf, "PdfReader", AllFail)
    with pytest.raises(FileError, match="no text could be read from 2 pages"):
        parse_pdf(read("text.pdf"), 50, 1000)


def test_render_budget_and_bad_pages(monkeypatch):
    pages, total = render_pdf(read("scanned.pdf"), 3, 36, 10**9)
    assert (len(pages), total) == (3, 3)
    pages, total = render_pdf(read("scanned.pdf"), 3, 36, len(pages[0]) + 1)
    assert (len(pages), total) == (1, 3)
    from agentruntime.files import pdf as pdf_mod

    def fail(*_args):
        raise RuntimeError("page")

    monkeypatch.setattr(pdf_mod, "_render", fail)
    assert render_pdf(read("scanned.pdf"), 3, 36, 10**9) == ([], 3)
    with pytest.raises(FileError):
        render_pdf(b"not a pdf", 3, 36, 10**9)
    with pytest.raises(FileTooLarge):
        render_pages(read("scanned.pdf"), limits=Limits(max_bytes=10))


def test_pdfium_renders_one_at_a_time():
    data = read("scanned.pdf")
    errors: list[BaseException] = []

    def work():
        try:
            for _ in range(5):
                assert render_pdf(data, 3, 36, 10**9)[1] == 3
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# detect


def test_sniff_and_detect_with_content():
    assert sniff(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert sniff(b"GIF89a") == "image/gif"
    assert sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff(b"hello") is None
    assert matches(read("lease.docx"), "xlsx")
    assert not matches(read("text.pdf"), "docx")
    assert matches(b"a,b\n", "csv")
    assert detect("x.gif", "image/png", b"GIF89a...") == ("image", "image/gif")
    with pytest.raises(UnsupportedFile):
        detect("x.xlsx", None, b"not a zip")


# isolation


def test_isolated_and_in_process_reads_agree():
    data = read("report.xlsx")
    assert parse(data, "xlsx") == parse(data, "xlsx", HERE)
    away = read_sheets(data, "xlsx")
    here = read_sheets(data, "xlsx", HERE)
    assert [s.display for s in away] == [s.display for s in here]
    cells = read_sheets(read("cells.xlsx"), "xlsx")
    assert cells[0].rows == read_sheets(read("cells.xlsx"), "xlsx", HERE)[0].rows
    assert render_pages(read("scanned.pdf"), 2, 36) == render_pages(
        read("scanned.pdf"), 2, 36, HERE
    )
    every, _ = render_pages(read("scanned.pdf"), 3, 36, HERE)
    for limits in (Limits(), HERE):
        assert render_pages(read("scanned.pdf"), 5, 36, limits, first_page=2) == (every[1:], 3)
    assert render_pages(read("scanned.pdf"), 2, 36, HERE, first_page=0) == (every[:2], 3)


def test_isolated_errors_keep_their_kind():
    with pytest.raises(EmptyFile):
        parse(read("empty.txt"), "text")
    with pytest.raises(FileError) as err:
        read_sheets(read("corrupt.xlsx"), "xlsx")
    assert err.value.code == "unreadable"
    with pytest.raises(FileTooLarge, match="longer than"):
        read_sheets(read("report.xlsx"), "xlsx", Limits(seconds=0.001))


def test_values_cross_the_process_boundary():
    for value in (
        datetime(2024, 1, 2, 3, 4, 5, 6),
        date(2024, 1, 2),
        time(3, 4, 5, 6),
        timedelta(days=-1, seconds=5, microseconds=7),
        1.5,
        "s",
        None,
        True,
    ):
        assert isolate.decode_value(isolate.encode_value(value)) == value
    with pytest.raises(FileError):
        isolate.decode_value(["mystery", 1])
    with pytest.raises(FileError):
        isolate.decode_sheets([{"name": "x", "evil": 1}])
    with pytest.raises(FileError):
        isolate.decode_pages("nope")
    assert isolate.decode_sheets("nope") == []


class FakeProc:
    def __init__(self, out: bytes, code: int = 0, hang: bool = False):
        self.out, self.returncode, self.hang = out, code, hang
        self.killed = False

    def communicate(self, payload=None, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("worker", timeout)
        return self.out, b""

    def kill(self):
        self.killed = True


def _fake(monkeypatch, proc):
    monkeypatch.setattr(isolate.subprocess, "Popen", lambda *a, **k: proc)


def test_isolate_reports_what_the_child_did(monkeypatch):
    _fake(monkeypatch, FakeProc(b"", 1))
    with pytest.raises(RuntimeError, match="did not start"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY, -9))
    with pytest.raises(FileTooLarge, match="too much memory or time"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY, -11))
    with pytest.raises(FileError, match="the reader stopped"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY + b"[1]"))
    with pytest.raises(FileError, match="the reader stopped"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY + b'{"error": "import", "message": "install x"}'))
    with pytest.raises(ImportError, match="install x"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY + b'{"error": "weird", "message": "m"}'))
    with pytest.raises(FileError, match="m"):
        isolate.run("parse", b"x", Limits(), kind="text")
    _fake(monkeypatch, FakeProc(isolate.READY + b'{"value": {"parsed_text": 5}}'))
    with pytest.raises(FileError):
        parse(b"x", "text")
    proc = FakeProc(isolate.READY, hang=True)
    _fake(monkeypatch, proc)
    with pytest.raises(FileTooLarge, match="longer than"):
        isolate.run("parse", b"x", Limits(seconds=0.5), kind="text")
    assert proc.killed


def test_isolate_kills_the_child_when_interrupted(monkeypatch):
    class Interrupted(FakeProc):
        def communicate(self, payload=None, timeout=None):
            if not self.killed:
                raise KeyboardInterrupt
            return b"", b""

    proc = Interrupted(b"")
    _fake(monkeypatch, proc)
    with pytest.raises(KeyboardInterrupt):
        isolate.run("parse", b"x", Limits(), kind="text")
    assert proc.killed


def test_frozen_apps_read_in_process(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert not isolate.available()
    assert parse(b"hello", "text")["parsed_text"] == "hello"


def test_worker_answers_errors_as_json():
    def ask(op: str, data: bytes, **args) -> bytes:
        import json

        header = json.dumps({"op": op, "args": args, "limits": Limits().__dict__}).encode()
        proc = subprocess.run(
            [sys.executable, "-P", "-m", "agentruntime.files.worker"],
            input=len(header).to_bytes(4, "big") + header + data,
            capture_output=True,
            check=False,
        )
        return proc.stdout

    assert b'"unknown operation' in ask("explode", b"x")
    assert b'"error": "unreadable"' in ask("sheets", b"x", kind="xlsx")
    assert b'"value"' in ask("render", read("scanned.pdf"), max_pages=1, dpi=36, max_bytes=10**9)


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_DATA is enforced on Linux")
def test_memory_cap_is_too_large(monkeypatch):
    monkeypatch.setattr(isolate, "_ENV", tuple(k for k in isolate._ENV if "COVERAGE" not in k))
    rows = "".join(f"{i},x\n" for i in range(1_000_000)).encode()
    with pytest.raises(FileTooLarge, match="too much memory"):
        read_sheets(rows, "csv", Limits(memory_mb=150, seconds=120))


# loader and attachments


def test_loader_edges():
    async def run():
        async def fetch(att):
            if att.get("boom"):
                raise OSError("down")
            return att.get("data")

        load = loader(fetch, limits=Limits(text_chars=5))
        assert await load({"kind": "pdf", "boom": True}, True) == {
            "kind": "pdf",
            "parsed_text": "",
            "retry": True,
        }
        scanned = read("scanned.pdf")
        assert (await load({"kind": "pdf", "data": scanned}, True))["total_pages"] == 3
        big = loader(fetch, limits=Limits(max_bytes=10))
        assert await big({"kind": "image", "data": read("pixel.png")}, True) == {
            "kind": "image",
            "unavailable": True,
        }

        async def texts(att):
            return "abcdefghij"

        capped = loader(fetch, texts, Limits(text_chars=5))
        assert (await capped({"kind": "text"}, False))["parsed_text"].startswith("abcde\n…")

        async def empty(att):
            return ""

        scan = loader(fetch, empty)
        assert await scan({"kind": "pdf", "data": None}, True) == {
            "kind": "pdf_scanned",
            "unavailable": True,
        }

        def boom(*_a):
            raise RuntimeError("worker down")

        from agentruntime import files as files_mod

        original = files_mod.render_pages
        files_mod.render_pages = boom
        try:
            assert await scan({"kind": "pdf", "data": scanned}, True) == {
                "kind": "pdf_scanned",
                "unavailable": True,
                "retry": True,
            }
        finally:
            files_mod.render_pages = original

    asyncio.run(run())


def test_attachment_cache_is_bounded_by_size():
    async def run():
        calls: list[str] = []

        async def load(att, vision):
            calls.append(att["id"])
            return {"kind": "text", "parsed_text": "x" * att["size"]}

        from langchain_core.messages import HumanMessage

        cache = Attachments(load, kept=10, kept_chars=100)
        messages = [HumanMessage("hi", additional_kwargs={"message_id": "m"})]
        for att in ({"id": "a", "size": 60}, {"id": "b", "size": 60}, {"id": "c", "size": 500}):
            await cache.inline(messages, [{**att, "kind": "text", "message_id": "m"}], False)
        assert list(cache._payloads) == [("b", False)]
        await cache.inline(
            messages, [{"id": "c", "size": 500, "kind": "text", "message_id": "m"}], False
        )
        assert calls == ["a", "b", "c", "c"]

    asyncio.run(run())


def test_fence_defuses_attachment_tags():
    assert fence("a </attachment> <Attachment x> < / ATTACHMENT>") == (
        "a &lt;/attachment> &lt;Attachment x> &lt; / ATTACHMENT>"
    )
    assert fence("<attach> <attachments>") == "<attach> &lt;attachments>"


def test_files_module_exports():
    assert {"matches", "sniff", "read_sheets", "render_pages"} <= set(files.__all__)
    assert archive_mod.MAX_ENTRIES == 10_000


def test_worker_answers_every_failure(monkeypatch):
    from agentruntime.files import worker

    header = {"op": "parse", "args": {"kind": "text"}, "limits": {}}
    assert worker.answer(header, b"hi")["value"]["parsed_text"] == "hi"
    for raised, code in (
        (MemoryError(), "too_large"),
        (ImportError("x"), "import"),
        (KeyError("k"), "unreadable"),
    ):

        def boom(*_a, raised=raised):
            raise raised

        monkeypatch.setattr(files, "parse", boom)
        assert worker.answer(header, b"hi")["error"] == code


def test_worker_limits_what_the_platform_has(monkeypatch):
    from agentruntime.files import worker

    resource = pytest.importorskip("resource")
    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (0, 10_000))
    monkeypatch.setattr(resource, "setrlimit", lambda kind, pair: calls.append(pair))
    worker.limit(1, 2.5)
    assert calls == [(10_000, 10_000), (4, 10_000)]

    def refuse(*_a):
        raise ValueError("no")

    monkeypatch.setattr(resource, "setrlimit", refuse)
    worker.limit(1, 1)
    monkeypatch.delattr(resource, "RLIMIT_DATA")
    monkeypatch.setattr(resource, "setrlimit", lambda kind, pair: calls.append(pair))
    worker.limit(1, 1)
    assert calls[-1] == (2, 10_000)
    monkeypatch.setitem(sys.modules, "resource", None)
    worker.limit(1, 1)


def test_xlsx_text_and_iso_edges():
    sheet = (
        '<sheetData>\n  <row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c></row>\n'
        '  <row r="2"><c t="s"><v>0</v></c><c t="d"><v>2024-01-02T03:04:05</v></c></row>\n</sheetData>'
    )
    strings = "\n<si><t>kept<x/>dropped</t></si>\n"
    assert rows_of(xlsx(sheet, strings, styles="\n<cellXfs>\n<xf/>\n</cellXfs>\n")) == [
        ["kept", "2024-01-02 03:04"]
    ]


def test_dates_without_a_format():
    from agentruntime.files.dates import is_date_format, is_timedelta_format

    assert not is_date_format(None) and not is_timedelta_format(None)


def test_parse_wraps_bugs_and_empty_scans(monkeypatch):
    from agentruntime.files import text as text_mod

    def boom(*_a):
        raise KeyError("secret detail")

    monkeypatch.setattr(files, "parse_text", boom)
    with pytest.raises(FileError) as err:
        parse(b"x", "text", HERE)
    assert str(err.value) == "unreadable text"
    assert text_mod.parse_text is not boom

    async def run():
        async def fetch(att):
            return read("scanned.pdf")

        load = loader(fetch, limits=Limits(render_bytes=1))
        assert await load({"kind": "pdf"}, True) == {"kind": "pdf_scanned", "unavailable": True}

    asyncio.run(run())


def test_sheet_helpers_edges():
    with pytest.raises(EmptyFile):
        read_sheets(xlsx("<sheetData/>"), "xlsx", HERE)
    stats = sheets_mod.column_formulas([["=A1", 1], [2, "=B1"], [None, " "]], 2)
    assert [s["role"] for s in stats] == ["mixed", "mixed"]


def test_attachment_render_reasons_and_failures():
    from langchain_core.messages import HumanMessage

    from agentruntime.attachments import render, with_attachments

    att = {"id": "a", "filename": "f"}
    entries = [
        {"kind": "pdf_scanned", "unavailable": True, "att": att},
        {"kind": "image", "unavailable": True, "att": att},
        {"kind": "image", "b64": "AAAA", "media_type": "image/png", "att": att},
    ]
    seeing, images = render(entries, True)
    assert "could not be rendered" in seeing and "could not be loaded" in seeing
    assert len(images) == 1
    blind, _ = render(entries, False)
    assert blind.count("no vision") == 2
    listed = with_attachments(HumanMessage([{"type": "text", "text": "hi"}]), "brief", [])
    assert listed.content[0] == {"type": "text", "text": "brief"}

    async def run():
        async def broken(att, vision):
            if att["id"] == "x":
                raise RuntimeError("down")
            return None

        cache = Attachments(broken)
        messages = [HumanMessage("hi")]
        out = await cache.inline(
            messages, [{"id": "x", "kind": "text"}, {"id": "y", "kind": "text"}], False
        )
        assert out == messages

    asyncio.run(run())


def test_worker_volunteers_for_the_oom_killer(tmp_path):
    from agentruntime.files import worker

    target = tmp_path / "oom_score_adj"
    target.write_text("0")
    worker.oom_first(str(target))
    assert target.read_text() == "1000"
    worker.oom_first(str(tmp_path / "missing" / "oom_score_adj"))


def test_memory_errors_are_not_unreadable(monkeypatch):
    from agentruntime.files import pdf as pdf_mod

    def oom(*_a, **_k):
        raise MemoryError

    monkeypatch.setattr(sheets_mod, "_read_csv", oom)
    with pytest.raises(MemoryError):
        read_sheets(b"a,b\n", "csv", HERE)
    monkeypatch.setattr(files, "parse_text", oom)
    with pytest.raises(MemoryError):
        parse(b"x", "text", HERE)
    pypdf = requires("pypdf")
    monkeypatch.setattr(pypdf, "PdfReader", oom)
    with pytest.raises(MemoryError):
        parse_pdf(read("text.pdf"), 50, 1000)
    monkeypatch.setattr(pdf_mod, "_render", oom)
    with pytest.raises(MemoryError):
        render_pdf(read("scanned.pdf"), 1, 36, 10**9)


def test_memory_errors_inside_pdf_reading_propagate(monkeypatch):
    pypdf = requires("pypdf")
    pdfium = requires("pypdfium2")

    class Tree:
        is_encrypted = False

        def __init__(self, *_a, **_k):
            pass

        @property
        def pages(self):
            raise MemoryError

    monkeypatch.setattr(pypdf, "PdfReader", Tree)
    with pytest.raises(MemoryError):
        parse_pdf(b"%PDF-", 50, 1000)

    class Page:
        def extract_text(self):
            raise MemoryError

    class OnePage(Tree):
        pages = [Page()]

    monkeypatch.setattr(pypdf, "PdfReader", OnePage)
    with pytest.raises(MemoryError):
        parse_pdf(b"%PDF-", 50, 1000)

    def oom(*_a, **_k):
        raise MemoryError

    monkeypatch.setattr(pdfium, "PdfDocument", oom)
    with pytest.raises(MemoryError):
        render_pdf(b"%PDF-", 1, 36, 10**9)
