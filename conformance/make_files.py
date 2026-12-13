"""Writes the files the ``files`` cases read into ``cases/files/``.

    cd python && uv run python ../conformance/make_files.py

The bytes are committed; rerun only to change a fixture (naming it writes only that file), then
re-record the cases.
"""

from __future__ import annotations

import io
import re
import struct
import sys
import zipfile
import zlib
from datetime import date, datetime, time
from pathlib import Path
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

OUT = Path(__file__).parent / "cases" / "files"


def _font(writer: PdfWriter):
    return writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
                NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
            }
        )
    )


def _stream(writer: PdfWriter, data: bytes, extra: dict | None = None):
    stream = DecodedStreamObject()
    stream.set_data(data)
    for key, value in (extra or {}).items():
        stream[NameObject(key)] = value
    return writer._add_object(stream)


def text_pdf(pages: list[list[str]], encrypt: tuple[str, str] | None = None) -> bytes:
    writer = PdfWriter()
    font = _font(writer)
    for lines in pages:
        page = writer.add_blank_page(612, 792)
        ops = ["BT", "/F1 12 Tf", "14 TL", "72 720 Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops += [f"({escaped}) Tj", "T*"]
        ops.append("ET")
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        page[NameObject("/Contents")] = _stream(writer, "\n".join(ops).encode("latin-1"))
    if encrypt:
        writer.encrypt(user_password=encrypt[0], owner_password=encrypt[1], algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def scanned_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    side = 16
    pixels = bytes((x * 16 + y) % 256 for y in range(side) for x in range(side))
    image = _stream(
        writer,
        pixels,
        {
            "/Type": NameObject("/XObject"),
            "/Subtype": NameObject("/Image"),
            "/Width": NumberObject(side),
            "/Height": NumberObject(side),
            "/ColorSpace": NameObject("/DeviceGray"),
            "/BitsPerComponent": NumberObject(8),
        },
    )
    for _ in range(pages):
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/XObject"): DictionaryObject({NameObject("/Im1"): image})}
        )
        page[NameObject("/Contents")] = _stream(writer, b"q 400 0 0 400 100 200 cm /Im1 Do Q")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


W_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
)


def docx(body: str, prolog: str = "") -> bytes:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f"{prolog}<w:document {W_NS}><w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def p(*runs: str) -> str:
    return f'<w:p><w:pPr><w:pStyle w:val="Normal"/></w:pPr>{"".join(runs)}</w:p>'


def r(text: str) -> str:
    return f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


def tc(content: str, props: str = "") -> str:
    return f"<w:tc><w:tcPr>{props}</w:tcPr>{content}</w:tc>"


def tr(*cells: str) -> str:
    return f"<w:tr>{''.join(cells)}</w:tr>"


DOCX_BODY = "".join(
    [
        p(r("Tenancy &amp; Lease")),
        p(
            r("Landlord:"),
            "<w:r><w:tab/></w:r>",
            r("Alice &lt;A&gt;"),
            "<w:r><w:br/></w:r>",
            r("Tenant: Bob"),
        ),
        p(
            r("See "),
            '<w:hyperlink r:id="rId9" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
            r("clause 4"),
            "</w:hyperlink>",
            '<w:ins w:id="1" w:author="x">',
            r(" (added)"),
            "</w:ins>",
            '<w:del w:id="2" w:author="x"><w:r><w:delText>removed</w:delText></w:r></w:del>',
            "<w:r><w:noBreakHyphen/></w:r>",
            r("end"),
        ),
        p(),
        "<w:tbl><w:tblPr/><w:tblGrid><w:gridCol/><w:gridCol/><w:gridCol/></w:tblGrid>",
        tr(tc(p(r("Item"))), tc(p(r("Amount"))), tc(p(r("Note")))),
        tr(
            tc(p(r("Rent")), '<w:vMerge w:val="restart"/>'),
            tc(p(r("1,200")) + p(r("per month"))),
            tc(p()),
        ),
        tr(tc(p(), "<w:vMerge/>"), tc(p(r("Deposit and fees")), '<w:gridSpan w:val="2"/>')),
        tr(
            tc(p(r("Nested"))),
            tc("<w:tbl>" + tr(tc(p(r("a"))), tc(p(r("b")))) + "</w:tbl>" + p(r("after"))),
            tc(p(r("x"))),
        ),
        tr(tc(p()), tc(p()), tc(p())),
        "</w:tbl>",
        "<w:sdt><w:sdtPr/><w:sdtContent>",
        p(r("Inside a content control")),
        "</w:sdtContent></w:sdt>",
        p(
            r("Before box "),
            '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><w:txbxContent>',
            p(r("TEXTBOX")),
            "</w:txbxContent></w:drawing></mc:Choice><mc:Fallback><w:pict>",
            p(r("FALLBACK")),
            "</w:pict></mc:Fallback></mc:AlternateContent></w:r>",
            r("after box"),
        ),
        p(r("  spaced  ")),
        '<w:ins w:id="3" w:author="x">' + p(r("Inserted paragraph")) + "</w:ins>",
        "<w:sectPr/>",
    ]
)


def _with_cached_values(data: bytes, values: dict[str, str]) -> bytes:
    """Gives openpyxl's formula cells (which it writes without a result) the cached value Excel would."""
    src = zipfile.ZipFile(io.BytesIO(data))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
        for item in src.infolist():
            body = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                text = body.decode()
                for ref, value in values.items():
                    text = re.sub(
                        rf'(<c r="{ref}"[^>]*>)(<f>[^<]*</f>)<v\s*/>|(<c r="{ref}"[^>]*>)(<f>[^<]*</f>)<v></v>',
                        lambda m, v=value: (
                            f"{m.group(1) or m.group(3)}{m.group(2) or m.group(4)}<v>{v}</v>"
                        ),
                        text,
                    )
                    if f'<c r="{ref}"' in text and f"<v>{value}</v>" not in text:
                        text = re.sub(
                            rf'(<c r="{ref}"[^>]*>)(<f>[^<]*</f>)(</c>)',
                            lambda m, v=value: f"{m.group(1)}{m.group(2)}<v>{v}</v>{m.group(3)}",
                            text,
                        )
                    if value.startswith("#"):
                        text = text.replace(f'<c r="{ref}"><f>', f'<c r="{ref}" t="e"><f>')
                body = text.encode()
            out.writestr(item, body)
    return buf.getvalue()


def report_xlsx() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Costs"
    ws.append(["ACME Ltd — Cost report", None, None, None, None, None, None, None])
    ws.append([None])
    ws.append(["", "Budget", None, "Actual", None, None, None, None])
    ws.merge_cells("B3:C3")
    ws.merge_cells("D3:E3")
    ws.append(["Item", "Planned", "Share", "Spent", "Share", "Date", "Done", "Total"])
    rows = [
        ["Rent", 1200, 0.256, 1180.5, 0.2512, date(2026, 1, 31), True],
        ["Fees", 0.125, 0.5, 2.675, 1.0, datetime(2026, 2, 1, 14, 30), False],
        ["Big", 1e22, 0.0001234, 1234567.891, -0.333333, datetime(2026, 3, 1), None],
        ["Item", "Planned", "Share", "Spent", "Share", "Date", "Done", "Total"],
        ["Odd", "#DIV/0!", "  spaced   text ", -0.0, 3, time(9, 15), "yes"],
    ]
    for i, row in enumerate(rows, start=5):
        ws.append([*row, f"=B{i}+D{i}"])
        ws.cell(row=i, column=2).number_format = "#,##0.00"
        ws.cell(row=i, column=3).number_format = "0.0%"
        ws.cell(row=i, column=5).number_format = "0%"
    ws["A10"] = CellRichText(TextBlock(InlineFont(b=True), "Rich"), " text")
    ws["B10"] = 7
    ws["H8"] = "Total"
    numbers = wb.create_sheet("Numbers")
    for i in range(1, 6):
        numbers.append([i, i * 1.5, 0, None, 42])
    wb.create_sheet("Empty")
    buf = io.BytesIO()
    wb.save(buf)
    return _with_cached_values(
        buf.getvalue(), {"H5": "2380.5", "H6": "2.8", "H7": "1E+22", "H9": "#VALUE!"}
    )


def big_xlsx() -> bytes:
    wb = Workbook()
    for name, rows in (("First", 15), ("Second", 15)):
        ws = wb.active if name == "First" else wb.create_sheet(name)
        ws.title = name
        ws.append(["Name", "Value"])
        for i in range(rows):
            ws.append([f"{name} {i}", i])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def empty_xlsx() -> bytes:
    buf = io.BytesIO()
    Workbook().save(buf)
    return buf.getvalue()


def ledger_xlsx() -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Month", "Units", "Price", "Revenue", "Paid"])
    rows = [
        ["North", date(2026, 1, 31), 10, 2.5, True],
        ["South", date(2026, 1, 31), 4, 12.25, False],
        ["North", date(2026, 2, 28), 7, 2.5, True],
        ["East", datetime(2026, 2, 28, 9, 30), 1, 1000, None],
    ]
    for i, row in enumerate(rows, start=2):
        ws.append([*row[:4], f"=C{i}*D{i}", row[4]])
    ws.append(["Total", None, "=SUM(C2:C5)", None, "=SUM(E2:E5)", None])
    notes = wb.create_sheet("Notes")
    notes.append(["Name", "name", 'Say "hi"'])
    notes.append(["a", "b", "c"])
    notes.append(["d", "e", 3])
    buf = io.BytesIO()
    wb.save(buf)
    return _with_cached_values(
        buf.getvalue(),
        {"E2": "25", "E3": "49", "E4": "17.5", "E5": "1000", "C6": "22", "E6": "1091.5"},
    )


def png() -> bytes:
    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    rows = b"".join(b"\x00" + bytes([200, 30, 30]) * 2 for _ in range(2))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def raw_xlsx(
    sheets: list[tuple[str, str]],
    strings: list[str] | None = None,
    formats: list[str] | None = None,
    date1904: bool = False,
    names: str = "",
) -> bytes:
    """A minimal xlsx by hand: ``sheets`` of (name, sheetData XML); style i uses ``formats[i - 1]``;
    ``names`` is the workbook's ``definedNames`` XML."""
    rels = [
        f'<Relationship Id="rId{i}" Type="{DOC_REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    ]
    rels.append(f'<Relationship Id="rIdS" Type="{DOC_REL}/styles" Target="styles.xml"/>')
    if strings is not None:
        rels.append(
            f'<Relationship Id="rIdT" Type="{DOC_REL}/sharedStrings" Target="sharedStrings.xml"/>'
        )
    fmts = formats or []
    styles = (
        f'<styleSheet xmlns="{MAIN_NS}"><numFmts count="{len(fmts)}">'
        + "".join(
            f'<numFmt numFmtId="{164 + i}" formatCode="{escape(f, {chr(34): "&quot;"})}"/>'
            for i, f in enumerate(fmts)
        )
        + '</numFmts><cellXfs><xf numFmtId="0"/>'
        + "".join(f'<xf numFmtId="{164 + i}" applyNumberFormat="1"/>' for i in range(len(fmts)))
        + "</cellXfs></styleSheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{DOC_REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><workbookPr date1904="{int(date1904)}"/><sheets>'
            + "".join(
                f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>'
                for i, (n, _) in enumerate(sheets, start=1)
            )
            + "</sheets>"
            + names
            + "</workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(rels)
            + "</Relationships>",
        )
        z.writestr("xl/styles.xml", styles)
        if strings is not None:
            z.writestr(
                "xl/sharedStrings.xml", f'<sst xmlns="{MAIN_NS}">' + "".join(strings) + "</sst>"
            )
        for i, (_, data) in enumerate(sheets, start=1):
            z.writestr(
                f"xl/worksheets/sheet{i}.xml", f'<worksheet xmlns="{MAIN_NS}">{data}</worksheet>'
            )
    return buf.getvalue()


def cells_xlsx() -> bytes:
    """Numbers under date, time and duration formats, a 1904 workbook aside."""
    fmts = [
        "[h]:mm:ss",
        "[h]:mm",
        "0\\h",
        "yyyy-mm-dd",
        "yyyy-mm-dd h:mm",
        "h:mm:ss",
        '"Day" d',
        "[Red]0.00",
    ]
    rows = [
        ("Label", "Value"),
        ("duration", ("1.0833333", 1)),
        ("short duration", ("0.25", 2)),
        ("negative duration", ("-0.5", 1)),
        ("escaped h", ("5", 3)),
        ("serial 30", ("30", 4)),
        ("serial 45", ("45", 4)),
        ("serial 61", ("61", 4)),
        ("date time", ("1.5", 5)),
        ("time only", ("0.6", 6)),
        ("quoted day", ("12", 7)),
        ("colour only", ("3.14159", 8)),
        ("huge date", ("3000000", 4)),
        ("huger date", ("1e12", 4)),
        ("iso date", "d:2026-11-12T08:30:00Z"),
        ("bool", "b:1"),
        ("error", "e:#N/A"),
        ("escaped text", "s:2"),
    ]
    xml = ["<sheetData>"]
    for r, (label, value) in enumerate(rows, start=1):
        cells = [f'<c r="A{r}" t="inlineStr"><is><t>{label}</t></is></c>']
        if isinstance(value, tuple):
            cells.append(f'<c r="B{r}" s="{value[1]}"><v>{value[0]}</v></c>')
        elif value.startswith(("d:", "b:", "e:", "s:")):
            cells.append(f'<c r="B{r}" t="{value[0]}"><v>{value[2:]}</v></c>')
        else:
            cells.append(f'<c r="B{r}" t="inlineStr"><is><t>{value}</t></is></c>')
        xml.append(f'<row r="{r}">{"".join(cells)}</row>')
    xml.append("</sheetData>")
    strings = [
        "<si><t>unused</t></si>",
        "<si><t>unused</t></si>",
        '<si><r><t>Line_x000D_</t></r><r><t xml:space="preserve"> two _x005F_x000D_</t></r><rPh><t>ignored</t></rPh></si>',
    ]
    mac = '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>When</t></is></c></row><row r="2"><c r="A2" s="4"><v>0</v></c></row><row r="3"><c r="A3" s="4"><v>1</v></c></row></sheetData>'
    return raw_xlsx([("Cells", "".join(xml)), ("Windows", mac)], strings, fmts)


def structure_xlsx() -> bytes:
    """A stale dimension, a far cell, an array formula, shared formulas, a dropped helper column, a merge."""
    head = '<dimension ref="A1:B2"/><sheetData>'
    rows = [
        '<row r="1"><c r="A1" t="inlineStr"><is><t>flag</t></is></c><c r="B1" t="inlineStr"><is><t>Name</t></is></c><c r="C1" t="inlineStr"><is><t>Qty</t></is></c><c r="D1" t="inlineStr"><is><t>Total</t></is></c><c r="E1" t="inlineStr"><is><t>Twice</t></is></c></row>',
        '<row r="2"><c r="A2"><v>1</v></c><c r="B2" t="inlineStr"><is><t>Bolt</t></is></c><c r="C2"><v>3</v></c><c r="D2"><f t="shared" ref="D2:D4" si="0">C2*2</f><v>6</v></c><c r="E2"><f t="array" ref="E2:E3">C2:C3*2</f><v>6</v></c></row>',
        '<row r="3"><c r="A3"><v>1</v></c><c r="B3" t="inlineStr"><is><t>Nut</t></is></c><c r="C3"><v>4</v></c><c r="D3"><f t="shared" si="0"/><v>8</v></c><c r="E3"><v>8</v></c></row>',
        '<row r="4"><c r="A4"><v>1</v></c><c r="B4" t="inlineStr"><is><t>Washer</t></is></c><c r="C4"><v>5</v></c><c r="D4"><f t="shared" si="0"/></c><c r="E4" s="0"/></row>',
        '<row r="9"><c r="A9"><v>1</v></c><c r="B9" t="inlineStr"><is><t>Far</t></is></c><c r="XFD9"><v>7</v></c></row>',
    ]
    merged = '<mergeCells count="1"><mergeCell ref="B2:C2"/></mergeCells>'
    return raw_xlsx([("Parts", head + "".join(rows) + "</sheetData>" + merged)])


def far_xlsx() -> bytes:
    return raw_xlsx(
        [
            (
                "Far",
                '<dimension ref="A1:XFD200000"/><sheetData><row r="200000"><c r="XFD200000"><v>1</v></c></row></sheetData>',
            )
        ]
    )


def bad_string_xlsx() -> bytes:
    return raw_xlsx(
        [("S", '<sheetData><row r="1"><c r="A1" t="s"><v>999</v></c></row></sheetData>')],
        ["<si><t>only</t></si>"],
    )


def nested_span_docx(levels: int) -> bytes:
    inner = p(r("0123456789"))
    for _ in range(levels):
        inner = "<w:tbl>" + tr(tc(inner, '<w:gridSpan w:val="64"/>')) + "</w:tbl>"
    return docx(inner)


def deep_docx() -> bytes:
    return docx(
        "<w:p><w:r>"
        + "<w:hyperlink>" * 200
        + "<w:t>deep</w:t>"
        + "</w:hyperlink>" * 200
        + "</w:r></w:p>"
    )


def edge_docx() -> bytes:
    body = "".join(
        [
            p(r("one")),
            p('<w:r><w:br w:type="page"/></w:r>'),
            p(r("two"), '<w:r><w:br w:type="textWrapping"/></w:r>', r("three")),
            "<w:p><w:r><w:t>crlf\r\nand\rcr</w:t></w:r></w:p>",
            "<w:tbl>",
            tr(tc(p(r("x")), '<w:gridSpan w:val=" 3 "/>'), tc(p(r("y")))),
            tr(tc(p(r("x")), '<w:gridSpan w:val="٣"/>'), tc(p(r("y")))),
            tr(tc(p(r("x")), '<w:gridSpan w:val="1_0"/>'), tc(p(r("y")))),
            tr(tc(p(r("x")), f'<w:gridSpan w:val="{"9" * 5000}"/>'), tc(p(r("y")))),
            tr(tc(p(r("x")), '<w:gridSpan w:val="-2"/>'), tc(p(r("y")))),
            "</w:tbl>",
        ]
    )
    return docx(body)


def _docx_xml(xml: bytes, extra: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", xml)
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def bad_docx(body: str) -> bytes:
    return _docx_xml(f"<w:document {W_NS}><w:body>{body}</w:body></w:document>".encode())


def utf16_dtd_docx() -> bytes:
    xml = f'<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE d [<!ENTITY e "EXPANDED">]><w:document {W_NS}><w:body><w:p><w:r><w:t>&e;</w:t></w:r></w:p></w:body></w:document>'
    return _docx_xml(xml.encode("utf-16"))


def duplicate_docx() -> bytes:
    import warnings

    first = f"<w:document {W_NS}><w:body>{p(r('FIRST'))}</w:body></w:document>".encode()
    second = f"<w:document {W_NS}><w:body>{p(r('SECOND'))}</w:body></w:document>".encode()
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("word/document.xml", first)
            z.writestr("word/document.xml", second)
    return buf.getvalue()


def huge_page_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(14400, 14400)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def doc_xml(body: str) -> bytes:
    return f"<w:document {W_NS}><w:body>{body}</w:body></w:document>".encode()


def zipped(parts: list[tuple[str, bytes]], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    import warnings

    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(buf, "w", method) as z:
            for name, data in parts:
                z.writestr(name, data)
    return buf.getvalue()


def _patch(data: bytes, at: int, fmt: str, *values) -> bytes:
    out = bytearray(data)
    struct.pack_into(fmt, out, at, *values)
    return bytes(out)


def _central(data: bytes) -> int:
    return data.rindex(b"PK\x01\x02")


def _end(data: bytes) -> int:
    return data.rindex(b"PK\x05\x06")


def lone_docx() -> bytes:
    return zipped([("word/document.xml", doc_xml(p(r("zip"))))])


def encrypted_docx() -> bytes:
    data = lone_docx()
    data = _patch(data, 6, "<H", 1)
    return _patch(data, _central(data) + 8, "<H", 1)


def zip64_docx() -> bytes:
    data = lone_docx()
    return _patch(data, _end(data) + 8, "<HH", 0xFFFF, 0xFFFF)


def count_lies_docx() -> bytes:
    data = zipped(
        [
            ("word/document.xml", doc_xml(p(r("FIRST")))),
            ("word/document.xml", doc_xml(p(r("SECOND")))),
        ]
    )
    return _patch(data, _end(data) + 8, "<HH", 1, 1)


def local_name_docx() -> bytes:
    data = lone_docx()
    return data[:30] + b"W" + data[31:]


def short_size_docx() -> bytes:
    data = lone_docx()
    at = _central(data) + 24
    (size,) = struct.unpack_from("<I", data, at)
    return _patch(data, at, "<I", size - 1)


def renamed_docx(name: str, utf8: bool = True) -> bytes:
    data = zipped([("x" * len(name.encode()), doc_xml(p(r("renamed"))))])
    raw = name.encode()
    data = data.replace(b"x" * len(raw), raw)
    if utf8:
        data = _patch(data, 6, "<H", 0x800)
        data = _patch(data, _central(data) + 8, "<H", 0x800)
    return data


def xml_docx(xml: str) -> bytes:
    return zipped([("word/document.xml", xml.encode())])


def element_bomb_docx(count: int) -> bytes:
    return xml_docx(f"<w:document {W_NS}><w:body>" + "<x/>" * count + "</w:body></w:document>")


def namespace_flood_docx(prefixes: int, elements: int) -> bytes:
    decls = " ".join(f'xmlns:p{i}="urn:p{i}"' for i in range(prefixes))
    return xml_docx(
        f"<w:document {W_NS} {decls}><w:body>"
        + "<w:p/>" * elements
        + p(r("flood"))
        + "</w:body></w:document>"
    )


def many_paragraphs_docx(count: int) -> bytes:
    return xml_docx(
        f"<w:document {W_NS}><w:body><w:sdt><w:sdtContent>"
        + "<w:p><w:r><w:t>line</w:t></w:r></w:p>" * count
        + "</w:sdtContent></w:sdt></w:body></w:document>"
    )


def book_xlsx(entries: list[tuple[str, str]], targets: dict[str, str], sheet: str) -> bytes:
    rels = "".join(
        f'<Relationship Id="{rid}" Type="{DOC_REL}/worksheet" Target="{target}"/>'
        for rid, target in targets.items()
    )
    return zipped(
        [
            (
                "_rels/.rels",
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{DOC_REL}/officeDocument" Target="/xl/workbook.xml"/></Relationships>'.encode(),
            ),
            (
                "xl/workbook.xml",
                (
                    f'<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>'
                    + "".join(
                        f'<sheet name="{n}" sheetId="{i}" r:id="{rid}"/>'
                        for i, (n, rid) in enumerate(entries, start=1)
                    )
                    + "</sheets></workbook>"
                ).encode(),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>'.encode(),
            ),
            (
                "xl/worksheets/sheet1.xml",
                f'<worksheet xmlns="{MAIN_NS}">{sheet}</worksheet>'.encode(),
            ),
        ]
    )


ONE_CELL = '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Name</t></is></c><c r="B1" t="inlineStr"><is><t>Kind</t></is></c><c r="C1" t="inlineStr"><is><t>Note</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>only</t></is></c><c r="B2"><v>1</v></c></row></sheetData>'


def wide_header_xlsx(width: int, rows: int) -> bytes:
    def col(n: int) -> str:
        out = ""
        while n:
            n, rem = divmod(n - 1, 26)
            out = chr(65 + rem) + out
        return out

    head = "".join(
        f'<c r="{col(i)}1" t="inlineStr"><is><t>H{i}</t></is></c>' for i in range(1, width + 1)
    )
    body = "".join(f'<row r="{n}"><c r="A{n}"><v>{n}</v></c></row>' for n in range(2, rows + 2))
    return raw_xlsx([("Wide", f'<sheetData><row r="1">{head}</row>{body}</sheetData>')])


def cell_xlsx(
    cell: str, formats: list[str] | None = None, strings: list[str] | None = None
) -> bytes:
    sheet = f'<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Head</t></is></c><c r="B1" t="inlineStr"><is><t>Other</t></is></c></row><row r="2">{cell}<c r="B2"><v>7</v></c></row></sheetData>'
    return raw_xlsx([("S", sheet)], strings, formats)


def _c(ref: str, value: str = "", formula: str = "", style: int = 0, kind: str = "") -> str:
    attrs = f' r="{ref}"' + (f' s="{style}"' if style else "") + (f' t="{kind}"' if kind else "")
    if kind == "inlineStr":
        return f"<c{attrs}><is><t>{escape(value)}</t></is></c>"
    body = formula + (f"<v>{escape(value)}</v>" if value else "")
    return f"<c{attrs}>{body}</c>"


def _f(text: str, shared: str = "", master: str = "") -> str:
    if shared and not text:
        return f'<f t="shared" si="{shared}"/>'
    extra = f' t="shared" ref="{master}" si="{shared}"' if shared else ""
    return f"<f{extra}>{escape(text)}</f>"


def _rows(rows: dict[int, list[str]]) -> str:
    return (
        "<sheetData>"
        + "".join(f'<row r="{r}">{"".join(cells)}</row>' for r, cells in sorted(rows.items()))
        + "</sheetData>"
    )


MOVING = "SUM($A3:B3,'Other sheet'!B3,\"B3\",Rates[[#This Row],[B3]],A:B,$A:B,3:4,$3:4,LOG10(B3),Q1_rate)"


def model_xlsx() -> bytes:
    """Shared formulas to move, number formats, a date, text that looks like a formula, an error,
    and defined names of every sort."""
    s = "inlineStr"
    model = {
        1: [_c("A1", "Growth", kind=s), _c("B1", "0.1", style=1)],
        2: [_c("A2", "Base", kind=s), _c("B2", "1000", style=2)],
        3: [
            _c("A3", "Year 1", kind=s),
            _c("B3", "1100", _f("B2*(1+$B$1)", "0", "B3:B5"), 2),
            _c("C3", "0", _f(MOVING, "1", "C3:D4")),
        ],
        4: [_c("B4", "1210", _f("", "0"), 2), _c("D4", "0", _f("", "1"))],
        5: [_c("B5", "1331", _f("", "0"), 2)],
        6: [_c("C6", "#REF!", _f("XFD1+C1048576", "2", "C6:D7"), kind="e")],
        7: [_c("A7", "45000", style=3), _c("D7", "#REF!", _f("", "2"), kind="e")],
        8: [_c("A8", "=not a formula", kind=s), _c("B8", "'quoted", kind=s)],
        9: [_c("A9", "bell_x0001_ring", kind=s), _c("D9", "4", _f("", "9"))],
        10: [
            _c("A10", "#N/A", kind="e"),
            _c("B10", "", '<f t="dataTable" ref="B10:B11" dt2D="0" dtr="0" r1="A1"/>'),
        ],
    }
    other = {2: [_c("B2", "5")], 3: [_c("B3", "7")]}
    names = (
        "<definedNames>"
        '<definedName name="growth">Model!$B$1</definedName>'
        '<definedName name="local_rate" localSheetId="1">\'Other sheet\'!$B$2</definedName>'
        '<definedName name="_xlnm.Print_Area" localSheetId="0">Model!$A$1:$C$5</definedName>'
        '<definedName name="hidden_one" hidden="1">Model!$A$1</definedName>'
        '<definedName name="lost" localSheetId="7">Model!$A$1</definedName>'
        '<definedName name="empty_ref"></definedName>'
        '<definedName name="B4">Model!$A$1</definedName>'
        '<definedName name="Growth">Model!$B$2</definedName>'
        '<definedName name="tax_rate">=0.19</definedName>'
        "</definedNames>"
    )
    return raw_xlsx(
        [("Model", _rows(model)), ("Other sheet", _rows(other))],
        None,
        ["0.0%", "#,##0", "yyyy-mm-dd"],
        names=names,
    )


def budget_xlsx() -> bytes:
    """Section headings in column A, row totals, subtotals and grand totals, and formulas that only
    look like totals."""
    s = "inlineStr"
    budget = {
        1: [_c("A1", "Cost plan 2026", kind=s)],
        3: [
            _c(f"{c}3", t, kind=s)
            for c, t in zip("BCDE", ["Item", "Q1", "Q2", "Total"], strict=True)
        ],
        4: [_c("A4", "Shell  works", kind=s)],
        5: [
            _c("B5", "Walls", kind=s),
            _c("C5", "100", style=1),
            _c("D5", "120", style=1),
            _c("E5", "220", _f("SUM(C5:D5)", "0", "E5:E6"), 2),
        ],
        6: [
            _c("B6", "Roof", kind=s),
            _c("C6", "50", style=1),
            _c("D6", "60", style=1),
            _c("E6", "110", _f("", "0"), 2),
        ],
        7: [
            _c("B7", "Subtotal", kind=s),
            _c("C7", "150", _f("SUM(C5:C6)"), 1),
            _c("D7", "180", _f("SUBTOTAL(9,D5:D6)"), 1),
            _c("E7", "330", _f("sum (E5:E6)"), 2),
        ],
        8: [_c("A8", "Fit-out", kind=s)],
        9: [
            _c("B9", "Floors", kind=s),
            _c("C9", "30"),
            _c("D9", "33", _f("C9*1.1")),
            _c("E9", "63", _f("SUM(C9:D9)"), 2),
        ],
        10: [
            _c("B10", "Paint", kind=s),
            _c("C10", "2", _f("LOG10(100)")),
            _c("D10", "16", _f("AVERAGE(C9:C10)")),
            _c("E10", "SUM(x)", _f('"SUM(x)"'), kind="str"),
        ],
        11: [
            _c("B11", "Subtotal", kind=s),
            _c("C11", "32", _f("SUM(C9:C10)")),
            _c("D11", "33", _f("MAX(D9,D10)")),
            _c("E11", "2", _f("COUNTA(B9:B10)")),
        ],
        12: [
            _c("A12", "Total", kind=s),
            _c("C12", "182", _f("C7+C11")),
            _c("D12", "213", _f("SUM(D7,D11)")),
            _c("E12", "12", _f("SUM(Other!B2:B3)")),
            _c("F12", "5", _f("_xlfn.SUM(A1)")),
        ],
    }
    other = {
        1: [_c("A1", "x", kind="inlineStr")],
        2: [_c("B2", "5")],
        3: [_c("B3", "7")],
    }
    return raw_xlsx(
        [("Budget", _rows(budget)), ("Other", _rows(other))],
        None,
        ["#,##0", "#,##0.00"],
    )


def grid_xlsx() -> bytes:
    big = {
        r: [_c(f"{chr(64 + c)}{r}", str(r * 100 + c)) for c in range(1, 16)] for r in range(1, 31)
    }
    small = {1: [_c("A1", "a", kind="inlineStr"), _c("B1", "1"), _c("C1", "2")]}
    return raw_xlsx([("Big", _rows(big)), ("Small", _rows(small))])


def names_flood_xlsx() -> bytes:
    names = "".join(
        f'<definedName name="n{i}">Sheet!$A${i}</definedName>'
        if i != 5
        else f'<definedName name="n{i}">{"A" * 9000}</definedName>'
        for i in range(1, 1201)
    )
    return raw_xlsx([("Sheet", ONE_CELL)], names=f"<definedNames>{names}</definedNames>")


MAC_SHEET = '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>When</t></is></c></row><row r="2"><c r="A2" s="1"><v>0</v></c></row><row r="3"><c r="A3" s="1"><v>1</v></c></row><row r="4"><c r="A4" s="1"><v>45000.75</v></c></row></sheetData>'


FILES = {
    "text.pdf": lambda: text_pdf(
        [
            ["Lease agreement between Alice and Bob", "Signed in Berlin"],
            ["Rent is 1,200 EUR per month"],
        ]
    ),
    "four_pages.pdf": lambda: text_pdf([[f"Page {i} of four"] for i in range(1, 5)]),
    "scanned.pdf": lambda: scanned_pdf(3),
    "locked.pdf": lambda: text_pdf([["Secret terms"]], encrypt=("open-me", "owner")),
    "owner_only.pdf": lambda: text_pdf([["Owner password only"]], encrypt=("", "owner")),
    "corrupt.pdf": lambda: b"%PDF-1.7\nthis is not really a pdf\n%%EOF\n",
    "lease.docx": lambda: docx(DOCX_BODY),
    "empty.docx": lambda: docx(""),
    "doctype.docx": lambda: docx(p(r("x")), prolog='<!DOCTYPE w:document [<!ENTITY a "aaaa">]>'),
    "not_a_zip.docx": lambda: b"PK\x03\x04 broken",
    "report.xlsx": report_xlsx,
    "big.xlsx": big_xlsx,
    "empty.xlsx": empty_xlsx,
    "corrupt.xlsx": lambda: b"not a workbook",
    "semicolon.csv": lambda: (
        "﻿Name;Amount;Note\r\n"
        'Rent;1.200,00;"monthly; due 1st"\r\n'
        "\r\n"
        'Fees;12,5;"two\r\nlines"\r\n'
        'Tax;;"say ""hi"""\r\n'
    ).encode("utf-8"),
    "tabs.csv": lambda: "a\tb\tc\n1\t2\t3\n4\t5\t6\n".encode(),
    "latin1.csv": lambda: "Straße,Größe\nMünchen,12\n".encode("latin-1"),
    "rows.csv": lambda: "\n".join(["id,name", *[f"{i},row {i}" for i in range(1, 13)]]).encode(),
    "blank.csv": lambda: b"\n \n\t\n",
    "utf16.txt": lambda: "﻿Windows Notepad “Unicode” text\r\nline two".encode("utf-16-le"),
    "long.txt": lambda: ("Emoji \U0001f600 counts as one. " * 8).encode(),
    "nul.txt": lambda: b"  a\x00b\x00c  \n",
    "empty.txt": lambda: b"   \n\t ",
    "pixel.png": png,
    "huge_page.pdf": huge_page_pdf,
    "cells.xlsx": cells_xlsx,
    "structure.xlsx": structure_xlsx,
    "mac.xlsx": lambda: raw_xlsx([("Mac", MAC_SHEET)], None, ["yyyy-mm-dd"], date1904=True),
    "far.xlsx": far_xlsx,
    "bad_string.xlsx": bad_string_xlsx,
    "nested_span.docx": lambda: nested_span_docx(4),
    "deep.docx": deep_docx,
    "edges.docx": edge_docx,
    "control_char.docx": lambda: bad_docx(p(r("a\x01b"))),
    "nul_ref.docx": lambda: bad_docx(p(r("a&#0;b"))),
    "surrogate_ref.docx": lambda: bad_docx(p(r("a&#xD800;b"))),
    "utf16_dtd.docx": utf16_dtd_docx,
    "duplicate.docx": duplicate_docx,
    "bzip2.docx": lambda: zipped([("word/document.xml", doc_xml(p(r("bz"))))], zipfile.ZIP_BZIP2),
    "encrypted_part.docx": encrypted_docx,
    "zip64_end.docx": zip64_docx,
    "count_lies.docx": count_lies_docx,
    "prepended.docx": lambda: b"MZ" + b"\x00" * 30 + lone_docx(),
    "local_name.docx": local_name_docx,
    "short_size.docx": short_size_docx,
    "bom_name.docx": lambda: renamed_docx("﻿word/document.xml"),
    "slash_name.docx": lambda: renamed_docx("/word/document.xml", utf8=False),
    "cp437_name.docx": lambda: renamed_docx("word/document.xml\x82", utf8=False),
    "dup_attr.docx": lambda: xml_docx(
        f'<w:document {W_NS}><w:body><w:p a="1" a="2"/></w:body></w:document>'
    ),
    "decl_mid.docx": lambda: xml_docx(
        f'<!-- c --><?xml version="1.0"?><w:document {W_NS}><w:body/></w:document>'
    ),
    "cdata_end.docx": lambda: xml_docx(
        f"<w:document {W_NS}><w:body><w:p><w:r><w:t>a]]>b</w:t></w:r></w:p></w:body></w:document>"
    ),
    "comment_dashes.docx": lambda: xml_docx(
        f"<w:document {W_NS}><!-- a -- b --><w:body/></w:document>"
    ),
    "empty_prefix.docx": lambda: xml_docx(f'<w:document {W_NS}><w:body xmlns:x=""/></w:document>'),
    "bad_name.docx": lambda: xml_docx(f"<w:document {W_NS}><w:body><a×b/></w:body></w:document>"),
    "latin1_decl.docx": lambda: xml_docx(
        f'<?xml version="1.0" encoding="ISO-8859-1"?><w:document {W_NS}><w:body>{p(r("café"))}</w:body></w:document>'
    ),
    "deep_ignored.docx": lambda: xml_docx(
        f"<w:document {W_NS}>" + "<a>" * 300 + "</a>" * 300 + "<w:body/></w:document>"
    ),
    "element_bomb.docx": lambda: element_bomb_docx(5_000_001),
    "namespace_flood.docx": lambda: namespace_flood_docx(4000, 40000),
    "many_paragraphs.docx": lambda: many_paragraphs_docx(200_000),
    "long_format.xlsx": lambda: cell_xlsx(
        '<c r="A2" s="1"><v>45000</v></c>', ["yyyy-mm-dd" + " " * 250]
    ),
    "bracket_format.xlsx": lambda: cell_xlsx(
        '<c r="A2" s="1"><v>45000.5</v></c>', ["[" * 200 + "0.00"]
    ),
    "digits.xlsx": lambda: cell_xlsx('<c r="A2"><v>' + "1" * 150 + "</v></c>"),
    "escapes.xlsx": lambda: cell_xlsx(
        '<c r="A2" t="s"><v>0</v></c>', strings=["<si><t>a_x0000_b_xD800_c_xD83D__xDE00_d</t></si>"]
    ),
    "long_string.xlsx": lambda: cell_xlsx(
        '<c r="A2" t="s"><v>0</v></c>', strings=["<si><t>" + "ab" * 20000 + "</t></si>"]
    ),
    "nested_cell.xlsx": lambda: cell_xlsx('<c r="A2"><c r="A3"><v>1</v></c></c>'),
    "wide_header.xlsx": lambda: wide_header_xlsx(100, 20),
    "sheet_fanout.xlsx": lambda: book_xlsx(
        [(f"S{i}", "rId1") for i in range(300)], {"rId1": "worksheets/sheet1.xml"}, ONE_CELL
    ),
    "same_target.xlsx": lambda: book_xlsx(
        [("A", "rId1"), ("B", "rId2"), ("C", "rId1")],
        {"rId1": "worksheets/sheet1.xml", "rId2": "/xl/worksheets/sheet1.xml"},
        ONE_CELL,
    ),
    "escaping_target.xlsx": lambda: book_xlsx(
        [("Out", "rId1")], {"rId1": "../../../xl/worksheets/sheet1.xml"}, ONE_CELL
    ),
    "spaces.txt": lambda: ("a" + " " * 100_000 + "x").encode(),
    "spaces.csv": lambda: ("h1,h2\na" + " " * 100_000 + "x,2\n").encode(),
    "fake.png": lambda: b"%PDF-1.7 not an image",
    "casefold.csv": lambda: "Straße,Bx,Cx\nA,B,C\nSTRA\u1e9eE,Bx,Cx\nD,E,F\n".encode(),
    "ledger.xlsx": ledger_xlsx,
    "model.xlsx": model_xlsx,
    "budget.xlsx": budget_xlsx,
    "grid.xlsx": grid_xlsx,
    "names_flood.xlsx": names_flood_xlsx,
    "ledger.csv": lambda: (
        "Account,Amount,Booked,Memo\n"
        'Rent,"1,200.50",2026-01-31,monthly\n'
        "Fees,12,2026-02-01 14:30,\n"
        'Tax,-3.5,soon,"say ""hi"""\n'
        "Misc,,2026-03-01,n/a\n"
    ).encode(),
}


def main(names: list[str]) -> None:
    """Writes the named files, or all of them."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in FILES.items():
        if names and name not in names:
            continue
        (OUT / name).write_bytes(make())
        print(f"wrote {name}")


if __name__ == "__main__":
    main(sys.argv[1:])
