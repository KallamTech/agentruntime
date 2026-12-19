"""Cell-level reading of workbooks, read_spreadsheet, and a spreadsheet draft's look (§23, §34, §36)."""

import io
import math
import zipfile
from datetime import datetime, time, timedelta
from pathlib import Path

import pytest

from agentruntime.citations import SourceCollector
from agentruntime.draft_kinds import (
    DraftError,
    apply_grid_edit,
    check_spreadsheet,
    workbook_content,
)
from agentruntime.drafting import SqliteDraftStore, drafting_module
from agentruntime.files import Cell, CellSheet, DefinedName, FileError, Limits, Workbook, read_cells
from agentruntime.files import cells as cells_module
from agentruntime.files.formulas import cell_references, is_aggregate, move_formula
from agentruntime.files.isolate import decode_workbook
from agentruntime.host import ToolRequest
from agentruntime.spreadsheets import (
    MAX_NAMES_SHOWN,
    MAX_SECTIONS,
    MAX_TOTALS,
    SHEET_CELLS,
    SheetSource,
    SheetTables,
    cell_text,
    format_workbook,
    sheet_totals,
    spreadsheet_module,
)

FILES = Path(__file__).resolve().parents[2] / "conformance" / "cases" / "files"
MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
LOCAL = Limits(isolate=False)


def book(names: str, sheet: str = '<sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData>'):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets><sheet name="S" sheetId="1" r:id="rId1"/>'
            f"</sheets>{names}</workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{MAIN}">{sheet}</worksheet>')
    return buf.getvalue()


def tools(module, configurable=None):
    request = ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="fast"
    )
    return {t.name: t for t in module.build(request)}


def test_moving_leaves_what_isnt_a_reference():
    assert move_formula('="B2', 1, 1) == '="B2'
    assert move_formula("=A1+[x[y]", 1, 1) == "=B2+[x[y]"
    assert move_formula("=B2:C3", -1, -2) == "=#REF!:A2"
    assert cell_references("=SUM(B2:B9)+'x'!C3") == [(2, 2), (9, 2), (3, 3)]
    assert is_aggregate("=Sum(B2)") and not is_aggregate("='SUM(B2)'!A1")


def test_names_past_the_rules_are_left_out():
    long = "n" * 256
    names = (
        "<definedNames>"
        '<definedName name="ok">S!$A$1</definedName>'
        '<definedName name="bad_local" localSheetId="x">S!$A$1</definedName>'
        '<definedName name="shown" hidden="true">S!$A$1</definedName>'
        f'<definedName name="{long}">S!$A$1</definedName>'
        '<definedName name="nested">S!<x>$B$2</x>$A$1</definedName>'
        "</definedNames>"
        '<definedNames><definedName name="second">S!$A$1</definedName></definedNames>'
    )
    found = read_cells(book(names), LOCAL)
    assert found.names == [DefinedName("ok", "S!$A$1"), DefinedName("nested", "S!$A$1")]


def test_reading_cells_here_checks_size_and_wraps_failures(monkeypatch):
    with pytest.raises(FileError, match="too large"):
        read_cells(b"x" * 10, Limits(isolate=False, max_bytes=5))

    def broken(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(cells_module, "read_book", broken)
    with pytest.raises(FileError, match="unreadable xlsx"):
        read_cells(book(""), LOCAL)


@pytest.mark.parametrize(
    "found",
    [
        [],
        {"sheets": [], "names": [], "more": 1},
        {"sheets": [{"name": "S"}], "names": []},
        {"sheets": [{"name": "S", "index": 1, "cells": [["A1"]]}], "names": []},
        {"sheets": [], "names": [["n", "r"]]},
    ],
)
def test_an_odd_workbook_from_the_worker_is_refused(found):
    with pytest.raises(FileError, match="unknown workbook"):
        decode_workbook(found)


def test_a_workbook_from_the_worker_reads_back():
    found = decode_workbook(
        {
            "sheets": [
                {"name": "S", "index": 1, "cells": [["A1", ["time", "09:15:00"], None, "h:mm"]]}
            ],
            "names": [["n", "S!$A$1", "S"]],
        }
    )
    assert found.sheets[0].cells[0].value == time(9, 15)
    assert found.names == [DefinedName("n", "S!$A$1", "S")]


def test_cell_text():
    assert [cell_text(v) for v in (None, True, False, 2.0, 0.5, "=x", "'y", "a\r\nb\x01c")] == [
        "",
        "TRUE",
        "FALSE",
        "2",
        "0.5",
        "'=x",
        "''y",
        "a b c",
    ]
    assert cell_text(timedelta(hours=26)) == "26:00:00"
    assert cell_text(datetime(2026, 1, 2, 3, 4)) == "2026-01-02 03:04"


def test_a_long_workbook_is_cut_everywhere():
    totals = [Cell(f"B{r}", r, f"=SUM(A{r}:A{r + 1})") for r in range(1, MAX_TOTALS + 3)]
    heads = []
    for n in range(MAX_SECTIONS + 2):
        row = 10_000 + n * 4
        heads += [Cell(f"A{row}", f"Part {n}"), Cell(f"B{row + 1}", 1)]
    names = [DefinedName(f"n{i}", "S!$A$1") for i in range(MAX_NAMES_SHOWN + 1)]
    shown = format_workbook(
        "Big", Workbook([CellSheet("S", 1, totals + heads), CellSheet("E", 2)], names)
    )
    assert "(2 more totals)" in shown
    assert f"| ({2} more)" in shown
    assert "(1 more names)" in shown
    assert 'Sheet "E": no cells.' in shown
    assert sheet_totals([]) == []


def test_a_sheet_in_full_is_capped():
    cells = [Cell(f"A{r}", r) for r in range(1, SHEET_CELLS + 3)]
    sheet = CellSheet("S", 1, cells)
    with_table = format_workbook("W", Workbook([sheet], []), sheet, {1: "t_w_1"})
    without = format_workbook("W", Workbook([sheet], []), sheet)
    assert with_table.endswith("(2 cells not shown; query t_w_1 for the rest)")
    assert without.endswith("(2 cells not shown)")


async def test_read_spreadsheet_reads_the_file_again_each_time():
    data = [(FILES / "ledger.xlsx").read_bytes()]

    async def bytes_now():
        return data[0]

    tables = SheetTables()
    await tables.load(SheetSource("led", "Ledger", "xlsx", bytes_now))
    read = tools(spreadsheet_module(tables))["read_spreadsheet"]
    assert (await read.ainvoke({"source": "led"})).startswith('"Ledger": 2 sheets.')
    data[0] = b"not a workbook"
    answer = await read.ainvoke({"source": "led"})
    assert answer.startswith('"Ledger" could not be read: unreadable xlsx')
    tables.remove("led")
    assert tables.sources() == []


def sheet(**look):
    return [{"name": "S", "rows": [[1]], **look}]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"formats": "B2"}, 'The formats of sheet "S" are a list.'),
        ({"widths": ["B"]}, 'The widths of sheet "S" map columns, such as B, to widths.'),
        ({"names": "n"}, "names is a list of {name, ref}."),
        ({"names": ["n"]}, "A name is {name, ref}."),
    ],
)
def test_a_format_edit_checks_its_parts(edit, message):
    content = check_spreadsheet(sheet())
    with pytest.raises(DraftError, match=message.replace("{", r"\{").replace("}", r"\}")):
        apply_grid_edit("spreadsheet", content, {"operation": "format", **edit})


def test_removing_a_name_that_isnt_there_changes_nothing():
    content = check_spreadsheet(sheet(), [{"name": "a", "ref": "S!$A$1"}])
    done = apply_grid_edit(
        "spreadsheet", content, {"operation": "format", "names": [{"name": "b", "ref": " "}]}
    )
    assert done["names"] == [{"name": "a", "ref": "S!$A$1"}]


def test_a_workbook_becomes_spreadsheet_content():
    cells = [
        Cell("A1", math.inf),
        Cell("A2", datetime(2026, 1, 2)),
        Cell("B1", 1, None, "0.0"),
        Cell("B2", 2, None, "0.00"),
        Cell("B4", 4, None, "0.00"),
        Cell("C1", 1, None, "0%"),
        Cell("C2", 2),
        Cell("C3", 3, None, "0%"),
    ]
    content = workbook_content(Workbook([CellSheet("S", 1, cells)], []))
    assert content["sheets"][0]["rows"] == [
        ["#NUM!", 1, 1],
        ["2026-01-02", 2, 2],
        [None, None, 3],
        [None, 4],
    ]
    assert [f["cells"] for f in content["sheets"][0]["formats"]] == ["B1", "B2", "B4", "C1", "C3"]


async def test_workbooks_and_their_bytes_may_be_awaited():
    async def data():
        return (FILES / "ledger.xlsx").read_bytes()

    async def listed(configurable):
        return [SheetSource("led", "Ledger", "xlsx", data)]

    store = SqliteDraftStore(":memory:")
    write = tools(drafting_module(store, workbooks=listed))["write_draft"]
    assert await write.ainvoke({"title": "L", "from_file": "led"}) == (
        "Draft 1 created: L (version 1)."
    )
    assert store.get("1").description == 'From "Ledger"'
