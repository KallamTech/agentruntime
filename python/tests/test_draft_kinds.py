import io
import sqlite3
import zipfile

import pytest

import agentruntime
from agentruntime.citations import SourceCollector
from agentruntime.code import CodeLimits, CodeResult
from agentruntime.draft_kinds import (
    MAX_CELLS,
    READ_ROWS,
    check_cell,
    column_letters,
    format_spreadsheet,
    parse_cell_ref,
    show_cell,
)
from agentruntime.drafting import (
    RUN_DRAFT,
    DraftEdit,
    DraftError,
    SqliteDraftStore,
    drafting_module,
    export_draft,
)
from agentruntime.host import ToolRequest

BOOK = {
    "sheets": [
        {
            "name": "Q1 & Q2",
            "rows": [
                ["Item", "Amount"],
                ["<Rent>", 1200],
                ["Total", "=SUM(B2:B2)"],
                ["'=literal", True],
                [None, 0.1],
            ],
        }
    ]
}


def test_cells_are_kept_as_values():
    assert check_cell(-0.0) == 0 and isinstance(check_cell(-0.0), int)
    assert isinstance(check_cell(3.0), int)
    assert check_cell(2**60) == float(2**60)
    with pytest.raises(DraftError, match="must be finite"):
        check_cell(float("nan"))
    with pytest.raises(DraftError, match="must be finite"):
        check_cell(10**400)
    with pytest.raises(DraftError, match="A cell holds text"):
        check_cell({})
    with pytest.raises(DraftError, match="limited to 32767"):
        check_cell("x" * 32768)
    with pytest.raises(DraftError, match="A formula is limited to 8192 characters."):
        check_cell("=" + "x" * 8193, True)
    assert check_cell("=x") == "=x"
    assert show_cell(check_cell(2**53 - 1)) == "9007199254740991"
    assert show_cell(check_cell(2**53)) == "9007199254740992.0"
    assert show_cell(1e21) == "1e+21"
    assert show_cell(0.1) == "0.1"


def test_a1_references_reach_excels_last_cell():
    assert parse_cell_ref("xfd1048576") == (1048576, 16384)
    for bad in ("A1048577", "$A$1"):
        with pytest.raises(DraftError, match="is not a cell reference"):
            parse_cell_ref(bad)
    assert column_letters(28) == "AB"


def test_grids_are_limited_to_max_cells():
    store = SqliteDraftStore(":memory:")
    rows = [[1, 2]] * (MAX_CELLS // 2 + 1)
    with pytest.raises(DraftError, match=f"this one would have {MAX_CELLS + 2}"):
        store.create("Big", {"columns": ["A", "B"], "rows": rows}, "a", kind="table")
    book = store.create("Book", {"sheets": [{"name": "S", "rows": []}]}, "a", kind="spreadsheet")
    edit = DraftEdit("set_cells", cells=[{"cell": f"A{MAX_CELLS + 1}", "value": 1}])
    with pytest.raises(DraftError, match=f"this one would have {MAX_CELLS + 1}"):
        store.apply(book.draft, edit, "a")
    store.close()


def test_grids_show_at_most_read_rows():
    rows = [[i] for i in range(READ_ROWS + 3)]
    text = format_spreadsheet({"sheets": [{"name": "S", "rows": rows}, {"name": "E", "rows": []}]})
    assert "(3 more rows not shown)" in text
    assert 'Sheet "E": empty.' in text


def test_a_workbook_keeps_formulas_live_and_drops_the_literal_quote():
    store = SqliteDraftStore(":memory:")
    found = export_draft(store.create("Book", BOOK, "a", kind="spreadsheet"))
    assert found.extension == "xlsx"
    parts = zipfile.ZipFile(io.BytesIO(found.data))
    assert 'fullCalcOnLoad="1"' in parts.read("xl/workbook.xml").decode()
    from openpyxl import load_workbook

    sheet = load_workbook(io.BytesIO(found.data))["Q1 & Q2"]
    assert sheet["B3"].value == "=SUM(B2:B2)"
    assert sheet["A4"].value == "=literal" and sheet["A4"].data_type == "s"
    assert sheet["B4"].value is True
    assert sheet["A2"].value == "<Rent>"
    assert sheet["A5"].value is None
    store.close()


def test_a_drafts_file_made_before_kinds_gets_the_columns(tmp_path):
    path = str(tmp_path / "drafts.db")
    old = sqlite3.connect(path)
    old.executescript("""
        CREATE TABLE kare_drafts (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
            version INTEGER NOT NULL);
        CREATE TABLE kare_draft_versions (id INTEGER PRIMARY KEY AUTOINCREMENT,
            draft INTEGER NOT NULL, version INTEGER NOT NULL, content TEXT NOT NULL,
            description TEXT NOT NULL, by TEXT NOT NULL, at TEXT NOT NULL,
            UNIQUE (draft, version));
        INSERT INTO kare_drafts (title, version) VALUES ('Memo', 1);
        INSERT INTO kare_draft_versions (draft, version, content, description, by, at)
            VALUES (1, 1, '# Memo', '', 'agent', '2026-01-01T00:00:00.000Z');
    """)
    old.close()
    store = SqliteDraftStore(path)
    found = store.get("1")
    assert (found.content, found.kind, found.language) == ("# Memo", "document", None)
    assert store.create("T", {"columns": ["A"]}, "a", kind="table").kind == "table"
    store.close()


async def test_run_draft_uses_the_modules_sandbox_and_limits():
    store = SqliteDraftStore(":memory:")
    store.create("Script", "print(1)", "a", kind="code", language="python")
    runs = []

    class Sandbox:
        async def run(self, language, code, limits, files=None):
            runs.append((language, code, limits.seconds))
            return CodeResult("timeout")

    module = drafting_module(
        store, sandbox=Sandbox(), code_limits=CodeLimits(seconds=3, code_chars=10)
    )
    request = ToolRequest(configurable={}, store=None, sources=SourceCollector(), effort="fast")
    run = next(t for t in module.build(request) if t.name == RUN_DRAFT)
    assert await run.ainvoke({"draft": "1"}) == "[timed out after 3 s and was stopped]"
    assert runs == [("python", "print(1)", 3)]
    store.apply("1", DraftEdit("replace", "print(12345)"), "a")
    assert await run.ainvoke({"draft": "1"}) == "The code is 12 characters; the limit is 10."
    assert agentruntime.export_draft is export_draft
    store.close()
