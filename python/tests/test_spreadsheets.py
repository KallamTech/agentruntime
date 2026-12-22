import asyncio

import pytest

from agentruntime.citations import SourceCollector
from agentruntime.files import Limits
from agentruntime.host import ToolRequest
from agentruntime.spreadsheets import (
    LIST_TABLES_TOOL,
    MAX_QUERY_LIMIT,
    QUERY_TOOL,
    SPREADSHEET_GUIDANCE,
    QueryResult,
    SheetSource,
    SheetTables,
    SpreadsheetQueryError,
    check_statement,
    column_names,
    format_result,
    show_value,
    spreadsheet_module,
    table_alias,
)

SALES = (
    "Region,Units,When,Note\nNorth,3,2026-01-02,ok\nSouth,1,2026-01-03,\nNorth,2,2026-01-04,late\n"
)


def _csv(source_id: str, body: str, title: str | None = None) -> SheetSource:
    return SheetSource(source_id, title or f"{source_id}.csv", "csv", lambda: body.encode())


@pytest.fixture
def tables():
    found = SheetTables(Limits(isolate=False))
    yield found
    found.close()


def _tools(module, configurable=None):
    request = ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="fast"
    )
    return module.build(request)


def _refusal(sql: str) -> str | None:
    try:
        check_statement(sql)
    except SpreadsheetQueryError as err:
        return str(err)
    return None


def test_check_statement_keeps_one_select_or_with():
    assert check_statement("  select 1 ;; -- done\n") == "select 1"
    sql = "/* c */ WITH x AS (SELECT ';') SELECT * FROM x"
    assert check_statement(sql) == sql
    assert "it''s;" in check_statement("SELECT \"a;b\", [c;d], `e;f`, 'it''s;'")


def test_check_statement_refusals():
    assert _refusal(" -- only a comment") == "Write a query."
    assert _refusal("SELECT 1; DROP TABLE x") == "Run one statement at a time."
    assert _refusal("SELECT 1; /* x */ ;") is None
    assert _refusal("'SELECT' 1") == "Only SELECT or WITH queries can be run."
    assert _refusal("(SELECT 1)") == "Only SELECT or WITH queries can be run."
    assert _refusal("VACUUM") == "Only SELECT or WITH queries can be run."


def test_names_and_values():
    assert column_names(["Total", "total", "TOTAL", "Total (2)", "É", "é"]) == [
        "Total",
        "total (2)",
        "TOTAL (3)",
        "Total (2) (2)",
        "É",
        "é",
    ]
    assert table_alias("Q1 Report-ü.xlsx", 2) == "t_q1_report___xlsx_2"
    assert [show_value(v) for v in (1200.0, 2.5, 1e16, 1e-7, -0.0, 2**70, None, True)] == [
        "1200",
        "2.5",
        "1e+16",
        "1e-07",
        "0",
        "1180591620717411303424",
        "",
        "1",
    ]
    assert LIST_TABLES_TOOL in SPREADSHEET_GUIDANCE and QUERY_TOOL in SPREADSHEET_GUIDANCE


async def test_types_columns_and_answers_queries(tables):
    [info] = await tables.load(_csv("sales", SALES))
    assert [(c.name, c.type, c.samples) for c in info.columns] == [
        ("Region", "text", ["North", "South"]),
        ("Units", "number", ["3", "1", "2"]),
        ("When", "date", ["2026-01-02", "2026-01-03", "2026-01-04"]),
        ("Note", "text", ["ok", "late"]),
    ]
    result = tables.query(
        'SELECT "Region", SUM("Units") AS units FROM t_sales_1 GROUP BY 1 ORDER BY 1'
    )
    assert result == QueryResult(["Region", "units"], [["North", 5.0], ["South", 1.0]], False)
    assert tables.query('SELECT "Note" FROM t_sales_1 WHERE "Note" IS NULL').rows == [[None]]


async def test_async_data(tables):
    async def data():
        return b"x\n1\n"

    [info] = await tables.load(SheetSource("a", "A", "csv", data))
    assert info.alias == "t_a_1"


async def test_caps_and_reload_after_cut_query(tables):
    many = "\n".join(["n", *(str(i) for i in range(2100))])
    await tables.load(_csv("many", many))
    lots = SheetTables(Limits(isolate=False, rows=5000))
    try:
        await lots.load(_csv("many", many))
        result = lots.query("SELECT n FROM t_many_1", limit=10_000)
        assert len(result.rows) == MAX_QUERY_LIMIT and result.truncated
        await lots.load(_csv("many", "n\n1\n"))
        assert lots.query("SELECT COUNT(*) FROM t_many_1").rows == [[1]]
    finally:
        lots.close()
    assert (tables.tables()[0].rows, tables.tables()[0].truncated) == (1000, True)


CROSS = "SELECT COUNT(*) FROM t_n_1 a, t_n_1 b, t_n_1 c"


async def _numbers(tables, rows=500):
    await tables.load(_csv("n", "\n".join(["x", *map(str, range(rows))])))


async def test_a_join_of_every_row_with_every_other_is_refused(tables):
    await _numbers(tables)
    for sql in (
        CROSS,
        "SELECT x FROM t_n_1 a WHERE (SELECT COUNT(*) FROM t_n_1 b, t_n_1 c WHERE c.x < a.x) > 1",
    ):
        with pytest.raises(SpreadsheetQueryError, match="too many combinations of rows"):
            tables.query(sql)


async def test_joins_on_a_column_and_lists_read_once_are_run(tables):
    await _numbers(tables)
    for sql, count in (
        ("SELECT COUNT(*) FROM t_n_1 a JOIN t_n_1 b ON a.x = b.x JOIN t_n_1 c ON b.x = c.x", 500),
        ("SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x < b.x", 124_750),
        (
            "SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x IN (SELECT x FROM t_n_1 WHERE x < 2)",
            1000,
        ),
    ):
        assert tables.query(sql).rows == [[count]]


async def test_a_query_stops_after_its_time(tables, monkeypatch):
    from agentruntime import spreadsheets

    await _numbers(tables)
    monkeypatch.setattr(spreadsheets, "QUERY_SECONDS", 0)
    with pytest.raises(SpreadsheetQueryError, match="took longer than 0 seconds"):
        tables.query("SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x < b.x")
    monkeypatch.undo()
    assert tables.query("SELECT COUNT(*) FROM t_n_1").rows == [[500]]


async def test_the_event_loop_runs_while_a_query_does(tables):
    await _numbers(tables)
    query = _tools(spreadsheet_module(tables))[1]
    running = asyncio.create_task(
        query.ainvoke({"sql": "SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x < b.x"})
    )
    turns = 0
    while not running.done():
        turns += 1
        await asyncio.sleep(0)
    assert "124750" in await running
    assert turns > 10


async def test_values_and_results_have_a_size_limit(tables):
    await _numbers(tables)
    with pytest.raises(SpreadsheetQueryError, match="too big"):
        tables.query("SELECT length(hex(zeroblob(400000000)))")
    with pytest.raises(SpreadsheetQueryError, match="The result is too large"):
        tables.query("SELECT zeroblob(9000000) FROM t_n_1")


async def test_read_only_between_loads(tables):
    await tables.load(_csv("sales", SALES))
    with pytest.raises(SpreadsheetQueryError):
        tables.query("WITH x AS (SELECT 1) INSERT INTO t_sales_1 SELECT 1, 2, 3, 4")
    tables.remove("sales")
    assert tables.tables() == []
    with pytest.raises(SpreadsheetQueryError, match="No tables are available"):
        tables.query("SELECT * FROM t_sales_1")


async def test_double_quotes_are_never_strings(tables):
    await tables.load(_csv("sales", SALES))
    with pytest.raises(SpreadsheetQueryError, match="no such column: Regoin"):
        tables.query('SELECT "Regoin" FROM t_sales_1')
    found = tables.query('SELECT "Region" FROM t_sales_1 WHERE "Region" = \'Region\'')
    assert found.rows == []


def test_format_result():
    assert format_result(QueryResult(["a"], [], False), 5) == "a\n(no rows)"
    assert format_result(QueryResult(["a"], [["x" * 1200]], True), 1) == (
        "a\n" + "x" * 1000 + "…\n(only the first 1 rows are shown; aggregate or narrow the query "
        "to see the rest)"
    )


async def test_module_loads_listed_sources_once(tables):
    reads = 0

    async def data():
        nonlocal reads
        reads += 1
        await asyncio.sleep(0.005)
        return SALES.encode()

    source = SheetSource("sales", "Sales", "csv", data)

    async def listed(configurable):
        return [source]

    list_tool, query_tool, _ = _tools(spreadsheet_module(tables, list=listed))
    shown, queried = await asyncio.gather(
        list_tool.ainvoke({}), query_tool.ainvoke({"sql": "SELECT COUNT(*) AS n FROM t_sales_1"})
    )
    assert reads == 1
    assert 't_sales_1: sheet "data" of "Sales", 3 rows' in shown
    assert queried == "n\n3"


async def test_module_retries_a_failed_source(tables):
    fail = True

    def data():
        if fail:
            raise RuntimeError("offline")
        return b"a\n1\n"

    source = SheetSource("flaky", "Flaky", "csv", data)
    [list_tool, _, _] = _tools(spreadsheet_module(tables, list=lambda c: [source]))
    assert await list_tool.ainvoke({}) == '"Flaky" could not be read: offline'
    fail = False
    assert "t_flaky_1" in await list_tool.ainvoke({})


async def test_module_limits_a_run_to_its_sources(tables):
    await tables.load(_csv("a", "x\n1\n"))
    await tables.load(_csv("b", "y\n2\n"))
    module = spreadsheet_module(tables, sources=lambda c: c.get("only"), list=lambda c: None)
    [_, query_all, _] = _tools(module)
    assert await query_all.ainvoke({"sql": "SELECT * FROM t_b_1"}) == "y\n2"
    [_, query_a, _] = _tools(module, {"only": ["a"]})
    assert await query_a.ainvoke({"sql": "SELECT * FROM t_b_1"}) == (
        "The query failed: The table t_b_1 isn't available. Tables: t_a_1."
    )
