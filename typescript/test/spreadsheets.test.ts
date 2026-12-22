import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import type { EngineTool } from "../src/host.js";
import {
  checkStatement,
  columnNames,
  formatResult,
  LIST_TABLES_TOOL,
  MAX_QUERY_LIMIT,
  QUERY_TOOL,
  type SheetSource,
  SheetTables,
  showValue,
  SPREADSHEET_GUIDANCE,
  SpreadsheetQueryError,
  spreadsheetModule,
  tableAlias,
} from "../src/spreadsheets.js";

const text = (s: string) => new TextEncoder().encode(s);

function csv(id: string, body: string, title = `${id}.csv`): SheetSource {
  return { id, title, kind: "csv", data: () => text(body) };
}

const SALES = "Region,Units,When,Note\nNorth,3,2026-01-02,ok\nSouth,1,2026-01-03,\nNorth,2,2026-01-04,late\n";

let tables: SheetTables;
beforeEach(() => {
  tables = new SheetTables({ limits: { isolate: false } });
});
afterEach(() => {
  tables.close();
});

async function tools(module: ReturnType<typeof spreadsheetModule>, configurable = {}): Promise<EngineTool[]> {
  return (await module.build({
    configurable,
    store: null,
    sources: new SourceCollector(),
    effort: "fast",
  })) as EngineTool[];
}

describe("what a query may cost", () => {
  beforeEach(async () => {
    await tables.load(csv("n", ["x", ...Array.from({ length: 500 }, (_, i) => String(i))].join("\n")));
  });

  it("refuses a join of every row with every other", () => {
    for (const sql of [
      "SELECT COUNT(*) FROM t_n_1 a, t_n_1 b, t_n_1 c",
      "SELECT x FROM t_n_1 a WHERE (SELECT COUNT(*) FROM t_n_1 b, t_n_1 c WHERE c.x < a.x) > 1",
    ]) {
      expect(() => tables.query(sql)).toThrow("too many combinations of rows");
    }
  });

  it("runs joins on a column and lists read once", () => {
    const counts: [string, number][] = [
      ["SELECT COUNT(*) FROM t_n_1 a JOIN t_n_1 b ON a.x = b.x JOIN t_n_1 c ON b.x = c.x", 500],
      ["SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x < b.x", 124_750],
      ["SELECT COUNT(*) FROM t_n_1 a, t_n_1 b WHERE a.x IN (SELECT x FROM t_n_1 WHERE x < 2)", 1000],
    ];
    for (const [sql, count] of counts) expect(tables.query(sql).rows).toEqual([[count]]);
  });

  it("runs a query apart, with the same rows and errors", async () => {
    for (const sql of [
      "SELECT x, 'é', NULL, 9007199254740993, x'00ff' FROM t_n_1 LIMIT 3",
      "SELECT COUNT(*) FROM t_n_1",
    ]) {
      expect(await tables.queryAsync(sql)).toEqual(tables.query(sql));
    }
    await expect(tables.queryAsync("SELECT nope FROM t_n_1")).rejects.toThrow("no such column: nope");
    await expect(tables.queryAsync("SELECT zeroblob(9000000) FROM t_n_1")).rejects.toThrow("The result is too large");
  });

  it("gives up a slow query without holding up the process", async () => {
    let turns = 0;
    const turning = setInterval(() => turns++, 100);
    const slow = "SELECT SUM(LENGTH(HEX(RANDOMBLOB(300000)))) FROM t_n_1 a, t_n_1 b WHERE a.x < 60";
    await expect(tables.queryAsync(slow)).rejects.toThrow("The query took longer than 10 seconds");
    clearInterval(turning);
    expect(turns).toBeGreaterThan(20);
    expect((await tables.queryAsync("SELECT COUNT(*) FROM t_n_1")).rows).toEqual([[500]]);
  }, 60_000);

  it("limits the size of a result", () => {
    expect(() => tables.query("SELECT zeroblob(9000000) FROM t_n_1")).toThrow("The result is too large");
  });

  it.runIf("limits" in new (process.getBuiltinModule("node:sqlite").DatabaseSync)(":memory:"))(
    "limits the size of a value",
    () => {
      expect(() => tables.query("SELECT length(hex(zeroblob(400000000)))")).toThrow("too big");
    },
  );
});

describe("checkStatement", () => {
  it("keeps one SELECT or WITH statement up to its semicolon", () => {
    expect(checkStatement("  select 1 ;; -- done\n")).toBe("select 1");
    expect(checkStatement("/* c */ WITH x AS (SELECT ';') SELECT * FROM x")).toBe(
      "/* c */ WITH x AS (SELECT ';') SELECT * FROM x",
    );
    expect(checkStatement("SELECT \"a;b\", [c;d], `e;f`, 'it''s;'")).toContain("it''s;");
  });

  it("refuses blank queries, second statements and other statements", () => {
    const refusal = (sql: string) => {
      try {
        checkStatement(sql);
        return null;
      } catch (error) {
        expect(error).toBeInstanceOf(SpreadsheetQueryError);
        return (error as Error).message;
      }
    };
    expect(refusal(" -- only a comment")).toBe("Write a query.");
    expect(refusal("SELECT 1; DROP TABLE x")).toBe("Run one statement at a time.");
    expect(refusal("SELECT 1; /* x */ ;")).toBeNull();
    expect(refusal("'SELECT' 1")).toBe("Only SELECT or WITH queries can be run.");
    expect(refusal("(SELECT 1)")).toBe("Only SELECT or WITH queries can be run.");
    expect(refusal("VACUUM")).toBe("Only SELECT or WITH queries can be run.");
  });
});

describe("names and values", () => {
  it("makes header names distinct as SQLite compares them", () => {
    expect(columnNames(["Total", "total", "TOTAL", "Total (2)", "É", "é"])).toEqual([
      "Total",
      "total (2)",
      "TOTAL (3)",
      "Total (2) (2)",
      "É",
      "é",
    ]);
  });

  it("derives SQL-safe aliases from source ids", () => {
    expect(tableAlias("Q1 Report-ü.xlsx", 2)).toBe("t_q1_report___xlsx_2");
  });

  it("shows numbers like Python", () => {
    expect([1200, 2.5, 1e16, 1e-7, -0, 2n ** 70n, null].map(showValue)).toEqual([
      "1200",
      "2.5",
      "1e+16",
      "1e-07",
      "0",
      "1180591620717411303424",
      "",
    ]);
  });

  it("guides the agent to list first and quote results", () => {
    expect(SPREADSHEET_GUIDANCE).toContain(LIST_TABLES_TOOL);
    expect(SPREADSHEET_GUIDANCE).toContain(QUERY_TOOL);
  });
});

describe("SheetTables", () => {
  it("types columns and answers queries", async () => {
    const [info] = await tables.load(csv("sales", SALES));
    expect(info!.columns.map((c) => [c.name, c.type, c.samples])).toEqual([
      ["Region", "text", ["North", "South"]],
      ["Units", "number", ["3", "1", "2"]],
      ["When", "date", ["2026-01-02", "2026-01-03", "2026-01-04"]],
      ["Note", "text", ["ok", "late"]],
    ]);
    const result = tables.query('SELECT "Region", SUM("Units") AS units FROM t_sales_1 GROUP BY 1 ORDER BY 1');
    expect(result).toEqual({
      columns: ["Region", "units"],
      rows: [
        ["North", 5],
        ["South", 1],
      ],
      truncated: false,
    });
    expect(tables.query('SELECT "Note" FROM t_sales_1 WHERE "Note" IS NULL').rows).toEqual([[null]]);
  });

  it("reads a source's data when it is async", async () => {
    const [info] = await tables.load({ id: "a", title: "A", kind: "csv", data: async () => text("x\n1\n") });
    expect(info!.alias).toBe("t_a_1");
  });

  it("caps the limit and reloads after a query that was cut short", async () => {
    const many = ["n", ...Array.from({ length: 2100 }, (_, i) => String(i))].join("\n");
    await tables.load(csv("many", many));
    const lots = new SheetTables({ limits: { isolate: false, rows: 5000 } });
    try {
      await lots.load(csv("many", many));
      const result = lots.query("SELECT n FROM t_many_1", { limit: 10_000 });
      expect(result.rows).toHaveLength(MAX_QUERY_LIMIT);
      expect(result.truncated).toBe(true);
      await lots.load(csv("many", "n\n1\n"));
      expect(lots.query("SELECT COUNT(*) FROM t_many_1").rows).toEqual([[1]]);
    } finally {
      lots.close();
    }
    expect(tables.tables()[0]).toMatchObject({ rows: 1000, truncated: true });
  });

  it("keeps the tables read-only between loads", async () => {
    await tables.load(csv("sales", SALES));
    expect(() => tables.query("WITH x AS (SELECT 1) INSERT INTO t_sales_1 SELECT 1, 2, 3, 4")).toThrow(
      SpreadsheetQueryError,
    );
    tables.remove("sales");
    expect(tables.tables()).toEqual([]);
    expect(() => tables.query("SELECT * FROM t_sales_1")).toThrow("no such table: t_sales_1. No tables are available.");
  });

  it("formats results with a note when cut", () => {
    expect(formatResult({ columns: ["a"], rows: [], truncated: false }, 5)).toBe("a\n(no rows)");
    expect(formatResult({ columns: ["a"], rows: [["x".repeat(1200)]], truncated: true }, 1)).toBe(
      `a\n${"x".repeat(1000)}…\n(only the first 1 rows are shown; aggregate or narrow the query to see the rest)`,
    );
  });
});

describe("spreadsheetModule", () => {
  it("loads listed sources once, even for concurrent calls", async () => {
    let reads = 0;
    const source: SheetSource = {
      id: "sales",
      title: "Sales",
      kind: "csv",
      data: async () => {
        reads++;
        await new Promise((resolve) => setTimeout(resolve, 5));
        return text(SALES);
      },
    };
    const module = spreadsheetModule(tables, { list: async () => [source] });
    const [list, query] = await tools(module);
    const [listed, queried] = await Promise.all([
      list!.invoke({}),
      query!.invoke({ sql: "SELECT COUNT(*) AS n FROM t_sales_1" }),
    ]);
    expect(reads).toBe(1);
    expect(listed).toContain('t_sales_1: sheet "data" of "Sales", 3 rows');
    expect(queried).toBe("n\n3");
  });

  it("tries a source that failed again on the next call", async () => {
    let fail = true;
    const source: SheetSource = {
      id: "flaky",
      title: "Flaky",
      kind: "csv",
      data: () => {
        if (fail) throw new Error("offline");
        return text("a\n1\n");
      },
    };
    const module = spreadsheetModule(tables, { list: () => [source] });
    const [list] = await tools(module);
    expect(await list!.invoke({})).toBe('"Flaky" could not be read: offline');
    fail = false;
    expect(await list!.invoke({})).toContain("t_flaky_1");
  });

  it("limits a run to its sources, else to all without a list", async () => {
    await tables.load(csv("a", "x\n1\n"));
    await tables.load(csv("b", "y\n2\n"));
    const module = spreadsheetModule(tables, {
      sources: (c) => (c.only as string[] | undefined) ?? null,
      list: () => null,
    });
    const [, all] = await tools(module);
    expect(await all!.invoke({ sql: "SELECT * FROM t_b_1" })).toBe("y\n2");
    const [, onlyA] = await tools(module, { only: ["a"] });
    expect(await onlyA!.invoke({ sql: "SELECT * FROM t_b_1" })).toBe(
      "The query failed: The table t_b_1 isn't available. Tables: t_a_1.",
    );
  });
});
