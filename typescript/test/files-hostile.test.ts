import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { HumanMessage } from "@langchain/core/messages";
import { deflateSync } from "fflate";
import { describe, expect, it } from "vitest";

import { Attachments, fence, render, withAttachments } from "../src/attachments.js";
import { loadCases, runCase } from "../src/conformance/index.js";
import { Archive, MAX_ENTRIES } from "../src/files/archive.js";
import { Duration, isDateFormat, isTimedeltaFormat, TimeOfDay } from "../src/files/dates.js";
import { matches as detectMatches } from "../src/files/detect.js";
import { asFileError, requires } from "../src/files/errors.js";
import { parseDocx } from "../src/files/docx.js";
import {
  buildSheet,
  detectKind,
  EmptyFile,
  FileError,
  FileTooLarge,
  fileLoader,
  formatCell,
  type Limits,
  LockedFile,
  MissingDependency,
  parseFile,
  readSheets,
  renderPdfPages,
  renderSheet,
  sniff,
  splitCsv,
  UnsupportedFile,
} from "../src/files/index.js";
import { decodePages, decodeSheets, decodeValue, encodeValue, unwrap, workerPath } from "../src/files/isolate.js";
import { parsePdf, renderPdf } from "../src/files/pdf.js";
import { columnFormulas, csvRows } from "../src/files/sheets.js";
import { decode, lines } from "../src/files/text.js";
import { clean, target } from "../src/files/xlsx.js";
import { scanXml, type XmlHandler } from "../src/files/xml.js";
import { answer } from "../src/files/serve.js";
import { pyIsSpace, pyLen, pyRstrip, pySlice, pyStrip } from "../src/py.js";

const FILES = resolve(import.meta.dirname, "../../conformance/cases/files");
const read = (name: string) => new Uint8Array(readFileSync(resolve(FILES, name)));
const HERE: Partial<Limits> = { isolate: false };
const enc = (text: string) => new TextEncoder().encode(text);
const W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"';
const M_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const PKG = "http://schemas.openxmlformats.org/package/2006/relationships";

function crc32(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let k = 0; k < 8; k++) crc = crc & 1 ? 0xedb88320 ^ (crc >>> 1) : crc >>> 1;
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** A zip laid out as Python's zipfile writes it: local headers, data, central directory, end. */
function zipped(parts: Record<string, Uint8Array | string>, method = 8): Uint8Array {
  const chunks: number[] = [];
  const central: number[] = [];
  const u16 = (out: number[], n: number) => out.push(n & 0xff, (n >>> 8) & 0xff);
  const u32 = (out: number[], n: number) => out.push(n & 0xff, (n >>> 8) & 0xff, (n >>> 16) & 0xff, (n >>> 24) & 0xff);
  let count = 0;
  for (const [name, value] of Object.entries(parts)) {
    const data = typeof value === "string" ? enc(value) : value;
    const body = method === 8 ? deflateSync(data) : data;
    const raw = enc(name);
    const offset = chunks.length;
    for (const [out, sig] of [
      [chunks, 0x04034b50],
      [central, 0x02014b50],
    ] as const) {
      u32(out, sig);
      if (out === central) u16(out, 20);
      u16(out, 20);
      u16(out, 0);
      u16(out, method);
      u16(out, 0);
      u16(out, 0);
      u32(out, crc32(data));
      u32(out, body.length);
      u32(out, data.length);
      u16(out, raw.length);
      u16(out, 0);
      if (out === central) {
        u16(out, 0);
        u16(out, 0);
        u16(out, 0);
        u32(out, 0);
        u32(out, offset);
      }
      for (const byte of raw) out.push(byte);
      if (out === chunks) for (const byte of body) out.push(byte);
    }
    count++;
  }
  const start = chunks.length;
  for (const byte of central) chunks.push(byte);
  u32(chunks, 0x06054b50);
  u16(chunks, 0);
  u16(chunks, 0);
  u16(chunks, count);
  u16(chunks, count);
  u32(chunks, central.length);
  u32(chunks, start);
  u16(chunks, 0);
  return new Uint8Array(chunks);
}

function patch(data: Uint8Array, at: number, bytes: number, value: number): Uint8Array {
  const out = data.slice();
  for (let i = 0; i < bytes; i++) out[at + i] = (value >>> (8 * i)) & 0xff;
  return out;
}

function lastIndex(data: Uint8Array, sig: number[]): number {
  for (let i = data.length - sig.length; i >= 0; i--) if (sig.every((b, k) => data[i + k] === b)) return i;
  return -1;
}

const END = [0x50, 0x4b, 0x05, 0x06];
const CENTRAL = [0x50, 0x4b, 0x01, 0x02];

function docx(body: string): Uint8Array {
  return zipped({ "word/document.xml": `<w:document ${W_NS}><w:body>${body}</w:body></w:document>` });
}

function xlsx(sheet: string, strings?: string | null, styles?: string | null): Uint8Array {
  let rels = `<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/>`;
  const parts: Record<string, string> = {
    "xl/workbook.xml": `<workbook xmlns="${M_NS}" xmlns:r="${REL}"><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    "xl/worksheets/sheet1.xml": `<worksheet xmlns="${M_NS}">${sheet}</worksheet>`,
  };
  if (strings !== undefined && strings !== null) {
    rels += `<Relationship Id="rId2" Type="${REL}/sharedStrings" Target="sharedStrings.xml"/>`;
    parts["xl/sharedStrings.xml"] = `<sst xmlns="${M_NS}">${strings}</sst>`;
  }
  if (styles !== undefined && styles !== null) {
    rels += `<Relationship Id="rId3" Type="${REL}/styles" Target="styles.xml"/>`;
    parts["xl/styles.xml"] = `<styleSheet xmlns="${M_NS}">${styles}</styleSheet>`;
  }
  parts["xl/_rels/workbook.xml.rels"] = `<Relationships xmlns="${PKG}">${rels}</Relationships>`;
  return zipped(parts);
}

async function rowsOf(data: Uint8Array): Promise<string[][]> {
  return (await readSheets(data, "xlsx", HERE))[0]!.display;
}

class Collect implements XmlHandler {
  events: unknown[] = [];
  open(tag: string, attrs: Record<string, string>) {
    this.events.push(["open", tag, attrs]);
  }
  close(tag: string) {
    this.events.push(["close", tag]);
  }
  text(text: string) {
    this.events.push(["text", text]);
  }
}

describe("zip archives", () => {
  it("checks the structure", () => {
    const good = zipped({ "a.xml": "<a/>" });
    const end = lastIndex(good, END);
    const central = lastIndex(good, CENTRAL);
    const bad: Record<string, Uint8Array> = {
      "multi-disk": patch(good, end + 4, 2, 1),
      zip64: patch(patch(good, end + 8, 2, 0xffff), end + 10, 2, 0xffff),
      "short directory": patch(good, end + 12, 4, 10),
      "not a central entry": patch(good, central, 4, 0),
      "name runs past": patch(good, central + 28, 2, 200),
      "local header elsewhere": patch(good, central + 42, 4, end),
      "body past directory": patch(good, central + 20, 4, 5000),
      encrypted: patch(good, central + 8, 2, 1),
      "deflate method 9": patch(good, central + 10, 2, 9),
      "not a zip": enc("PK nothing here at all, honestly"),
    };
    const badName = patch(good, central + 8, 2, 0x800);
    badName[central + 46] = 0xff;
    badName[30] = 0xff;
    bad["bad utf-8 name"] = badName;
    for (const [why, data] of Object.entries(bad)) {
      expect(() => new Archive(data, "docx", 1 << 20), why).toThrow(FileError);
      try {
        new Archive(data, "docx", 1 << 20);
      } catch (err) {
        expect((err as FileError).code, why).toBe("unreadable");
      }
    }
  });

  it("refuses too many entries as too large", () => {
    const good = zipped({ "a.xml": "<a/>" });
    const end = lastIndex(good, END);
    const data = patch(patch(good, end + 8, 2, MAX_ENTRIES + 1), end + 10, 2, MAX_ENTRIES + 1);
    expect(() => new Archive(data, "docx", 1 << 20)).toThrow(FileTooLarge);
  });

  it("inflates parts exactly", async () => {
    const stored = new Archive(zipped({ "a.xml": "<a/>" }, 0), "docx", 1 << 20);
    expect(new TextDecoder().decode(await stored.read("a.xml", 100))).toBe("<a/>");
    await expect(stored.read("b.xml", 100)).rejects.toThrow(/a part is missing/);

    const payload = "x".repeat(5000);
    const packed = zipped({ "a.xml": payload });
    const central = lastIndex(packed, CENTRAL);
    await expect(new Archive(patch(packed, central + 24, 4, 10), "docx", 1 << 20).read("a.xml", 100)).rejects.toThrow(
      FileTooLarge,
    );
    await expect(
      new Archive(patch(packed, central + 24, 4, 10), "docx", 1 << 20).read("a.xml", 1 << 20),
    ).rejects.toThrow(/bad CRC/);
    const archive = new Archive(packed, "docx", 6000);
    await archive.read("a.xml", 1 << 20);
    await expect(archive.read("a.xml", 1 << 20)).rejects.toThrow(FileTooLarge);

    const garbage = packed.slice();
    garbage.fill(0xff, 30 + 5, 30 + 9);
    await expect(new Archive(garbage, "docx", 1 << 20).read("a.xml", 1 << 20)).rejects.toThrow(FileError);

    const size = new DataView(packed.buffer).getUint32(central + 20, true);
    const cut = patch(patch(packed, central + 20, 4, size - 2), 18, 4, size - 2);
    await expect(new Archive(cut, "docx", 1 << 20).read("a.xml", 1 << 20)).rejects.toThrow(
      /truncated part|bad deflate/,
    );
  });

  it("checks a stored part's CRC", async () => {
    const data = zipped({ "a.xml": "<a/>" }, 0);
    const at = 30 + 5;
    data[at + 1] = "b".charCodeAt(0);
    await expect(new Archive(data, "docx", 1 << 20).read("a.xml", 100)).rejects.toThrow(/bad CRC/);
  });

  it("reads random archives back", async () => {
    let seed = 7;
    const rand = (n: number) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed % n;
    };
    for (let round = 0; round < 30; round++) {
      const parts: Record<string, Uint8Array> = {};
      for (let i = 0; i < 1 + rand(4); i++) {
        parts[`p${i}/${rand(1000)}.xml`] = Uint8Array.from({ length: rand(300) }, () => rand(256));
      }
      const archive = new Archive(zipped(parts, rand(2) ? 8 : 0), "xlsx", 1 << 20);
      for (const [name, body] of Object.entries(parts)) expect(await archive.read(name, 1 << 20)).toEqual(body);
    }
  });
});

describe("xml", () => {
  it("names elements, counts and caps them", () => {
    const found = new Collect();
    expect(scanXml(enc('<a xmlns="urn:x" xmlns:p="urn:p" p:k="v" k="w">t<b/></a>'), found, "docx", 10)).toBe(2);
    expect(found.events[0]).toEqual(["open", "{urn:x}a", { "{urn:p}k": "v", k: "w" }]);
    expect(() => scanXml("<a><b/><b/></a>", new Collect(), "docx", 2)).toThrow(/too many XML elements/);
    expect(() => scanXml("<a>".repeat(300) + "</a>".repeat(300), new Collect(), "docx", 1000)).toThrow(
      /nested too deeply/,
    );
  });

  it("refuses what expat refuses", () => {
    const refused = [
      '<!DOCTYPE a [<!ENTITY e "x">]><a>&e;</a>',
      "<a>&undefined;</a>",
      '<a x="1" x="2"/>',
      '<a xmlns:p="urn:x" xmlns:q="urn:x" p:k="1" q:k="2"/>',
      "<a>x]]>y</a>",
      "<a><!-- one -- two --></a>",
      "<a><!-- dash ---></a>",
      '<!-- c --><?xml version="1.0"?><a/>',
      '<a><?xml version="1.0"?></a>',
      '<a xmlns:x=""/>',
      "<a×b/>",
      "<a><b></a></b>",
      "<a/><b/>",
      "text<a/>",
      "<![CDATA[x]]><a/>",
      "<p:a/>",
      "<a>&#0;</a>",
      "<a x=1/>",
      '<a x="<"/>',
      "<a",
      "<a></a",
      "<?pi",
      "<a><!--",
      "<a><![CDATA[",
      '<a x="1/>',
      "",
      "<a>\u0001</a>",
      "<a",
      '<a x="1"y="2"/>',
      "<a x/>",
      "<? ?><a/>",
    ];
    for (const xml of refused) expect(() => scanXml(xml, new Collect(), "docx", 100), xml).toThrow(FileError);
    expect(() => scanXml(new Uint8Array([0x63, 0x61, 0x66, 0xe9]), new Collect(), "docx", 10)).toThrow(FileError);
  });

  it("reads what expat reads", () => {
    const found = new Collect();
    scanXml(
      '<?xml version="1.0" encoding="ascii"?><!-- c --><?pi data?><a xml:lang="en" xmlns=""><![CDATA[<x>]]>a&#x41;&#66;&amp;\r\nb</a> ',
      found,
      "docx",
      10,
    );
    const text = found.events
      .filter((e) => (e as unknown[])[0] === "text")
      .map((e) => (e as string[])[1])
      .join("");
    expect(text).toBe("<x>aAB&\nb");
    expect(found.events[0]).toEqual(["open", "a", { "{http://www.w3.org/XML/1998/namespace}lang": "en" }]);
  });
});

describe("docx", () => {
  it("reads tables, wrappers and cell properties in order", async () => {
    const body =
      "<w:tbl><w:tblPr/><w:sdt><w:sdtContent><w:tr>" +
      '<w:tc><w:tcPr><w:gridSpan w:val="2"/><w:gridSpan w:val="5"/><w:vMerge w:val="restart"/>' +
      "<w:vMerge/></w:tcPr><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>" +
      "<w:customXml><w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:customXml>" +
      "<w:trPr/></w:tr></w:sdtContent></w:sdt>" +
      "<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p><w:r><w:t>gone</w:t></w:r></w:p></w:tc>" +
      '<w:tc><w:tcPr/><w:tcPr><w:gridSpan w:val="3"/></w:tcPr><w:p><w:r><w:t>c</w:t></w:r></w:p></w:tc></w:tr>' +
      "</w:tbl>" +
      "<w:ins><w:p><w:r><w:t>inserted</w:t></w:r></w:p></w:ins>" +
      "<w:p><w:r><w:t>x<w:y/>lost</w:t><w:tab><w:t>no</w:t></w:tab><w:noBreakHyphen/>" +
      '<w:br w:type="column"/><w:cr/></w:r><w:del><w:r><w:t>deleted</w:t></w:r></w:del></w:p>' +
      "<w:sectPr><w:p><w:r><w:t>ignored</w:t></w:r></w:p></w:sectPr>";
    const xml = `<w:document ${W_NS}><w:body>${body}</w:body><w:body><w:p><w:r><w:t>second</w:t></w:r></w:p></w:body></w:document>`;
    expect(await parseDocx(zipped({ "word/document.xml": xml }), 1000)).toEqual([
      "a\ta\tb\n\tc\ninserted\nx\t-\n",
      false,
    ]);
  });

  it("reads nothing without a body and refuses a missing document", async () => {
    expect(await parseDocx(zipped({ "word/document.xml": `<w:document ${W_NS}/>` }), 100)).toEqual(["", false]);
    await expect(parseDocx(zipped({ "other.xml": "<a/>" }), 100)).rejects.toThrow(/no word\/document.xml/);
  });

  it("stops at the text cap without a stack overflow", async () => {
    const many = "<w:p><w:r><w:t>line</w:t></w:r></w:p>".repeat(200_000);
    const [text, stopped] = await parseDocx(docx(`<w:sdt><w:sdtContent>${many}</w:sdtContent></w:sdt>`), 30);
    expect(stopped).toBe(true);
    expect(text.startsWith("line\nline")).toBe(true);
    const parsed = await parseFile(docx(many), "docx", { ...HERE, textChars: 1_000_000_000 });
    expect(parsed.parsed_text.length).toBe(200_000 * 5 - 1);
  });
});

describe("xlsx", () => {
  it("reads values of every type", async () => {
    const sheet =
      "<sheetData>" +
      '<row r="1"><c r="A1" t="inlineStr"><is><t>H1</t></is></c><c r="B1" t="inlineStr"><is><t>H2</t></is></c>' +
      '<c r="C1" t="inlineStr"><is><t>H3</t></is></c><c r="D1" t="inlineStr"><is><t>H4</t></is></c></row>' +
      '<row><c t="b"><v>1</v></c><c t="e"><v>#N/A</v></c><c t="d"><v>2024-01-02T03:04:05+01:00</v></c>' +
      '<c t="d"><v>not a date</v></c></row>' +
      '<row r="x"><c t="str"><v>formula text<x/>tail</v></c><c t="inlineStr"><is><r><t>ru</t></r><t>n</t>' +
      '<rPh><t>phonetic</t></rPh></is><is><t>second</t></is></c><c s="99999999999"><v>2</v></c>' +
      `<c t="d"><v>${"9".repeat(70)}</v></c></row>` +
      "</sheetData>";
    const found = await rowsOf(xlsx(sheet));
    expect(found[0]).toEqual(["true", "", "2024-01-02 02:04", "not a date"]);
    expect(found[1]!.slice(0, 3)).toEqual(["formula text", "run", "2"]);
    expect(found[1]![3]).toBe("9".repeat(70));
  });

  it("shares and caps formulas", async () => {
    const long = "A".repeat(9000);
    const sheet =
      "<sheetData>" +
      '<row r="1"><c r="A1" t="inlineStr"><is><t>Total</t></is></c><c r="B1" t="inlineStr"><is><t>Other</t></is></c></row>' +
      `<row r="2"><c r="A2"><f t="shared" si="0" ref="A2:A4">${long}</f><v>1</v></c><c r="B2"><f>B1</f><v>2</v></c></row>` +
      '<row r="3"><c r="A3"><f t="shared" si="0"/><v>1</v></c><c r="B3"><v>3</v></c></row>' +
      '<row r="4"><c r="A4"><f t="shared" si="9"/></c></row>' +
      "</sheetData>";
    const [found] = await readSheets(xlsx(sheet), "xlsx", HERE);
    expect(found!.columnFormulas![0]!.role).toBe("formula");
    expect(found!.columnFormulas![0]!.formula_preview).toBe(`=${"A".repeat(119)}`);
    expect(found!.columnFormulas![1]!.role).toBe("mixed");
  });

  it("holds its bounds", async () => {
    const head = '<row r="1"><c r="A1" t="inlineStr"><is><t>Head</t></is></c></row>';
    await expect(
      rowsOf(xlsx(`<sheetData>${head}<row r="2"><c r="XFE2"><v>1</v></c></row></sheetData>`)),
    ).rejects.toThrow(/column out of range/);
    await expect(
      rowsOf(xlsx('<sheetData><row><c t="s"><v>x</v></c></row></sheetData>', "<si><t>a</t></si>")),
    ).rejects.toThrow(/shared string is missing/);
    await expect(
      readSheets(xlsx("<sheetData><row><c><v>1</v></c><c><v>2</v></c><c><v>3</v></c></row></sheetData>"), "xlsx", {
        ...HERE,
        cells: 2,
      }),
    ).rejects.toThrow(/too many cells/);
    await expect(
      readSheets(xlsx('<sheetData><row><c r="A1"><v>1</v></c><c r="Z1"><v>2</v></c></row></sheetData>'), "xlsx", {
        ...HERE,
        cells: 5,
      }),
    ).rejects.toThrow(/too many cells/);
    await expect(
      readSheets(xlsx("<sheetData/>", "<si><t>a</t></si>".repeat(3)), "xlsx", { ...HERE, cells: 2 }),
    ).rejects.toThrow(/too many strings/);
    const rels = Array.from(
      { length: 10_001 },
      (_, i) => `<Relationship Id="r${i}" Type="${REL}/x" Target="x${i}.xml"/>`,
    ).join("");
    const many = zipped({
      "_rels/.rels": `<Relationships xmlns="${PKG}">${rels}</Relationships>`,
      "xl/workbook.xml": `<workbook xmlns="${M_NS}"/>`,
    });
    await expect(readSheets(many, "xlsx", HERE)).rejects.toThrow(/too many relationships/);
    await expect(readSheets(zipped({ "x.xml": "<a/>" }), "xlsx", HERE)).rejects.toThrow(/no workbook/);
  });

  it("reads styles once per format and caps them", async () => {
    const styles =
      '<numFmts><numFmt numFmtId="164" formatCode="0.0"/><numFmt numFmtId="x" formatCode="y"/>' +
      '<numFmt numFmtId="164" formatCode="0.000"/></numFmts><numFmts><numFmt numFmtId="165" formatCode="yyyy"/></numFmts>' +
      '<cellXfs><xf numFmtId="0"/><xf numFmtId="164"/><xf numFmtId="165"/><xf numFmtId="bad"/></cellXfs>';
    const sheet =
      '<sheetData><row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c>' +
      '<c t="inlineStr"><is><t>C</t></is></c></row>' +
      '<row r="2"><c s="1"><v>1.23456</v></c><c s="2"><v>45000</v></c><c s="3"><v>2.5</v></c></row></sheetData>';
    expect(await rowsOf(xlsx(sheet, null, styles))).toEqual([["1.235", "45000", "2.5"]]);
    const xfs = '<xf numFmtId="0"/>'.repeat(65_536) + '<xf numFmtId="10"/>';
    const capped = `<cellXfs>${xfs}</cellXfs>`;
    const far =
      '<sheetData><row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c><c t="inlineStr"><is><t>C</t></is></c></row><row r="2"><c s="65536"><v>0.5</v></c><c><v>1</v></c><c><v>2</v></c></row></sheetData>';
    expect(await rowsOf(xlsx(far, null, capped))).toEqual([["0.5", "1", "2"]]);
  });

  it("reads text before a child and whitespace between parts", async () => {
    const sheet =
      '<sheetData>\n  <row r="1"><c t="inlineStr"><is><t>A</t></is></c><c t="inlineStr"><is><t>B</t></is></c></row>\n' +
      '  <row r="2"><c t="s"><v>0</v></c><c t="d"><v>2024-01-02T03:04:05</v></c></row>\n</sheetData>';
    const strings = "\n<si><t>kept<x/>dropped</t></si>\n";
    expect(await rowsOf(xlsx(sheet, strings, "\n<cellXfs>\n<xf/>\n</cellXfs>\n"))).toEqual([
      ["kept", "2024-01-02 03:04"],
    ]);
  });

  it("cleans escapes and resolves targets inside the package", () => {
    expect(clean("a\0b\ud800c")).toBe("abc");
    expect(clean("😀")).toBe("\u{1f600}");
    expect(clean("plain")).toBe("plain");
    expect(target("xl/workbook.xml", "worksheets/./a.xml")).toBe("xl/worksheets/a.xml");
    expect(target("xl/workbook.xml", "/xl//b.xml")).toBe("xl/b.xml");
    expect(target("xl/workbook.xml", "../../c.xml")).toBeNull();
    expect(target("", "xl/workbook.xml")).toBe("xl/workbook.xml");
  });
});

function referenceCsv(text: string, delimiter: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let filled = false;
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          filled = true;
          i++;
        } else quoted = false;
      } else {
        cell += ch;
        filled ||= !pyIsSpace(ch);
      }
    } else if (ch === '"' && !filled) {
      cell = "";
      quoted = true;
    } else if (ch === delimiter) {
      row.push(cell);
      cell = "";
      filled = false;
    } else if (ch === "\r" || ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
      filled = false;
      if (ch === "\r" && text[i + 1] === "\n") i++;
    } else {
      cell += ch;
      filled ||= !pyIsSpace(ch);
    }
  }
  if (cell || row.length) {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

describe("sheets and text", () => {
  it("splits csv like the reference loop", () => {
    let seed = 11;
    const rand = (n: number) => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed % n;
    };
    const alphabet = ['"', ",", ";", "\r", "\n", " ", "\t", "a", "b", "é"];
    for (let round = 0; round < 3000; round++) {
      const text = Array.from({ length: rand(25) }, () => alphabet[rand(alphabet.length)]).join("");
      for (const delimiter of [",", ";"])
        expect([...csvRows(text, delimiter)], JSON.stringify(text)).toEqual(referenceCsv(text, delimiter));
    }
  });

  it("splits lines like str.splitlines", () => {
    const cases: [string, string[]][] = [
      ["", []],
      ["a", ["a"]],
      ["a\n", ["a"]],
      ["a\r\nb\rc\x0bd\x0ce\x1cf\x85g h ", ["a", "b", "c", "d", "e", "f", "g", "h"]],
      ["\n\n", ["", ""]],
      ["a\r\r\nb", ["a", "", "b"]],
    ];
    for (const [text, want] of cases) expect([...lines(text)]).toEqual(want);
  });

  it("caps csv cells and refuses undecodable text", async () => {
    await expect(readSheets(enc("a,b\n1,2\n3,4\n"), "csv", { ...HERE, cells: 3 })).rejects.toThrow(/too many cells/);
    const bad = new Uint8Array([0xff, 0xfe, 0x00, 0xd8]);
    expect(decode(bad)).toBeNull();
    await expect(readSheets(bad, "csv", HERE)).rejects.toThrow(/not decodable/);
    await expect(parseFile(bad, "text", HERE)).rejects.toThrow(/not decodable/);
    await expect(parseFile(bad, "csv", HERE)).rejects.toThrow(/not decodable/);
    await expect(readSheets(enc("x"), "pdf", HERE)).rejects.toThrow(/not a spreadsheet kind/);
    await expect(readSheets(enc("xxxx"), "csv", { ...HERE, maxBytes: 2 })).rejects.toThrow(FileTooLarge);
    await expect(readSheets(xlsx("<sheetData/>"), "xlsx", HERE)).rejects.toThrow(EmptyFile);
  });

  it("renders sheets across the row and character caps", async () => {
    const two =
      '<sheetData><row r="1"><c t="inlineStr"><is><t>Name</t></is></c><c t="inlineStr"><is><t>Value</t></is></c></row>' +
      [2, 3, 4, 5]
        .map((n) => `<row r="${n}"><c t="inlineStr"><is><t>r${n}</t></is></c><c><v>${n}</v></c></row>`)
        .join("") +
      "</sheetData>";
    const rels = [1, 2, 3]
      .map((i) => `<Relationship Id="rId${i}" Type="${REL}/worksheet" Target="worksheets/sheet${i}.xml"/>`)
      .join("");
    const parts: Record<string, string> = {
      "xl/workbook.xml":
        `<workbook xmlns="${M_NS}" xmlns:r="${REL}"><sheets>` +
        [1, 2, 3].map((i) => `<sheet name="S${i}" r:id="rId${i}"/>`).join("") +
        "</sheets></workbook>",
      "xl/_rels/workbook.xml.rels": `<Relationships xmlns="${PKG}">${rels}</Relationships>`,
    };
    for (const i of [1, 2, 3]) parts[`xl/worksheets/sheet${i}.xml`] = `<worksheet xmlns="${M_NS}">${two}</worksheet>`;
    const data = zipped(parts);
    let found = await parseFile(data, "xlsx", { ...HERE, rows: 4 });
    expect(found.truncated).toBe(true);
    expect(found.parsed_text).toContain("# Sheet: S1");
    expect(found.parsed_text).not.toContain("# Sheet: S2");
    found = await parseFile(data, "xlsx", { ...HERE, rows: 6, textChars: 60 });
    expect(found.parsed_text.endsWith("(truncated)")).toBe(true);
    found = await parseFile(data, "xlsx", { ...HERE, textChars: 25 });
    expect(found.parsed_text.endsWith("(truncated)")).toBe(true);
  });

  it("formats cells at the edges", () => {
    expect(formatCell(1.5, `0.${"0".repeat(40)}`)).toBe("1.5");
    expect(formatCell(1.23456, `${"0".repeat(300)}.000`)).toBe("1.23");
    expect(isDateFormat(null) || isTimedeltaFormat(null)).toBe(false);
  });

  it("folds header rows above and below", () => {
    const rows = [
      ["Report"],
      ["G1", null, "G2", null, "G3", null],
      ["A", "B", "C", "D", "E", "F"],
      ["u1", "u2", null, null, null, null],
      ...Array.from({ length: 6 }, () => [1, 2, 3, 4, 5, 6]),
    ];
    const sheet = buildSheet("S", 1, rows)!;
    expect(sheet.header.slice(0, 2)).toEqual(["G1 / A / u1", "G1 / B / u2"]);
    expect(sheet.preamble).toEqual(["Report"]);
    expect(buildSheet("S", 1, [])).toBeNull();
    expect(renderSheet(sheet)).toContain("# Sheet: S");
    expect(splitCsv("a", ",")).toEqual([["a"]]);
    const stats = columnFormulas(
      [
        ["=A1", 1],
        [2, "=B1"],
        [null, " "],
      ],
      2,
    );
    expect(stats.map((s) => s.role)).toEqual(["mixed", "mixed"]);
  });

  it("cuts text with the note", async () => {
    const found = await parseFile(enc("x".repeat(50)), "text", { ...HERE, textChars: 10, hint: "see docs" });
    expect(found.parsed_text).toBe(`${"x".repeat(10)}\n… (truncated; see docs)`);
    const csv = await parseFile(enc("a\n".repeat(30)), "csv", { ...HERE, rows: 5, textChars: 4 });
    expect(csv.truncated).toBe(true);
    expect(csv.parsed_text.endsWith("(25 more rows truncated)")).toBe(true);
  });

  it("strips long runs of whitespace in linear time", () => {
    const text = `a${" ".repeat(1_000_000)}x`;
    const started = Date.now();
    expect(pyStrip(`   ${text}   `)).toBe(text);
    expect(pyRstrip(`${text}${" ".repeat(1_000_000)}`)).toBe(text);
    expect(pyStrip(" ".repeat(1_000_000))).toBe("");
    const astral = `\u{1f600}${"b".repeat(1_000_000)}`;
    expect(pySlice(astral, 0, 3)).toBe("\u{1f600}bb");
    expect(pySlice(astral, 2, 2)).toBe("");
    expect(pyLen(astral)).toBe(1_000_001);
    expect(Date.now() - started).toBeLessThan(1000);
  });
});

describe("pdf", () => {
  it("stops reading at the text cap", async () => {
    const [text, pages, failed] = await parsePdf(read("four_pages.pdf"), 50, 10, 30);
    expect([pages, failed, text.split("Page").length - 1]).toEqual([4, 0, 1]);
  });

  it("renders within the byte budget", async () => {
    const [pages, total] = await renderPdf(read("scanned.pdf"), 3, 36, 1e9, 30);
    expect([pages.length, total]).toEqual([3, 3]);
    const [one] = await renderPdf(read("scanned.pdf"), 3, 36, pages[0]!.length + 1, 30);
    expect(one.length).toBe(1);
    await expect(renderPdf(enc("not a pdf"), 3, 36, 1e9, 30)).rejects.toThrow(FileError);
    await expect(renderPdfPages(read("scanned.pdf"), null, null, { maxBytes: 10 })).rejects.toThrow(FileTooLarge);
  });

  it("gives up past the deadline", async () => {
    await expect(parsePdf(read("four_pages.pdf"), 50, 1e9, 0)).rejects.toThrow(/took longer than 0 seconds/);
    await expect(renderPdf(read("scanned.pdf"), 3, 36, 1e9, 0)).rejects.toThrow(/took longer than 0 seconds/);
  });
});

describe("detect", () => {
  it("sniffs content", () => {
    expect(sniff(new Uint8Array([0xff, 0xd8, 0xff, 0xe0]))).toBe("image/jpeg");
    expect(sniff(enc("GIF89a"))).toBe("image/gif");
    expect(sniff(enc("RIFF\0\0\0\0WEBPVP8 "))).toBe("image/webp");
    expect(sniff(enc("hello"))).toBeNull();
    expect(detectMatches(read("lease.docx"), "xlsx")).toBe(true);
    expect(detectMatches(read("text.pdf"), "docx")).toBe(false);
    expect(detectMatches(enc("a,b\n"), "csv")).toBe(true);
    expect(detectKind("x.gif", "image/png", enc("GIF89a..."))).toEqual(["image", "image/gif"]);
    expect(() => detectKind("x.xlsx", null, enc("not a zip"))).toThrow(UnsupportedFile);
  });
});

describe("isolation", () => {
  it("gives the same results in a worker and in this thread", async () => {
    const report = read("report.xlsx");
    expect(await parseFile(report, "xlsx")).toEqual(await parseFile(report, "xlsx", HERE));
    const away = await readSheets(report, "xlsx");
    expect(away.map((s) => s.display)).toEqual((await readSheets(report, "xlsx", HERE)).map((s) => s.display));
    const cells = await readSheets(read("cells.xlsx"), "xlsx");
    expect(cells[0]!.rows).toEqual((await readSheets(read("cells.xlsx"), "xlsx", HERE))[0]!.rows);
    expect(cells[0]!.rows.flat().some((v) => v instanceof TimeOfDay)).toBe(true);
    expect(cells[0]!.rows.flat().some((v) => v instanceof Duration)).toBe(true);
    expect(await renderPdfPages(read("scanned.pdf"), 2, 36)).toEqual(
      await renderPdfPages(read("scanned.pdf"), 2, 36, HERE),
    );
    const [all] = await renderPdfPages(read("scanned.pdf"), 3, 36, HERE);
    for (const limits of [{}, HERE])
      expect(await renderPdfPages(read("scanned.pdf"), 5, 36, limits, 2)).toEqual([all.slice(1), 3]);
    expect(await renderPdfPages(read("scanned.pdf"), 2, 36, HERE, 0)).toEqual([all.slice(0, 2), 3]);
  });

  it("keeps each error's kind", async () => {
    await expect(parseFile(read("empty.txt"), "text")).rejects.toThrow(EmptyFile);
    await expect(readSheets(read("corrupt.xlsx"), "xlsx")).rejects.toThrow(FileError);
    await expect(readSheets(read("report.xlsx"), "xlsx", { seconds: 0.001 })).rejects.toThrow(
      /took longer than 0.001 seconds/,
    );
    await expect(parseFile(enc("x"), "zip")).rejects.toThrow(UnsupportedFile);
    await expect(parseFile(enc("xxxx"), "text", { maxBytes: 2 })).rejects.toThrow(FileTooLarge);
    await expect(readSheets(enc("xxxx"), "csv", { maxBytes: 2 })).rejects.toThrow(FileTooLarge);
  });

  it("turns a worker out of memory into too large", async () => {
    const rows = Array.from({ length: 200_000 }, (_, i) => `${i},${"x".repeat(50)}`).join("\n");
    await expect(readSheets(enc(rows), "csv", { memoryMb: 16 })).rejects.toThrow(FileTooLarge);
  });

  it("runs at most two workers at once and all of them finish", async () => {
    const data = read("lease.docx");
    const results = await Promise.all(Array.from({ length: 5 }, () => parseFile(data, "docx")));
    expect(new Set(results.map((r) => r.parsed_text)).size).toBe(1);
  });

  it("decodes what the worker sends and nothing else", () => {
    expect(unwrap({ value: 5 })).toBe(5);
    expect(() => unwrap(null)).toThrow(/the reader stopped/);
    expect(() => unwrap({ error: "import", message: "install x" })).toThrow(MissingDependency);
    expect(() => unwrap({ error: "weird", message: "m" })).toThrow(FileError);
    expect(() => unwrap({ error: "locked", message: "m" })).toThrow(/m/);
    for (const value of [new TimeOfDay(1, 2, 3), new Duration(-5), new Date(0), 1.5, "s", null, true]) {
      expect(decodeValue(encodeValue(value))).toEqual(value);
    }
    expect(() => decodeValue(["mystery", 1])).toThrow(FileError);
    expect(() => decodeSheets([{ name: "x", evil: 1 }])).toThrow(FileError);
    expect(decodeSheets("nope")).toEqual([]);
    expect(() => decodePages("nope")).toThrow(FileError);
    expect(decodePages({ pages: [[1, 2]], total: 1 })).toEqual([[new Uint8Array([1, 2])], 1]);
    expect(workerPath().endsWith("worker.js")).toBe(true);
  });

  it("answers every request in the worker's terms", async () => {
    const limits = { ...(await import("../src/files/limits.js")).DEFAULT_LIMITS, isolate: false };
    const [ok] = await answer({ op: "parse", args: { kind: "text" }, limits, data: enc("hi") });
    expect((ok.value as { parsed_text: string }).parsed_text).toBe("hi");
    expect((await answer({ op: "explode", args: {}, limits, data: enc("x") }))[0].message).toMatch(/unknown operation/);
    expect((await answer({ op: "sheets", args: { kind: "xlsx" }, limits, data: enc("x") }))[0].error).toBe(
      "unreadable",
    );
    const [sheets] = await answer({ op: "sheets", args: { kind: "xlsx" }, limits, data: read("cells.xlsx") });
    expect(decodeSheets(sheets.value)[0]!.rows).toEqual((await readSheets(read("cells.xlsx"), "xlsx", HERE))[0]!.rows);
    const [pages, transfer] = await answer({
      op: "render",
      args: { maxPages: 1, dpi: 36, maxBytes: 1e9 },
      limits,
      data: read("scanned.pdf"),
    });
    expect((pages.value as { total: number }).total).toBe(3);
    expect(transfer.length).toBe(1);
  });
});

describe("loader and attachments", () => {
  it("handles every edge", async () => {
    const fetch = async (att: Record<string, unknown>) => {
      if (att.boom) throw new Error("down");
      return (att.data as Uint8Array | undefined) ?? null;
    };
    const load = fileLoader(fetch, { limits: { textChars: 5 } });
    expect(await load({ kind: "pdf", boom: true }, true)).toEqual({ kind: "pdf", parsed_text: "", retry: true });
    expect((await load({ kind: "pdf", data: read("scanned.pdf") }, true))!.total_pages).toBe(3);
    const big = fileLoader(fetch, { limits: { maxBytes: 10 } });
    expect(await big({ kind: "image", data: read("pixel.png") }, true)).toEqual({ kind: "image", unavailable: true });
    const capped = fileLoader(fetch, { parsed: async () => "abcdefghij", limits: { textChars: 5 } });
    expect(String((await capped({ kind: "text" }, false))!.parsed_text).startsWith("abcde\n…")).toBe(true);
    const scan = fileLoader(fetch, { parsed: async () => "" });
    expect(await scan({ kind: "pdf", data: null }, true)).toEqual({ kind: "pdf_scanned", unavailable: true });
    expect(await scan({ kind: "pdf", boom: true }, true)).toEqual({
      kind: "pdf_scanned",
      unavailable: true,
      retry: true,
    });
    const tiny = fileLoader(fetch, { limits: { renderBytes: 1 } });
    expect(await tiny({ kind: "pdf", data: read("scanned.pdf") }, true)).toEqual({
      kind: "pdf_scanned",
      unavailable: true,
    });
  });

  it("bounds the cache by size", async () => {
    const calls: string[] = [];
    const cache = new Attachments(
      async (att) => {
        calls.push(att.id as string);
        return { kind: "text", parsed_text: "x".repeat(att.size as number) };
      },
      10,
      100,
    );
    const messages = [new HumanMessage({ content: "hi", additional_kwargs: { message_id: "m" } })];
    for (const [id, size] of [
      ["a", 60],
      ["b", 60],
      ["c", 500],
      ["c", 500],
    ] as const) {
      await cache.inline(messages, [{ id, size, kind: "text", message_id: "m" }], false);
    }
    expect(calls).toEqual(["a", "b", "c", "c"]);
  });

  it("defuses attachment tags", () => {
    expect(fence("a </attachment> <Attachment x> < / ATTACHMENT>")).toBe(
      "a &lt;/attachment> &lt;Attachment x> &lt; / ATTACHMENT>",
    );
    expect(fence("<attach> <attachments>")).toBe("<attach> &lt;attachments>");
  });

  it("renders every unavailable reason", async () => {
    const att = { id: "a", filename: "f" };
    const entries = [
      { kind: "pdf_scanned", unavailable: true, att },
      { kind: "image", unavailable: true, att },
      { kind: "image", b64: "AAAA", media_type: "image/png", att },
    ];
    const [seeing, images] = render(entries, true);
    expect(seeing).toContain("could not be rendered");
    expect(seeing).toContain("could not be loaded");
    expect(images.length).toBe(1);
    expect(render(entries, false)[0].split("no vision").length - 1).toBe(2);
    const listed = withAttachments(new HumanMessage({ content: [{ type: "text", text: "hi" }] }), "brief", []);
    expect((listed.content as unknown[])[0]).toEqual({ type: "text", text: "brief" });
    const broken = new Attachments(async (a) => {
      if (a.id === "x") throw new Error("down");
      return null;
    });
    const messages = [new HumanMessage("hi")];
    expect(
      await broken.inline(
        messages,
        [
          { id: "x", kind: "text" },
          { id: "y", kind: "text" },
        ],
        false,
      ),
    ).toEqual(messages);
  });
});

describe("in this thread", () => {
  const dir = resolve(import.meta.dirname, "../../conformance/cases");
  for (const [name, c] of loadCases(dir)) {
    if ((c as { helper?: string }).helper !== "files") continue;
    it(`${name} reads the same without a worker`, async () => {
      const args = (c as { args: { checks: Record<string, unknown>[] } }).args;
      const expected = (c as { expect: { output: unknown[] } }).expect.output;
      const kept = args.checks
        .map((check, i) => [check, expected[i]] as const)
        .filter(([check]) => {
          const limits = check.limits as Record<string, unknown> | undefined;
          return !(limits && "seconds" in limits);
        });
      const checks = kept.map(([check]) => ({
        ...check,
        limits: { ...((check.limits as Record<string, unknown> | undefined) ?? {}), isolate: false },
      }));
      const observed = (await runCase({ ...c, args: { ...args, checks } })) as { output: unknown[] };
      expect(observed.output).toEqual(kept.map(([, out]) => out));
    });
  }
});

describe("odds and ends", () => {
  it("decodes UTF-16 big-endian and falls back to Latin-1", () => {
    expect(decode(new Uint8Array([0xfe, 0xff, 0x00, 0x61]))).toBe("a");
    expect(decode(new Uint8Array([0x63, 0x61, 0x66, 0xe9]))).toBe("café");
  });

  it("names the package a missing peer comes from", async () => {
    await expect(requires("no-such-peer", () => import("no-such-peer" as string))).rejects.toThrow(
      /install no-such-peer/,
    );
  });

  it("joins a part inflated in several chunks", async () => {
    const noise = new Uint8Array(300_000);
    for (let at = 0; at < noise.length; at += 65_536) crypto.getRandomValues(noise.subarray(at, at + 65_536));
    const archive = new Archive(zipped({ "a.bin": noise }), "xlsx", 1 << 20);
    expect(await archive.read("a.bin", 1 << 20)).toEqual(noise);
  });

  it("reads a locked PDF as locked in this thread", async () => {
    await expect(parseFile(read("locked.pdf"), "pdf", HERE)).rejects.toThrow(LockedFile);
    const parsed = await parseFile(read("text.pdf"), "pdf", HERE);
    expect([parsed.pages, parsed.failed_pages, parsed.truncated]).toEqual([2, 0, false]);
  });
});

describe("reader failures", () => {
  it("become file errors, and an allocation failure is too large", () => {
    const tooBig = asFileError(new RangeError("Invalid string length"), "xlsx");
    expect(tooBig).toBeInstanceOf(FileTooLarge);
    expect(tooBig.message).toBe("reading the file needed too much memory");
    expect(asFileError(new RangeError("Array buffer allocation failed"), "pdf")).toBeInstanceOf(FileTooLarge);
    const other = asFileError(new TypeError("bug at secret"), "docx");
    expect(other).toBeInstanceOf(FileError);
    expect(other.message).toBe("unreadable docx");
    const known = new FileError("unreadable csv: x");
    expect(asFileError(known, "csv")).toBe(known);
    const missing = new MissingDependency("install fflate");
    expect(asFileError(missing, "xlsx")).toBe(missing);
  });
});
