// Office XML parts as a stream of elements; no DTDs, UTF-8 whatever the declaration says. Refuses
// what Expat refuses on these parts (the Python reader): undefined entities, characters XML
// forbids, mismatched tags, duplicate attributes, `]]>` in text, `--` in a comment, an XML
// declaration past the start, an undeclared prefix. Line ends read as `\n`.

import { FileError, FileTooLarge } from "./errors.js";

export interface XmlHandler {
  open(tag: string, attrs: Record<string, string>): void;
  close(tag: string): void;
  text(text: string): void;
}

export const MAX_DEPTH = 256;

const START =
  "A-Z_a-z\\u00C0-\\u00D6\\u00D8-\\u00F6\\u00F8-\\u02FF\\u0370-\\u037D\\u037F-\\u1FFF\\u200C-\\u200D" +
  "\\u2070-\\u218F\\u2C00-\\u2FEF\\u3001-\\uD7FF\\uF900-\\uFDCF\\uFDF0-\\uFFFD\\u{10000}-\\u{EFFFF}";
const CHAR = `${START}\\-.0-9\\u00B7\\u203F-\\u2040`;
const MARKS = "\\u0300-\\u036F";
const NCNAME = `[${START}](?:[${CHAR}]|[${MARKS}])*`;
const NAME = new RegExp(`${NCNAME}(?::${NCNAME})?`, "uy");
const SPACE = /[ \t\r\n]*/y;
const ENTITY = /&(#x[0-9A-Fa-f]+|#[0-9]+|lt|gt|amp|quot|apos);/g;
const BAD_AMP = /&(?!#x[0-9A-Fa-f]+;|#[0-9]+;|lt;|gt;|amp;|quot;|apos;)/;
const CONTROL = "\\u0000-\\u0008\\u000b\\u000c\\u000e-\\u001f";
const FORBIDDEN = new RegExp(`[${CONTROL}\\ufffe\\uffff]`);
const NAMED: Record<string, string> = { lt: "<", gt: ">", amp: "&", quot: '"', apos: "'" };
const XML_NS = "http://www.w3.org/XML/1998/namespace";
const EMPTY = new Map<string, string>();

function allowed(code: number): boolean {
  return (
    code === 0x9 ||
    code === 0xa ||
    code === 0xd ||
    (code >= 0x20 && code <= 0xd7ff) ||
    (code >= 0xe000 && code <= 0xfffd) ||
    (code >= 0x10000 && code <= 0x10ffff)
  );
}

function lineEnds(text: string): string {
  return text.includes("\r") ? text.replace(/\r\n?/g, "\n") : text;
}

/** `data` as UTF-8 text (a BOM dropped); anything else is refused. */
export function xmlText(data: Uint8Array, kind: string): string {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(data);
  } catch {
    throw new FileError(`unreadable ${kind}: not well-formed (invalid token)`);
  }
}

/** Feeds the elements and text of UTF-8 `data` to `handler`; returns how many elements it held. */
export function scanXml(data: Uint8Array | string, handler: XmlHandler, kind: string, maxElements: number): number {
  const xml = typeof data === "string" ? data : xmlText(data, kind);
  const fail = (why: string): never => {
    throw new FileError(`unreadable ${kind}: ${why}`);
  };
  const unescape = (text: string): string => {
    if (BAD_AMP.test(text)) fail("undefined entity");
    return text.replace(ENTITY, (_, ref: string) => {
      if (ref[0] !== "#") return NAMED[ref]!;
      const code = ref[1] === "x" ? parseInt(ref.slice(2), 16) : parseInt(ref.slice(1), 10);
      if (!allowed(code)) fail("reference to invalid character number");
      return String.fromCodePoint(code);
    });
  };
  const qualify = (name: string, scope: Map<string, string>, isAttr: boolean): string => {
    const colon = name.indexOf(":");
    if (colon < 0) {
      const ns = isAttr ? undefined : scope.get("");
      return ns ? `{${ns}}${name}` : name;
    }
    const prefix = name.slice(0, colon);
    const ns = prefix === "xml" ? XML_NS : scope.get(prefix);
    if (ns === undefined) fail("unbound prefix");
    return `{${ns}}${name.slice(colon + 1)}`;
  };
  if (FORBIDDEN.test(xml)) fail("not well-formed (invalid token)");
  const stack: { raw: string; tag: string; scope: Map<string, string> }[] = [];
  let rooted = false;
  let seen = 0;
  let i = 0;
  const addText = (raw: string) => {
    if (raw.includes("]]>")) fail("not well-formed (invalid token)");
    const text = unescape(lineEnds(raw));
    if (stack.length) handler.text(text);
    else if (/[^ \t\r\n]/.test(text)) fail("text outside the root element");
  };
  while (i < xml.length) {
    const lt = xml.indexOf("<", i);
    if (lt < 0) {
      addText(xml.slice(i));
      break;
    }
    if (lt > i) addText(xml.slice(i, lt));
    if (xml.startsWith("<?", lt)) {
      const end = xml.indexOf("?>", lt);
      if (end < 0) fail("unclosed processing instruction");
      NAME.lastIndex = lt + 2;
      const target = NAME.exec(xml);
      if (!target) fail("not well-formed (invalid token)");
      if (target![0].toLowerCase() === "xml" && lt !== 0) fail("XML or text declaration not at start of entity");
      i = end + 2;
    } else if (xml.startsWith("<!--", lt)) {
      const end = xml.indexOf("-->", lt + 4);
      if (end < 0) fail("unclosed comment");
      const body = xml.slice(lt + 4, end);
      if (body.includes("--") || body.endsWith("-")) fail("not well-formed (invalid token)");
      i = end + 3;
    } else if (xml.startsWith("<![CDATA[", lt)) {
      const end = xml.indexOf("]]>", lt);
      if (end < 0) fail("unclosed CDATA");
      if (stack.length) handler.text(lineEnds(xml.slice(lt + 9, end)));
      else fail("text outside the root element");
      i = end + 3;
    } else if (xml.startsWith("<!", lt)) {
      fail("DTDs are not allowed");
    } else if (xml[lt + 1] === "/") {
      NAME.lastIndex = lt + 2;
      const match = NAME.exec(xml);
      const top = stack.pop();
      if (!match || !top || top.raw !== match[0]) fail("mismatched tag");
      SPACE.lastIndex = NAME.lastIndex;
      SPACE.exec(xml);
      if (xml[SPACE.lastIndex] !== ">") fail("not well-formed (invalid token)");
      handler.close(top!.tag);
      i = SPACE.lastIndex + 1;
    } else {
      NAME.lastIndex = lt + 1;
      const match = NAME.exec(xml);
      if (!match) fail("not well-formed (invalid token)");
      const raw = match![0];
      let at = NAME.lastIndex;
      const rawAttrs: [string, string][] = [];
      const names = new Set<string>();
      let selfClosing = false;
      for (;;) {
        SPACE.lastIndex = at;
        SPACE.exec(xml);
        const spaced = SPACE.lastIndex > at;
        at = SPACE.lastIndex;
        if (xml.startsWith("/>", at)) {
          selfClosing = true;
          at += 2;
          break;
        }
        if (xml[at] === ">") {
          at += 1;
          break;
        }
        NAME.lastIndex = at;
        const attr = NAME.exec(xml);
        if (!attr || !spaced) fail("not well-formed (invalid token)");
        SPACE.lastIndex = NAME.lastIndex;
        SPACE.exec(xml);
        if (xml[SPACE.lastIndex] !== "=") fail("not well-formed (invalid token)");
        SPACE.lastIndex += 1;
        SPACE.exec(xml);
        const quote = xml[SPACE.lastIndex];
        if (quote !== '"' && quote !== "'") fail("not well-formed (invalid token)");
        const close = xml.indexOf(quote!, SPACE.lastIndex + 1);
        if (close < 0) fail("unclosed attribute");
        const value = xml.slice(SPACE.lastIndex + 1, close);
        if (value.includes("<")) fail("not well-formed (invalid token)");
        if (names.has(attr![0])) fail("duplicate attribute");
        names.add(attr![0]);
        rawAttrs.push([attr![0], unescape(lineEnds(value).replace(/[\t\n]/g, " "))]);
        at = close + 1;
      }
      if (!stack.length && rooted) fail("junk after document element");
      rooted = true;
      seen += 1;
      if (seen > maxElements) throw new FileTooLarge(`${kind} has too many XML elements`);
      if (stack.length + 1 > MAX_DEPTH) fail("XML nested too deeply");
      const parent = stack[stack.length - 1]?.scope ?? EMPTY;
      let scope = parent;
      for (const [name, value] of rawAttrs) {
        if (name !== "xmlns" && !name.startsWith("xmlns:")) continue;
        if (name !== "xmlns" && !value) fail("must not undeclare prefix");
        if (scope === parent) scope = new Map(parent);
        scope.set(name === "xmlns" ? "" : name.slice(6), value);
      }
      const attrs: Record<string, string> = {};
      for (const [name, value] of rawAttrs) {
        if (name === "xmlns" || name.startsWith("xmlns:")) continue;
        const qualified = qualify(name, scope, true);
        if (Object.hasOwn(attrs, qualified)) fail("duplicate attribute");
        attrs[qualified] = value;
      }
      const tag = qualify(raw, scope, false);
      handler.open(tag, attrs);
      if (selfClosing) handler.close(tag);
      else stack.push({ raw, tag, scope });
      i = at;
    }
  }
  if (stack.length || !rooted) fail("no element found");
  return seen;
}
