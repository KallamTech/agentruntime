// URL canonicalisation for dedup keys, matching Python's urllib.parse step for step so both
// engines collapse the same URLs to the same source row.

import { rstripChars } from "./py.js";

const TRACKING_PARAM_PREFIXES = ["utm_"];
const TRACKING_PARAMS = new Set([
  "fbclid",
  "gclid",
  "gclsrc",
  "dclid",
  "msclkid",
  "mc_cid",
  "mc_eid",
  "yclid",
  "_hsenc",
  "_hsmi",
  "hsCtaTracking",
  "ref",
  "ref_src",
  "ref_url",
]);
const TRAILING_PUNCT = new Set(".,;:!?)]}>\"'");

export function stripTrailingPunct(url: string): string {
  let end = url.length;
  while (end > 0 && TRAILING_PUNCT.has(url[end - 1]!)) end--;
  return url.slice(0, end);
}

interface SplitUrl {
  scheme: string;
  netloc: string;
  path: string;
  query: string;
}

function urlsplit(raw: string): SplitUrl {
  let start = 0;
  while (start < raw.length && raw.charCodeAt(start) <= 0x20) start++;
  let url = raw.slice(start).replace(/[\t\r\n]/g, "");
  let scheme = "";
  const schemeMatch = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(url);
  if (schemeMatch) {
    scheme = schemeMatch[1]!.toLowerCase();
    url = url.slice(schemeMatch[0].length);
  }
  let netloc = "";
  if (url.startsWith("//")) {
    const rest = url.slice(2);
    const end = rest.search(/[/?#]/);
    netloc = end < 0 ? rest : rest.slice(0, end);
    url = end < 0 ? "" : rest.slice(end);
  }
  const hash = url.indexOf("#");
  if (hash >= 0) url = url.slice(0, hash);
  const q = url.indexOf("?");
  const query = q >= 0 ? url.slice(q + 1) : "";
  const path = q >= 0 ? url.slice(0, q) : url;
  return { scheme, netloc, path, query };
}

function hostAndPort(netloc: string): { host: string; port: number | null } {
  const hostinfo = netloc.slice(netloc.lastIndexOf("@") + 1);
  let host: string;
  let portText = "";
  if (hostinfo.startsWith("[")) {
    const close = hostinfo.indexOf("]");
    host = close >= 0 ? hostinfo.slice(1, close) : hostinfo.slice(1);
    const after = close >= 0 ? hostinfo.slice(close + 1) : "";
    if (after.startsWith(":")) portText = after.slice(1);
  } else {
    const colon = hostinfo.indexOf(":");
    host = colon >= 0 ? hostinfo.slice(0, colon) : hostinfo;
    portText = colon >= 0 ? hostinfo.slice(colon + 1) : "";
  }
  let port: number | null = null;
  if (portText) {
    if (!/^\d+$/.test(portText) || Number(portText) > 65535) throw new Error("invalid port");
    port = Number(portText);
  }
  return { host: host.toLowerCase(), port };
}

function unquote(text: string): string {
  if (!text.includes("%")) return text;
  const bytes: number[] = [];
  const out: string[] = [];
  const flush = () => {
    if (bytes.length) {
      out.push(new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes)));
      bytes.length = 0;
    }
  };
  for (let i = 0; i < text.length; i++) {
    const hex = text.slice(i + 1, i + 3);
    if (text[i] === "%" && /^[0-9a-fA-F]{2}$/.test(hex)) {
      bytes.push(parseInt(hex, 16));
      i += 2;
    } else {
      flush();
      out.push(text[i]!);
    }
  }
  flush();
  return out.join("");
}

function quotePlus(text: string): string {
  let out = "";
  for (const byte of new TextEncoder().encode(text)) {
    const char = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.\-~]/.test(char)) out += char;
    else if (char === " ") out += "+";
    else out += `%${byte.toString(16).toUpperCase().padStart(2, "0")}`;
  }
  return out;
}

function parseQsl(query: string): [string, string][] {
  const pairs: [string, string][] = [];
  for (const piece of query.split("&")) {
    if (!piece) continue;
    const eq = piece.indexOf("=");
    const name = eq >= 0 ? piece.slice(0, eq) : piece;
    const value = eq >= 0 ? piece.slice(eq + 1) : "";
    pairs.push([unquote(name.replace(/\+/g, " ")), unquote(value.replace(/\+/g, " "))]);
  }
  return pairs;
}

/**
 * A canonical form for dedup keys: trailing punctuation trimmed, scheme and host lower-cased,
 * tracking parameters and the fragment dropped, an empty path made `/`. The input on failure.
 */
export function canonicalize(url: string): string {
  if (!url) return url;
  const trimmed = stripTrailingPunct(url.trim());
  if (!trimmed) return trimmed;
  let parts: SplitUrl;
  let host: string;
  let port: number | null;
  try {
    parts = urlsplit(trimmed);
    ({ host, port } = hostAndPort(parts.netloc));
  } catch {
    return trimmed;
  }
  const scheme = parts.scheme;
  if (!scheme || !host) return trimmed;
  if (scheme !== "http" && scheme !== "https") return trimmed;
  let netloc = host.includes(":") ? `[${host}]` : host;
  if (port && !((scheme === "http" && port === 80) || (scheme === "https" && port === 443))) {
    netloc = `${netloc}:${port}`;
  }
  let path = parts.path || "/";
  if (path.length > 1 && path.endsWith("/")) path = rstripChars(path, "/") || "/";
  let query = "";
  if (parts.query) {
    query = parseQsl(parts.query)
      .filter(([k]) => !TRACKING_PARAMS.has(k) && !TRACKING_PARAM_PREFIXES.some((p) => k.startsWith(p)))
      .map(([k, v]) => `${quotePlus(k)}=${quotePlus(v)}`)
      .join("&");
  }
  if (!path.startsWith("/")) path = `/${path}`;
  return `${scheme}://${netloc}${path}${query ? `?${query}` : ""}`;
}
