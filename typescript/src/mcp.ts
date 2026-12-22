// MCP servers' tools as a module, over streamable HTTP (SPEC §10). A small JSON-RPC client of our
// own on node:http(s), so the transport is the same in both languages and every hop is ours to
// check: each request and redirect is checked against an McpPolicy before it is sent, the
// connection goes to the address checked (no DNS rebinding in between), redirects are followed
// here so a hop to another origin loses the server's headers, and replies are read under byte
// caps and a deadline.

import { lookup as dnsLookup, type LookupAddress } from "node:dns";
import http from "node:http";
import https from "node:https";
import { BlockList, isIP } from "node:net";
import { pipeline } from "node:stream";
import { createUnzip } from "node:zlib";

import { tool } from "@langchain/core/tools";

import { scope } from "./engine-context.js";
import { neutralise } from "./guard.js";
import type { EngineTool, ToolRequest } from "./host.js";
import { log } from "./log.js";
import { ToolModule } from "./modules.js";
import { errorText, pyJsonDumps, pyLen, pySlice, pyStr, pyStrip } from "./py.js";

export const PROTOCOL_VERSION = "2025-06-18";
export const MCP_MODULE = "mcp";
const DISCOVERY_SECONDS = 20;
const CLOSE_SECONDS = 2;
const DISCOVERY_TTL_SECONDS = 60;
const DISCOVERY_KEPT = 512;
const MAX_REDIRECTS = 5;
const MAX_PAGES = 20;
const MAX_TOOL_NAME = 64;
const MAX_DESCRIPTION_CHARS = 1_000;
const MAX_PROPERTY_DESCRIPTION_CHARS = 300;
const MAX_PROPERTIES = 64;
const MAX_SCHEMA_PROPERTIES = 256;
const MAX_SCHEMA_DEPTH = 3;
export const LOOPBACK_HOSTS: ReadonlySet<string> = new Set(["localhost", "127.0.0.1", "::1"]);
const TOOL_NAME = /^[A-Za-z0-9_-]{1,64}$/;
const PROPERTY_NAME = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
const REDIRECTS = new Set([301, 302, 303, 307, 308]);
const JSON_TYPES = new Set(["string", "integer", "number", "boolean", "array", "object"]);
const NUMERIC_LABEL = /^(?:[0-9]+|0[xX][0-9a-fA-F]*)$/;
const OCTET = /^(?:0|[1-9][0-9]{0,2})$/;
const HOST_CHARS = /^[a-z0-9.-]+$/;
const PLAIN = /^[!-[\]-~]+$/;

export const MCP_BLOCKED_NETWORKS: readonly string[] = [
  "0.0.0.0/8",
  "10.0.0.0/8",
  "100.64.0.0/10",
  "127.0.0.0/8",
  "168.63.129.16/32",
  "169.254.0.0/16",
  "172.16.0.0/12",
  "192.0.0.0/24",
  "192.0.2.0/24",
  "192.88.99.0/24",
  "192.168.0.0/16",
  "198.18.0.0/15",
  "198.51.100.0/24",
  "203.0.113.0/24",
  "224.0.0.0/4",
  "240.0.0.0/4",
  "2001::/23",
  "2001:db8::/32",
  "2002::/16",
  "3fff::/20",
];
export const GLOBAL_UNICAST_V6 = "2000::/3";

// One list per family: a BlockList checks IPv4 addresses against IPv4-mapped IPv6 rules too.
const BLOCKED_V4 = new BlockList();
const BLOCKED_V6 = new BlockList();
for (const net of MCP_BLOCKED_NETWORKS) {
  const [address, prefix] = net.split("/");
  if (isIP(address!) === 6) BLOCKED_V6.addSubnet(address!, Number(prefix), "ipv6");
  else BLOCKED_V4.addSubnet(address!, Number(prefix), "ipv4");
}
const UNICAST_V6 = new BlockList();
UNICAST_V6.addSubnet("2000::", 3, "ipv6");
const LOOPBACK = new BlockList();
LOOPBACK.addSubnet("127.0.0.0", 8, "ipv4");
const LOOPBACK_V6 = new BlockList();
LOOPBACK_V6.addAddress("::1", "ipv6");

export const BLOCKED_URL = "the URL is not a plain http(s) URL";
export const BLOCKED_HTTPS = "the URL must be https";
export const BLOCKED_HTTP = "the URL must be http or https";
export const BLOCKED_HOST = "the URL has no usable host";
export const BLOCKED_PORT = "the URL's port is not a port number";
export const BLOCKED_NUMERIC = "the host is an IPv4 address not in dotted-quad form";
export const BLOCKED_UNRESOLVED = "the host doesn't resolve";
export const BLOCKED_PRIVATE = "the host resolves to a non-public address";
export const BLOCKED_NOT_LOOPBACK = "a loopback host resolves to a non-loopback address";
export const BLOCKED_TO_LOOPBACK = "a redirect may not move to a loopback host";
export const BLOCKED_PROXY = "an environment proxy would carry it";
const TOO_LARGE = "the reply is larger than the limit";
const EVENT_TOO_LARGE = "an event of the reply is larger than the limit";
const ENCODED = "the reply is compressed in a way that can't be read";

export interface McpServer {
  name: string;
  url: string;
  headers?: Record<string, string> | null;
}

/** Which servers the module may reach, and how much it reads from them. */
export interface McpPolicy {
  /** https, and only public addresses. */
  publicOnly: boolean;
  /** With `publicOnly`: `localhost`, `127.0.0.1` and `::1` too (http or https), when they resolve
   * to loopback; a redirect may never move to them. */
  allowLoopback: boolean;
  /** With `publicOnly`: a URL the environment proxies may go through the proxy, unpinned. */
  allowProxy: boolean;
  /** Self-signed certificates from exactly the three loopback hosts, decided per hop. */
  trustLoopbackTls: boolean;
  maxBodyBytes: number;
  maxEventBytes: number;
  /** One tool call, from connecting to the last byte. */
  callSeconds: number;
}

export const DEFAULT_MCP_POLICY: McpPolicy = {
  publicOnly: true,
  allowLoopback: false,
  allowProxy: false,
  trustLoopbackTls: false,
  maxBodyBytes: 4 * 1024 * 1024,
  maxEventBytes: 1024 * 1024,
  callSeconds: 120,
};

/** The policy doesn't let the module reach this URL. */
export class McpUrlBlocked extends Error {
  constructor(message: string) {
    super(message);
    this.name = "McpUrlBlocked";
  }
}

export class McpError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "McpError";
  }
}

export function slugify(name: string): string {
  const slug = (name || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return slug || "mcp";
}

/** A global unicast address: IPv4 outside the blocked networks, IPv6 in 2000::/3 outside them. */
export function isPublic(address: string): boolean {
  const bare = address.split("%")[0]!;
  const family = isIP(bare);
  if (family === 4) return !BLOCKED_V4.check(bare, "ipv4");
  if (family === 6) return UNICAST_V6.check(bare, "ipv6") && !BLOCKED_V6.check(bare, "ipv6");
  return false;
}

export function isLoopbackAddress(address: string): boolean {
  const bare = address.split("%")[0]!;
  const family = isIP(bare);
  if (family === 4) return LOOPBACK.check(bare, "ipv4");
  return family === 6 && LOOPBACK_V6.check(bare, "ipv6");
}

/** `text` as RFC 5952 writes it; null when it isn't an IPv6 address. */
export function canonicalIpv6(text: string): string | null {
  if (isIP(text) !== 6 || text.includes("%")) return null;
  try {
    return new URL(`http://[${text}]/`).hostname.slice(1, -1);
  } catch {
    return null;
  }
}

/** Printable ASCII without spaces or backslashes, which URL parsers all read the same way. */
export function plainUrl(url: string): boolean {
  return PLAIN.test(url);
}

/** A host a URL parser reads as IPv4 (its last label is a number) that isn't a plain dotted quad,
 * e.g. `0x7f.1`, `012.0.0.1` or `2130706433`: parsers disagree on them. */
export function nonCanonicalIpv4(host: string): boolean {
  let labels = host.split(".");
  if (labels.length && labels[labels.length - 1] === "") labels = labels.slice(0, -1);
  if (!labels.length || !NUMERIC_LABEL.test(labels[labels.length - 1]!)) return false;
  const canonical = labels.length === 4 && labels.every((label) => OCTET.test(label) && Number(label) <= 255);
  return !canonical || host !== labels.join(".");
}

class SplitError extends Error {}

interface Split {
  scheme: string;
  netloc: string;
  hostname: string | null;
  port: string | null;
}

/** urllib.parse._check_bracketed_netloc. */
function checkBracketedNetloc(netloc: string): void {
  const hostAndPort = netloc.slice(netloc.lastIndexOf("@") + 1);
  const open = hostAndPort.indexOf("[");
  let hostname: string;
  if (open >= 0) {
    if (open > 0) throw new SplitError();
    const bracketed = hostAndPort.slice(open + 1);
    const close = bracketed.indexOf("]");
    hostname = close >= 0 ? bracketed.slice(0, close) : bracketed;
    const port = close >= 0 ? bracketed.slice(close + 1) : "";
    if (port && !port.startsWith(":")) throw new SplitError();
  } else hostname = hostAndPort.split(":")[0]!;
  if (hostname.startsWith("v")) {
    if (!/^v[a-fA-F0-9]+\..+$/.test(hostname)) throw new SplitError();
  } else if (isIP(hostname) !== 6) throw new SplitError();
}

/** `urllib.parse.urlsplit(url)`: scheme, netloc, hostname and the port as written. */
function pySplit(url: string): Split {
  let scheme = "";
  let rest = url;
  const colon = url.indexOf(":");
  if (colon > 0 && /^[A-Za-z][A-Za-z0-9+\-.]*$/.test(url.slice(0, colon))) {
    scheme = url.slice(0, colon).toLowerCase();
    rest = url.slice(colon + 1);
  }
  let netloc = "";
  if (rest.startsWith("//")) {
    let end = rest.length;
    for (const c of "/?#") {
      const i = rest.indexOf(c, 2);
      if (i >= 0 && i < end) end = i;
    }
    netloc = rest.slice(2, end);
    if (netloc.includes("[") !== netloc.includes("]")) throw new SplitError();
    if (netloc.includes("[")) checkBracketedNetloc(netloc);
  }
  const hostinfo = netloc.slice(netloc.lastIndexOf("@") + 1);
  let hostname: string;
  let port: string;
  const open = hostinfo.indexOf("[");
  if (open >= 0) {
    const bracketed = hostinfo.slice(open + 1);
    const close = bracketed.indexOf("]");
    hostname = close >= 0 ? bracketed.slice(0, close) : bracketed;
    const after = close >= 0 ? bracketed.slice(close + 1) : "";
    const sep = after.indexOf(":");
    port = sep >= 0 ? after.slice(sep + 1) : "";
  } else {
    const sep = hostinfo.indexOf(":");
    hostname = sep >= 0 ? hostinfo.slice(0, sep) : hostinfo;
    port = sep >= 0 ? hostinfo.slice(sep + 1) : "";
  }
  let host: string | null = null;
  if (hostname) {
    const zone = hostname.indexOf("%");
    host = zone >= 0 ? hostname.slice(0, zone).toLowerCase() + hostname.slice(zone) : hostname.toLowerCase();
  }
  return { scheme, netloc, hostname: host, port: port || null };
}

/** urlsplit's `.port`: null when absent; throws when it isn't 0-65535. */
function pyPort(split: Split): number | null {
  if (split.port === null) return null;
  if (!/^[0-9]+$/.test(split.port)) throw new SplitError();
  const port = Number(split.port);
  if (port > 65535) throw new SplitError();
  return port;
}

/** `scheme://host[:port]` of `url`: what logs show of a server. */
export function origin(url: string): string {
  try {
    const split = pySplit(url);
    return `${split.scheme}://${split.netloc.slice(split.netloc.lastIndexOf("@") + 1)}`;
  } catch {
    return "(unreadable URL)";
  }
}

function originKey(url: string): string {
  try {
    const split = pySplit(url);
    const port = pyPort(split) || (split.scheme === "https" ? 443 : 80);
    return JSON.stringify([split.scheme, split.hostname, port]);
  } catch {
    return JSON.stringify(["", url, 0]);
  }
}

export type Resolve = (host: string, port: number) => Promise<string[]>;
export type ProxyFor = (url: string) => string | null;

export function systemResolve(host: string): Promise<string[]> {
  return new Promise((resolve, reject) =>
    dnsLookup(host, { all: true }, (error, addresses) =>
      error ? reject(error) : resolve(addresses.map((a) => a.address)),
    ),
  );
}

/** The proxy Node's environment proxy (`NODE_USE_ENV_PROXY=1`) would send `url` through, or null. */
export function envProxy(url: string, env: NodeJS.ProcessEnv = process.env): string | null {
  if (env.NODE_USE_ENV_PROXY !== "1") return null;
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  const proxy = parsed.protocol === "https:" ? env.HTTPS_PROXY || env.https_proxy : env.HTTP_PROXY || env.http_proxy;
  if (!proxy) return null;
  const host = parsed.hostname.replace(/^\[|\]$/g, "").toLowerCase();
  for (const raw of (env.NO_PROXY || env.no_proxy || "").split(/[\s,]+/)) {
    const entry = raw.trim().toLowerCase();
    if (!entry) continue;
    if (entry === "*") return null;
    const name = entry
      .replace(/^\*?\./, "")
      .replace(/:\d+$/, "")
      .replace(/^\[|\]$/g, "");
    if (host === name || host.endsWith(`.${name}`)) return null;
  }
  return proxy;
}

/** A request the policy allows: where it connects and how. */
export interface Hop {
  url: string;
  /** The checked addresses to connect to; empty: resolve as usual. */
  addresses: string[];
  proxy: string | null;
  verify: boolean;
  loopback: boolean;
}

async function resolved(resolve: Resolve, host: string, port: number): Promise<string[]> {
  let addresses: string[];
  try {
    addresses = [...(await resolve(host, port))];
  } catch {
    throw new McpUrlBlocked(BLOCKED_UNRESOLVED);
  }
  if (!addresses.length) throw new McpUrlBlocked(BLOCKED_UNRESOLVED);
  return addresses;
}

/** `url` checked against `policy`; `fromLoopback` tells a redirect's previous hop. */
export async function checkHop(
  url: string,
  policy: McpPolicy,
  options: { fromLoopback?: boolean | null; resolve?: Resolve; proxyFor?: ProxyFor } = {},
): Promise<Hop> {
  const resolve = options.resolve ?? systemResolve;
  const proxyFor = options.proxyFor ?? envProxy;
  if (!plainUrl(url)) throw new McpUrlBlocked(BLOCKED_URL);
  let split: Split;
  try {
    split = pySplit(url);
  } catch {
    throw new McpUrlBlocked(BLOCKED_HOST);
  }
  const { scheme, hostname: host } = split;
  if (scheme !== "http" && scheme !== "https") throw new McpUrlBlocked(BLOCKED_HTTP);
  if (!host) throw new McpUrlBlocked(BLOCKED_HOST);
  let literal = split.netloc.slice(split.netloc.lastIndexOf("@") + 1).includes("[");
  if (literal) {
    if (canonicalIpv6(host) !== host) throw new McpUrlBlocked(BLOCKED_HOST);
  } else if (!HOST_CHARS.test(host)) throw new McpUrlBlocked(BLOCKED_HOST);
  let port: number | null;
  try {
    port = pyPort(split);
  } catch {
    throw new McpUrlBlocked(BLOCKED_PORT);
  }
  if (port === 0) throw new McpUrlBlocked(BLOCKED_PORT);
  const effective = port ?? (scheme === "https" ? 443 : 80);
  if (!literal && nonCanonicalIpv4(host)) throw new McpUrlBlocked(BLOCKED_NUMERIC);
  literal = literal || NUMERIC_LABEL.test(host.slice(host.lastIndexOf(".") + 1));
  const loopback = LOOPBACK_HOSTS.has(host);
  const verify = !(policy.trustLoopbackTls && loopback && scheme === "https");
  if (!policy.publicOnly) {
    const local = loopback || (literal && isLoopbackAddress(host));
    return { url, addresses: [], proxy: local ? null : proxyFor(url), verify, loopback };
  }
  if (loopback && policy.allowLoopback) {
    if (options.fromLoopback === false) throw new McpUrlBlocked(BLOCKED_TO_LOOPBACK);
    const addresses = literal ? [host] : await resolved(resolve, host, effective);
    if (!addresses.every(isLoopbackAddress)) throw new McpUrlBlocked(BLOCKED_NOT_LOOPBACK);
    return { url, addresses, proxy: null, verify, loopback: true };
  }
  if (scheme !== "https") throw new McpUrlBlocked(BLOCKED_HTTPS);
  const proxy = proxyFor(url);
  if (proxy && !policy.allowProxy) throw new McpUrlBlocked(BLOCKED_PROXY);
  const addresses = literal ? [host] : await resolved(resolve, host, effective);
  if (!addresses.every(isPublic)) throw new McpUrlBlocked(BLOCKED_PRIVATE);
  return { url, addresses: proxy ? [] : addresses, proxy, verify, loopback };
}

export interface McpReply {
  status: number;
  /** Lower-case names. */
  headers: Record<string, string>;
  chunks(): AsyncIterable<Uint8Array>;
  close(): void;
}

export type McpSend = (
  hop: Hop,
  method: string,
  headers: Record<string, string>,
  body: string | null,
  policy: McpPolicy,
  signal?: AbortSignal,
) => Promise<McpReply>;

function pinned(addresses: string[]) {
  const all: LookupAddress[] = addresses.map((address) => ({ address, family: isIP(address) }));
  return (
    _hostname: string,
    options: { all?: boolean },
    callback: (error: Error | null, address: string | LookupAddress[], family?: number) => void,
  ): void => {
    if (options.all) callback(null, all);
    else callback(null, all[0]!.address, all[0]!.family);
  };
}

/** Node's agent has a proxy configured (`kProxyConfig`, set from its `proxyEnv`). */
export function agentProxies(agent: http.Agent): boolean {
  return Object.getOwnPropertySymbols(agent).some(
    (key) => key.description === "kProxyConfig" && !!(agent as unknown as Record<symbol, unknown>)[key],
  );
}

/** The agent for one request: Node's environment proxy never routes it (the global agent would,
 * with `NODE_USE_ENV_PROXY`); it goes through `hop.proxy` exactly when checkHop chose one. */
function agentFor(hop: Hop, secure: boolean): http.Agent {
  const Agent = secure ? https.Agent : http.Agent;
  if (!hop.proxy) {
    return new Agent({
      ...(hop.addresses.length ? { lookup: pinned(hop.addresses) as never } : {}),
      ...(hop.verify ? {} : { rejectUnauthorized: false }),
    });
  }
  const agent = new Agent({ proxyEnv: { HTTP_PROXY: hop.proxy, HTTPS_PROXY: hop.proxy } } as never);
  if (!agentProxies(agent)) {
    agent.destroy();
    throw new McpError("this Node.js can't send a request through a proxy");
  }
  return agent;
}

/** One request over node:http(s), connected to the hop's checked address. */
export async function httpSend(
  hop: Hop,
  method: string,
  headers: Record<string, string>,
  body: string | null,
  policy: McpPolicy,
  signal?: AbortSignal,
): Promise<McpReply> {
  let parsed: URL;
  let checked: Split;
  try {
    parsed = new URL(hop.url);
    checked = pySplit(hop.url);
  } catch {
    throw new McpUrlBlocked(BLOCKED_URL);
  }
  const fallback = checked.scheme === "https" ? 443 : 80;
  if (
    parsed.protocol !== `${checked.scheme}:` ||
    parsed.hostname.replace(/^\[|\]$/g, "") !== checked.hostname ||
    Number(parsed.port || fallback) !== Number(checked.port || fallback)
  ) {
    throw new McpUrlBlocked(BLOCKED_URL);
  }
  const secure = parsed.protocol === "https:";
  const asked = { ...headers, "accept-encoding": "identity" };
  const agent = agentFor(hop, secure);
  const client = secure ? https : http;
  let response: http.IncomingMessage;
  try {
    response = await new Promise<http.IncomingMessage>((resolve, reject) => {
      const request = client.request(
        parsed,
        {
          method,
          agent,
          headers: body === null ? asked : { ...asked, "content-length": String(Buffer.byteLength(body)) },
          ...(signal ? { signal } : {}),
          ...(hop.addresses.length ? { lookup: pinned(hop.addresses) as never } : {}),
          ...(hop.verify ? {} : { rejectUnauthorized: false }),
        },
        resolve,
      );
      request.on("error", reject);
      if (body !== null) request.write(body);
      request.end();
    });
  } catch (error) {
    agent.destroy();
    throw error;
  }
  const replyHeaders: Record<string, string> = {};
  for (const [key, value] of Object.entries(response.headers)) {
    if (value !== undefined) replyHeaders[key.toLowerCase()] = Array.isArray(value) ? value.join(", ") : value;
  }
  return {
    status: response.statusCode ?? 0,
    headers: replyHeaders,
    chunks: () => {
      const encoding = (replyHeaders["content-encoding"] ?? "").trim().toLowerCase();
      if (encoding === "" || encoding === "identity") return response;
      if (["gzip", "x-gzip", "deflate"].includes(encoding)) return decompressed(response);
      throw new McpError(ENCODED);
    },
    close: () => {
      response.destroy();
      agent.destroy();
    },
  };
}

/** What a gzip or zlib `response` holds, inflated as it is read. */
async function* decompressed(response: http.IncomingMessage): AsyncGenerator<Uint8Array> {
  const inflate = createUnzip();
  pipeline(response, inflate, () => undefined);
  try {
    for await (const chunk of inflate) yield chunk as Uint8Array;
  } catch (error) {
    if (!String((error as NodeJS.ErrnoException).code).startsWith("Z_")) throw error;
    if (inflate.bytesWritten > 0) throw new McpError(ENCODED);
  }
}

/** How the module reaches servers; tests replace it. */
export interface McpNetwork {
  send: McpSend;
  resolve: Resolve;
  proxyFor: ProxyFor;
}

export const DEFAULT_MCP_NETWORK: McpNetwork = {
  send: httpSend,
  resolve: systemResolve,
  proxyFor: (url) => envProxy(url),
};

export async function readBody(chunks: AsyncIterable<Uint8Array>, limit: number): Promise<string> {
  const parts: Buffer[] = [];
  let size = 0;
  for await (const chunk of chunks) {
    size += chunk.length;
    if (size > limit) throw new McpError(TOO_LARGE);
    parts.push(Buffer.from(chunk));
  }
  return Buffer.concat(parts).toString("utf8");
}

const LF = 0x0a;
const CR = 0x0d;

async function* lines(chunks: AsyncIterable<Uint8Array>, policy: McpPolicy): AsyncGenerator<Buffer> {
  let buffer = Buffer.alloc(0);
  let total = 0;
  for await (const chunk of chunks) {
    total += chunk.length;
    if (total > policy.maxBodyBytes) throw new McpError(TOO_LARGE);
    let at = Math.max(buffer.length - 1, 0);
    let start = 0;
    buffer = Buffer.concat([buffer, chunk]);
    for (; at < buffer.length; at++) {
      const byte = buffer[at];
      if (byte !== LF && byte !== CR) continue;
      if (byte === CR && at + 1 === buffer.length) break;
      yield buffer.subarray(start, at);
      if (byte === CR && buffer[at + 1] === LF) at++;
      start = at + 1;
    }
    buffer = buffer.subarray(start);
    if (buffer.length > policy.maxEventBytes) throw new McpError(EVENT_TOO_LARGE);
  }
  if (buffer.length) yield buffer.at(-1) === CR ? buffer.subarray(0, -1) : buffer;
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

const NEWLINE = Buffer.from("\n");

function joined(data: Buffer[]): unknown {
  const parts: Buffer[] = [];
  data.forEach((part, i) => parts.push(...(i ? [NEWLINE, part] : [part])));
  return parseJson(Buffer.concat(parts).toString("utf8"));
}

export async function* sseMessages(chunks: AsyncIterable<Uint8Array>, policy: McpPolicy): AsyncGenerator<unknown> {
  let data: Buffer[] = [];
  let size = 0;
  for await (const line of lines(chunks, policy)) {
    if (line.length === 0) {
      if (data.length) yield joined(data);
      data = [];
      size = 0;
      continue;
    }
    if (line.subarray(0, 5).toString("latin1") === "data:") {
      let value = line.subarray(5);
      if (value[0] === 0x20) value = value.subarray(1);
      size += value.length + 1;
      if (size > policy.maxEventBytes) throw new McpError(EVENT_TOO_LARGE);
      data.push(value);
    }
  }
  if (data.length) yield joined(data);
}

type Message = Record<string, unknown>;

function messages(data: unknown): Message[] {
  return (Array.isArray(data) ? data : [data]).filter(
    (item): item is Message => !!item && typeof item === "object" && !Array.isArray(item),
  );
}

function result(message: Message): Message {
  const error = message.error;
  if (error !== undefined && error !== null) {
    const text = error && typeof error === "object" ? (error as Message).message : error;
    throw new McpError(pyStr(text || "error"));
  }
  const found = message.result;
  return found && typeof found === "object" && !Array.isArray(found) ? (found as Message) : {};
}

/** A redirect's target: absolute http(s), scheme-relative or an absolute path; nothing else. */
function redirectTarget(base: string, location: string): string {
  if (!plainUrl(location)) throw new McpUrlBlocked(BLOCKED_URL);
  const split = pySplit(base);
  if (/^https?:\/\//i.test(location)) return location;
  if (location.startsWith("//")) return `${split.scheme}:${location}`;
  if (location.startsWith("/")) return `${split.scheme}://${split.netloc}${location}`;
  throw new McpError("the server redirected to a relative URL");
}

function aborted(signal: AbortSignal | undefined): Promise<never> {
  return new Promise((_, reject) => {
    if (!signal) return;
    const fail = () => reject(signal.reason instanceof Error ? signal.reason : new McpError("aborted"));
    if (signal.aborted) fail();
    else signal.addEventListener("abort", fail, { once: true });
  });
}

/** One streamable-HTTP session: `initialize`, then requests. */
export class McpSession {
  protocol = PROTOCOL_VERSION;
  private next = 0;
  private readonly home: string;
  /** The session id, with the origin that gave it: sent back there only. */
  private session: [string, string] | null = null;

  constructor(
    readonly server: McpServer,
    readonly policy: McpPolicy = DEFAULT_MCP_POLICY,
    readonly network: McpNetwork = DEFAULT_MCP_NETWORK,
    readonly signal?: AbortSignal,
  ) {
    this.home = originKey(server.url);
  }

  get sessionId(): string | null {
    return this.session ? this.session[1] : null;
  }

  /** The server's own headers go to its origin only, never to a redirect's other origin. */
  private headers(url: string): Record<string, string> {
    const here = originKey(url);
    const headers: Record<string, string> = {};
    if (here === this.home) {
      for (const [k, v] of Object.entries(this.server.headers ?? {})) headers[k.toLowerCase()] = v;
    }
    headers.accept = "application/json, text/event-stream";
    headers["content-type"] = "application/json";
    headers["mcp-protocol-version"] = this.protocol;
    if (this.session && this.session[0] === here) headers["mcp-session-id"] = this.session[1];
    return headers;
  }

  /** Send to the server, following redirects, each one checked; the reply and the URL that gave it. */
  private async exchange(
    method: string,
    body: string | null,
    signal: AbortSignal | undefined = this.signal,
  ): Promise<[McpReply, string]> {
    let url = this.server.url;
    let previous: boolean | null = null;
    for (let hops = 0; hops <= MAX_REDIRECTS; hops++) {
      const hop = await checkHop(url, this.policy, {
        fromLoopback: previous,
        resolve: this.network.resolve,
        proxyFor: this.network.proxyFor,
      });
      const reply = await this.network.send(hop, method, this.headers(url), body, this.policy, signal);
      const location = reply.headers.location;
      if (!REDIRECTS.has(reply.status) || !location) return [reply, url];
      reply.close();
      if (reply.status !== 307 && reply.status !== 308) {
        method = "GET";
        body = null;
      }
      previous = hop.loopback;
      url = redirectTarget(url, location);
    }
    throw new McpError("too many redirects");
  }

  async open(): Promise<this> {
    const found = await this.request("initialize", {
      protocolVersion: PROTOCOL_VERSION,
      capabilities: {},
      clientInfo: { name: "agentruntime", version: "1" },
    });
    this.protocol = found.protocolVersion ? pyStr(found.protocolVersion) : PROTOCOL_VERSION;
    await this.notify("notifications/initialized");
    return this;
  }

  async close(): Promise<void> {
    if (!this.session) return;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), CLOSE_SECONDS * 1000);
    const ended = this.exchange("DELETE", null, controller.signal).then(([reply]) => reply.close());
    ended.catch(() => undefined);
    try {
      await Promise.race([ended, aborted(controller.signal)]);
    } catch {
      // The session ends on the server anyway.
    } finally {
      clearTimeout(timer);
    }
  }

  async notify(method: string, params?: Message): Promise<void> {
    const body = JSON.stringify({ jsonrpc: "2.0", method, ...(params ? { params } : {}) });
    const [reply] = await this.exchange("POST", body);
    try {
      if (reply.status >= 400) throw new McpError(`${method}: HTTP ${reply.status}`);
    } finally {
      reply.close();
    }
  }

  async request(method: string, params: Message): Promise<Message> {
    const id = ++this.next;
    const body = JSON.stringify({ jsonrpc: "2.0", id, method, params });
    const [reply, url] = await this.exchange("POST", body);
    try {
      const session = reply.headers["mcp-session-id"];
      if (session) this.session = [originKey(url), session];
      if (reply.status >= 400) throw new McpError(`${method}: HTTP ${reply.status}`);
      if ((reply.headers["content-type"] ?? "").includes("text/event-stream")) {
        for await (const data of sseMessages(reply.chunks(), this.policy)) {
          for (const message of messages(data)) if (message.id === id) return result(message);
        }
        throw new McpError(`${method}: the stream ended without a reply`);
      }
      const text = await readBody(reply.chunks(), this.policy.maxBodyBytes);
      for (const message of messages(parseJson(text))) if (message.id === id) return result(message);
      throw new McpError(`${method}: no reply`);
    } finally {
      reply.close();
    }
  }

  async listTools(): Promise<Message[]> {
    const tools: Message[] = [];
    let cursor: unknown = null;
    for (let page = 0; page < MAX_PAGES; page++) {
      const found = await this.request("tools/list", cursor ? { cursor } : {});
      if (Array.isArray(found.tools)) {
        for (const item of found.tools) {
          if (item && typeof item === "object" && !Array.isArray(item)) tools.push(item as Message);
        }
      }
      cursor = found.nextCursor;
      if (!cursor) break;
    }
    return tools;
  }
}

/** What `use` returns in a session, ready within `seconds` or before `runStopped`: the request is
 * cancelled then, not only raced. Closing has its own time. */
async function withSession<T>(
  server: McpServer,
  policy: McpPolicy,
  network: McpNetwork,
  seconds: number,
  timeout: string,
  use: (s: McpSession) => Promise<T>,
  runStopped?: AbortSignal | null,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new McpError(timeout)), seconds * 1000);
  const signal = runStopped ? AbortSignal.any([controller.signal, runStopped]) : controller.signal;
  const session = new McpSession(server, policy, network, signal);
  let opened = false;
  const work = session.open().then(() => {
    opened = true;
    return use(session);
  });
  const stop = aborted(signal);
  stop.catch(() => undefined);
  work.catch(() => undefined);
  try {
    return await Promise.race([work, stop]);
  } finally {
    clearTimeout(timer);
    if (opened) await session.close();
  }
}

/** A tool result as text: images and audio named, not inlined. */
export function normalize(found: Message): string {
  const parts: string[] = [];
  for (const part of (found.content as unknown[] | undefined) ?? []) {
    if (!part || typeof part !== "object" || Array.isArray(part)) {
      parts.push(pyStr(part));
      continue;
    }
    const p = part as Message;
    if (p.type === "text") parts.push(p.text ? pyStr(p.text) : "");
    else if (p.type === "image" || p.type === "audio") {
      parts.push(
        `[${String(p.type)} omitted: ${p.mimeType ? pyStr(p.mimeType) : "?"}, ~${pyLen(p.data ? pyStr(p.data) : "")} b64 chars]`,
      );
    } else if (p.type === "resource") {
      const resource = p.resource;
      const uri = resource && typeof resource === "object" ? (resource as Message).uri : resource;
      parts.push(`[resource: ${pyStr(uri ?? null)}]`);
    } else parts.push(pyJsonDumps(p, { ensureAscii: false }));
  }
  const text = parts.filter(Boolean).join("\n") || "(empty result)";
  return found.isError ? `[tool error] ${text}` : text;
}

/** Server-written text for the model: outside-content tags neutralised, at most `limit`. */
export function cleanText(text: unknown, limit: number): string {
  return pyStrip(pySlice(neutralise(pyStr(text)), 0, limit));
}

export interface McpSchema {
  type?: string;
  description?: string;
  items?: McpSchema;
  properties?: Record<string, McpSchema>;
  required?: string[];
}

export interface FlatSchema {
  type: "object";
  properties: Record<string, McpSchema>;
  required: string[];
}

function asObject(value: unknown): Message {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Message) : {};
}

function schemaFields(spec: Message, depth: number, budget: { left: number }) {
  const properties = asObject(spec.properties);
  const flat: Record<string, McpSchema> = {};
  let count = 0;
  for (const [key, sub] of Object.entries(properties)) {
    if (count >= MAX_PROPERTIES || budget.left <= 0) break;
    if (!PROPERTY_NAME.test(key)) continue;
    budget.left--;
    count++;
    flat[key] = subSchema(sub, depth + 1, budget);
  }
  const listed = Array.isArray(spec.required) ? spec.required : [];
  const required = [...new Set(listed.filter((k): k is string => typeof k === "string" && Object.hasOwn(flat, k)))];
  return { properties: flat, required };
}

function subSchema(raw: unknown, depth: number, budget: { left: number }): McpSchema {
  const spec = asObject(raw);
  const out: McpSchema = {};
  const kind = typeof spec.type === "string" && JSON_TYPES.has(spec.type) ? spec.type : null;
  if (kind) out.type = kind;
  if (typeof spec.description === "string" && pyStrip(spec.description)) {
    out.description = cleanText(spec.description, MAX_PROPERTY_DESCRIPTION_CHARS);
  }
  if (kind === "array") out.items = depth < MAX_SCHEMA_DEPTH ? subSchema(spec.items, depth + 1, budget) : {};
  else if (kind === "object" && depth < MAX_SCHEMA_DEPTH) Object.assign(out, schemaFields(spec, depth, budget));
  return out;
}

/** The input schema the model sees: properties with plain names (at most 64 per object, 256 in
 * all), each with its JSON type and cleaned description; arrays with their `items` and objects
 * with their `properties` and `required`, nested at most 3 deep (then `{}`). */
export function flattenSchema(schema: unknown): FlatSchema {
  return { type: "object", ...schemaFields(asObject(schema), 0, { left: MAX_SCHEMA_PROPERTIES }) };
}

export interface McpToolMeta {
  name: string;
  description: string;
  schema: FlatSchema;
}

/** The server's tools as the model may see them: valid, unique names that still fit once
 * namespaced, cleaned descriptions, flattened schemas. The rest are dropped and logged. */
export function toolMetadata(slug: string, specs: unknown[], server: McpServer): McpToolMeta[] {
  const tools: McpToolMeta[] = [];
  const seen = new Set<string>();
  const where = origin(server.url);
  for (const spec of specs) {
    const item = spec && typeof spec === "object" && !Array.isArray(spec) ? (spec as Message) : null;
    const name = item?.name;
    if (typeof name !== "string" || !TOOL_NAME.test(name)) {
      log.warn(`mcp: dropped a tool with an invalid name from ${where}`);
      continue;
    }
    if (seen.has(name)) {
      log.warn(`mcp: dropped a second tool named ${name} from ${where}`);
      continue;
    }
    seen.add(name);
    if (`${slug}__${name}`.length > MAX_TOOL_NAME) {
      log.warn(`mcp: dropped ${name} from ${where}: its full name is too long`);
      continue;
    }
    const description =
      typeof item!.description === "string" && pyStrip(item!.description) ? item!.description : `MCP tool ${name}`;
    tools.push({
      name,
      description: cleanText(description, MAX_DESCRIPTION_CHARS),
      schema: flattenSchema(item!.inputSchema),
    });
  }
  return tools;
}

function makeTool(slug: string, server: McpServer, meta: McpToolMeta, policy: McpPolicy, network: McpNetwork) {
  const original = meta.name;
  return tool(
    async (input: Record<string, unknown>) => {
      const args = Object.fromEntries(
        Object.entries(input ?? {}).filter(
          ([k, v]) => Object.hasOwn(meta.schema.properties, k) && v !== null && v !== undefined,
        ),
      );
      try {
        const found = await withSession(
          server,
          policy,
          network,
          policy.callSeconds,
          "TimeoutError",
          (s) => s.request("tools/call", { name: original, arguments: args }),
          scope().signal,
        );
        return normalize(found);
      } catch (error) {
        log.warn(`mcp: calling ${original} on ${origin(server.url)} failed: ${errorText(error)}`);
        return `[mcp error calling ${original}: ${errorText(error)}]`;
      }
    },
    { name: `${slug}__${original}`, description: meta.description, schema: meta.schema as never },
  ) as unknown as EngineTool;
}

export function uniqueSlugs(servers: McpServer[]): [string, McpServer][] {
  const seen = new Map<string, number>();
  return servers.map((server) => {
    const slug = slugify(server.name);
    const n = (seen.get(slug) ?? 0) + 1;
    seen.set(slug, n);
    return [n === 1 ? slug : `${slug}_${n}`, server];
  });
}

/** The server's tools; none, logged, when it fails, is refused or is too slow. */
export async function discover(
  slug: string,
  server: McpServer,
  policy: McpPolicy = DEFAULT_MCP_POLICY,
  network: McpNetwork = DEFAULT_MCP_NETWORK,
): Promise<EngineTool[]> {
  const where = origin(server.url);
  let specs: Message[];
  try {
    specs = await withSession(server, policy, network, DISCOVERY_SECONDS, "discovery took too long", (s) =>
      s.listTools(),
    );
  } catch (error) {
    log.warn(`mcp: no tools from ${where}: ${errorText(error)}`);
    return [];
  }
  const tools: EngineTool[] = [];
  for (const meta of toolMetadata(slug, specs, server)) {
    try {
      tools.push(makeTool(slug, server, meta, policy, network));
    } catch (error) {
      log.warn(`mcp: dropped ${meta.name} from ${where}: ${errorText(error)}`);
    }
  }
  return tools;
}

export interface McpModuleOptions extends Partial<McpPolicy> {
  network?: Partial<McpNetwork>;
}

/** The tools of the MCP servers `servers(request)` names, as an `external` module. */
export function mcpModule(
  servers: (request: ToolRequest) => Promise<McpServer[]>,
  options: McpModuleOptions = {},
): ToolModule {
  const { network: overrides, ...fields } = options;
  const policy: McpPolicy = { ...DEFAULT_MCP_POLICY };
  for (const [key, value] of Object.entries(fields)) {
    if (value !== undefined) (policy as unknown as Record<string, unknown>)[key] = value;
  }
  const network: McpNetwork = { ...DEFAULT_MCP_NETWORK, ...overrides };
  const cache = new Map<string, [number, EngineTool[]]>();
  return new ToolModule({
    name: MCP_MODULE,
    external: true,
    build: async (request) => {
      try {
        const named = uniqueSlugs([...((await servers(request)) ?? [])]);
        if (!named.length) return [];
        const key = pyJsonDumps(
          named.map(([slug, s]) => ({ slug, url: s.url, headers: { ...(s.headers ?? {}) } })),
          { sortKeys: true },
        );
        const now = performance.now() / 1000;
        const hit = cache.get(key);
        if (hit && hit[0] > now) return hit[1];
        const found = await Promise.all(named.map(([slug, s]) => discover(slug, s, policy, network)));
        const tools = found.flat();
        for (const [k, [expires]] of [...cache]) if (expires <= now) cache.delete(k);
        while (cache.size >= DISCOVERY_KEPT) cache.delete(cache.keys().next().value!);
        cache.set(key, [now + DISCOVERY_TTL_SECONDS, tools]);
        return tools;
      } catch (error) {
        log.error("mcp: loading tools failed; going on without them", error);
        return [];
      }
    },
  });
}
