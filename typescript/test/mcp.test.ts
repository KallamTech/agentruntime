import http from "node:http";
import type { AddressInfo } from "node:net";
import { deflateSync, gzipSync } from "node:zlib";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { withScope } from "../src/engine-context.js";
import type { ToolRequest } from "../src/host.js";
import {
  agentProxies,
  BLOCKED_PROXY,
  checkHop,
  DEFAULT_MCP_POLICY,
  envProxy,
  httpSend,
  isPublic,
  McpError,
  type McpNetwork,
  type McpReply,
  mcpModule,
  McpUrlBlocked,
  normalize,
  readBody,
  slugify,
  sseMessages,
} from "../src/mcp.js";

const TOOLS = [
  {
    name: "lookup",
    description: "Look a term up.",
    inputSchema: {
      type: "object",
      properties: { term: { type: "string" }, limit: { type: "integer" } },
      required: ["term"],
    },
  },
  { name: "picture", description: "A picture.", inputSchema: { type: "object" } },
];

let server: http.Server;
let url: string;
const calls: [string, string | undefined][] = [];

function reply(res: http.ServerResponse, status: number, body: string, headers: Record<string, string> = {}) {
  res.writeHead(status, { ...headers, "content-length": String(Buffer.byteLength(body)) });
  res.end(body);
}

beforeEach(async () => {
  calls.length = 0;
  server = http.createServer((req, res) => {
    if (req.method === "DELETE") return reply(res, 200, "");
    let raw = "";
    req.on("data", (c: Buffer) => (raw += c.toString()));
    req.on("end", () => {
      const message = JSON.parse(raw) as { id?: number; method: string; params?: Record<string, unknown> };
      calls.push([message.method, req.headers["mcp-session-id"] as string | undefined]);
      if (message.id === undefined) return reply(res, 202, "");
      const params = message.params ?? {};
      const json = { "content-type": "application/json" };
      if (message.method === "initialize") {
        const result = { protocolVersion: "2025-06-18", capabilities: {}, serverInfo: { name: "t" } };
        return reply(res, 200, JSON.stringify({ jsonrpc: "2.0", id: message.id, result }), {
          ...json,
          "mcp-session-id": "s-1",
        });
      }
      if (message.method === "tools/list") {
        const page = params.cursor ? 2 : 1;
        const result = { tools: TOOLS.slice(page - 1, page), ...(page === 1 ? { nextCursor: "p2" } : {}) };
        return reply(res, 200, JSON.stringify({ jsonrpc: "2.0", id: message.id, result }), json);
      }
      if (message.method === "tools/call" && params.name === "lookup") {
        const result = { content: [{ type: "text", text: `Found ${JSON.stringify(params.arguments)}` }] };
        const events =
          'event: message\ndata: {"jsonrpc": "2.0", "method": "notifications/progress"}\n\n' +
          `data: ${JSON.stringify({ jsonrpc: "2.0", id: message.id, result })}\n\n`;
        return reply(res, 200, events, { "content-type": "text/event-stream" });
      }
      const result = { content: [{ type: "image", mimeType: "image/png", data: "AAAA" }], isError: true };
      return reply(res, 200, JSON.stringify({ jsonrpc: "2.0", id: message.id, result }), json);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/mcp`;
});

afterEach(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

async function* streamed(parts: Buffer[]) {
  for (const part of parts) yield await Promise.resolve(part);
}

const request = { configurable: {}, store: null, sources: null, effort: "thinking" } as unknown as ToolRequest;

describe("mcpModule", () => {
  it("discovers, names and calls tools", async () => {
    const module = mcpModule(
      () =>
        Promise.resolve([
          { name: "Acme Search!", url },
          { name: "acme search", url },
        ]),
      { publicOnly: false },
    );
    const tools = (await module.build(request)) as unknown as {
      name: string;
      invoke: (a: unknown) => Promise<string>;
    }[];
    expect(module.external).toBe(true);
    expect(tools.map((t) => t.name)).toEqual([
      "acme_search__lookup",
      "acme_search__picture",
      "acme_search_2__lookup",
      "acme_search_2__picture",
    ]);
    expect(await tools[0]!.invoke({ term: "lease" })).toBe('Found {"term":"lease"}');
    expect(await tools[1]!.invoke({})).toBe("[tool error] [image omitted: image/png, ~4 b64 chars]");
    expect(calls).toContainEqual(["tools/call", "s-1"]);
    expect(await module.build(request)).toBe(tools);
  });

  it("gives no tools for a server that fails or is refused", async () => {
    expect(
      await mcpModule(() => Promise.resolve([{ name: "down", url: "http://127.0.0.1:9/mcp" }]), {
        publicOnly: false,
      }).build(request),
    ).toEqual([]);
    expect(await mcpModule(() => Promise.resolve([{ name: "local", url }])).build(request)).toEqual([]);
  });

  it("refuses http and private addresses when public only", async () => {
    const local = { ...DEFAULT_MCP_POLICY, publicOnly: false };
    for (const bad of [
      "http://example.com/mcp",
      "https://127.0.0.1/mcp",
      "https://10.1.2.3/",
      "https://[::1]/",
      "https://0x7f.1/",
    ]) {
      await expect(checkHop(bad, DEFAULT_MCP_POLICY)).rejects.toBeInstanceOf(McpUrlBlocked);
    }
    await expect(checkHop("ftp://example.com", local)).rejects.toBeInstanceOf(McpUrlBlocked);
    await checkHop("http://127.0.0.1:1/", local);
  });

  it("reaches loopback servers with allowLoopback, passing only declared arguments", async () => {
    const tools = (await mcpModule(
      () => Promise.resolve([{ name: "local", url: url.replace("127.0.0.1", "localhost") }]),
      {
        allowLoopback: true,
      },
    ).build(request)) as unknown as { name: string; invoke: (a: unknown) => Promise<string> }[];
    expect(tools.map((t) => t.name)).toEqual(["local__lookup", "local__picture"]);
    expect(await tools[0]!.invoke({ term: "lease", nope: 1 })).toBe('Found {"term":"lease"}');
  });

  it("gives a call one deadline and aborts its request", async () => {
    let abortSeen = false;
    const reply = (headers: Record<string, string>, body: string, signal?: AbortSignal): McpReply => ({
      status: 200,
      headers,
      async *chunks() {
        yield Buffer.from(body);
        if (body.includes("tools/call")) {
          await new Promise((_, reject) =>
            signal!.addEventListener("abort", () => {
              abortSeen = true;
              reject(signal!.reason as Error);
            }),
          );
        }
      },
      close: () => undefined,
    });
    const network: McpNetwork = {
      send: (_hop, _method, _headers, body, _policy, signal) => {
        const message = body ? (JSON.parse(body) as { id?: number; method: string }) : { method: "" };
        if (message.id === undefined) return Promise.resolve(reply({}, ""));
        if (message.method === "tools/call") {
          return Promise.resolve(reply({ "content-type": "text/event-stream" }, "data: tools/call\n", signal));
        }
        const result = message.method === "tools/list" ? { tools: TOOLS.slice(0, 1) } : {};
        return Promise.resolve(
          reply({ "content-type": "application/json" }, JSON.stringify({ jsonrpc: "2.0", id: message.id, result })),
        );
      },
      resolve: () => Promise.resolve(["93.184.216.34"]),
      proxyFor: () => null,
    };
    const tools = (await mcpModule(() => Promise.resolve([{ name: "slow", url: "https://slow.example/mcp" }]), {
      callSeconds: 0.2,
      network,
    }).build(request)) as unknown as { invoke: (a: unknown) => Promise<string> }[];
    expect(await tools[0]!.invoke({ term: "x" })).toBe("[mcp error calling lookup: TimeoutError]");
    expect(abortSeen).toBe(true);
  });

  const answering = (
    onCall: (method: string, signal?: AbortSignal) => Promise<unknown>,
    closed: () => Promise<void> = () => Promise.resolve(),
  ): McpNetwork => ({
    send: async (_hop, method, _headers, body, _policy, signal) => {
      if (method === "DELETE") await closed();
      const message = JSON.parse(body ?? "{}") as { id?: number; method: string };
      const result = await onCall(message.method, signal);
      return {
        status: 200,
        headers: { "content-type": "application/json", "mcp-session-id": "s-1" },
        async *chunks() {
          yield await Promise.resolve(Buffer.from(JSON.stringify({ jsonrpc: "2.0", id: message.id, result })));
        },
        close: () => undefined,
      };
    },
    resolve: () => Promise.resolve(["93.184.216.34"]),
    proxyFor: () => null,
  });
  const invokable = async (network: McpNetwork) =>
    (
      (await mcpModule(() => Promise.resolve([{ name: "slow", url: "https://slow.example/mcp" }]), {
        callSeconds: 10,
        network,
      }).build(request)) as unknown as { invoke: (a: unknown) => Promise<string> }[]
    )[0]!;

  it("keeps the result of a session that is slow to close", async () => {
    let closing = 0;
    const lookup = await invokable(
      answering(
        (method) =>
          Promise.resolve(
            method === "tools/list" ? { tools: TOOLS.slice(0, 1) } : { content: [{ type: "text", text: "sent" }] },
          ),
        () => {
          closing++;
          return new Promise(() => undefined);
        },
      ),
    );
    expect(await lookup.invoke({ term: "x" })).toBe("sent");
    expect(closing).toBe(2);
  }, 60_000);

  it("ends a call's request when the run stops", async () => {
    let called = () => {};
    const calling = new Promise<void>((resolve) => (called = resolve));
    let requestSignal: AbortSignal | undefined;
    const lookup = await invokable(
      answering((method, signal) => {
        if (method !== "tools/call") {
          return Promise.resolve(method === "tools/list" ? { tools: TOOLS.slice(0, 1) } : {});
        }
        requestSignal = signal;
        called();
        return new Promise(() => undefined);
      }),
    );
    const run = new AbortController();
    const answer = withScope({ signal: run.signal }, () => lookup.invoke({ term: "x" }));
    await calling;
    run.abort(new Error("stopped"));
    expect(await answer).toBe("[mcp error calling lookup: stopped]");
    expect(requestSignal!.aborted).toBe(true);
  }, 60_000);

  it("reads a compressed reply within the limits", async () => {
    const asked: (string | undefined)[] = [];
    const encoded = http.createServer((req, res) => {
      asked.push(req.headers["accept-encoding"] as string | undefined);
      const [encoding, what] = req.url!.slice(1).split("/");
      if (encoding) res.setHeader("content-encoding", encoding);
      res.end(encoding ? bodies[what!] : "plain");
    });
    const text = "x".repeat(200_000);
    const bodies: Record<string, Buffer> = {
      text: gzipSync(text),
      zlib: deflateSync(text),
      two: Buffer.concat([gzipSync("one "), gzipSync("two")]),
      cut: gzipSync(text).subarray(0, -12),
      none: Buffer.alloc(0),
      bomb: gzipSync(Buffer.alloc(50_000_000, "0")),
    };
    await new Promise<void>((resolve) => encoded.listen(0, "127.0.0.1", resolve));
    const policy = { ...DEFAULT_MCP_POLICY, publicOnly: false };
    const read = async (path: string) => {
      const hop = await checkHop(`http://127.0.0.1:${(encoded.address() as AddressInfo).port}/${path}`, policy);
      const got = await httpSend(hop, "GET", {}, null, policy);
      try {
        return await readBody(got.chunks(), policy.maxBodyBytes);
      } finally {
        got.close();
      }
    };
    expect(await read("")).toBe("plain");
    expect(await read("gzip/text")).toBe(text);
    expect(await read("deflate/zlib")).toBe(text);
    expect(await read("x-gzip/two")).toBe("one two");
    expect(await read("gzip/none")).toBe("");
    for (const path of ["br/text", "gzip/cut"]) await expect(read(path)).rejects.toThrow("the reply is compressed");
    await expect(read("gzip/bomb")).rejects.toThrow("larger than the limit");
    expect(new Set(asked)).toEqual(new Set(["identity"]));
    await new Promise<void>((resolve) => encoded.close(() => resolve()));
  });

  it("ends event lines the same however the reply is cut", async () => {
    const body = Buffer.from("data: 1\r\n\r\ndata: 2\r\rdata: 3\n\ndata: 4\ndata: \r\n\ndata: 5\r");
    for (let size = 1; size <= body.length; size++) {
      const parts: Buffer[] = [];
      for (let at = 0; at < body.length; at += size) parts.push(body.subarray(at, at + size));
      const found: unknown[] = [];
      for await (const message of sseMessages(streamed(parts), DEFAULT_MCP_POLICY)) found.push(message);
      expect(found).toEqual([1, 2, 3, 4, 5]);
    }
  });

  it("classifies addresses, slugs and results", () => {
    expect(isPublic("169.254.169.254") || isPublic("::ffff:10.0.0.1")).toBe(false);
    expect(isPublic("168.63.129.16") || isPublic("fd00::1")).toBe(false);
    expect(isPublic("93.184.216.34") && isPublic("2606:4700::1111")).toBe(true);
    expect(slugify("  ")).toBe("mcp");
    expect(slugify("Acme / Docs")).toBe("acme_docs");
    expect(normalize({})).toBe("(empty result)");
    expect(normalize({ content: [{ type: "resource", resource: { uri: "file:///a" } }] })).toBe(
      "[resource: file:///a]",
    );
  });
});

describe("transport", () => {
  it("knows when Node's environment proxy carries a URL, and fails closed on it", async () => {
    const env = { NODE_USE_ENV_PROXY: "1", HTTPS_PROXY: "http://proxy:3128", NO_PROXY: "direct.example, .corp:443" };
    expect(envProxy("https://example.com/x", env)).toBe("http://proxy:3128");
    expect(envProxy("https://direct.example/x", env)).toBeNull();
    expect(envProxy("https://a.corp/x", env)).toBeNull();
    expect(envProxy("http://example.com/x", env)).toBeNull();
    expect(envProxy("https://example.com/x", { ...env, NO_PROXY: "*" })).toBeNull();
    for (const flag of [undefined, "0", "false", "true", "yes", " 1"]) {
      expect(envProxy("https://example.com/x", { ...env, NODE_USE_ENV_PROXY: flag })).toBeNull();
    }
    const resolve = () => Promise.resolve(["93.184.216.34"]);
    const proxyFor = (u: string) => envProxy(u, env);
    await expect(checkHop("https://example.com/x", DEFAULT_MCP_POLICY, { resolve, proxyFor })).rejects.toThrow(
      BLOCKED_PROXY,
    );
    const hop = await checkHop(
      "https://example.com/x",
      { ...DEFAULT_MCP_POLICY, allowProxy: true },
      { resolve, proxyFor },
    );
    expect([hop.proxy, hop.addresses]).toEqual(["http://proxy:3128", []]);
  });

  it("routes a request exactly as checkHop chose, never by Node's environment proxy", async () => {
    const hits: string[] = [];
    const proxy = http.createServer((req, res) => {
      hits.push(req.url ?? "");
      res.end("via proxy");
    });
    await new Promise<void>((resolve) => proxy.listen(0, "127.0.0.1", resolve));
    const proxyUrl = `http://127.0.0.1:${(proxy.address() as AddressInfo).port}`;
    const saved = http.globalAgent;
    // What NODE_USE_ENV_PROXY=1 does to the global agent, here with a NO_PROXY that misses the host.
    http.globalAgent = new http.Agent({ proxyEnv: { HTTP_PROXY: proxyUrl, NO_PROXY: "example.com" } } as never);
    try {
      const direct = await httpSend(
        { url, addresses: ["127.0.0.1"], proxy: null, verify: true, loopback: true },
        "DELETE",
        {},
        null,
        DEFAULT_MCP_POLICY,
      );
      direct.close();
      expect(direct.status).toBe(200);
      expect(hits).toEqual([]);
      if (!agentProxies(http.globalAgent)) return;
      const viaProxy = await httpSend(
        { url: "http://a.example.com/mcp", addresses: [], proxy: proxyUrl, verify: true, loopback: false },
        "GET",
        {},
        null,
        DEFAULT_MCP_POLICY,
      );
      expect(await readBody(viaProxy.chunks(), 100)).toBe("via proxy");
      viaProxy.close();
      expect(hits).toEqual(["http://a.example.com/mcp"]);
    } finally {
      http.globalAgent = saved;
      await new Promise<void>((resolve) => proxy.close(() => resolve()));
    }
  });

  it("reads replies under caps", async () => {
    async function* chunks(...parts: string[]) {
      for (const part of parts) yield Buffer.from(part);
    }
    const policy = { ...DEFAULT_MCP_POLICY, maxBodyBytes: 64, maxEventBytes: 16 };
    const all = async (source: AsyncIterable<unknown>) => {
      const out: unknown[] = [];
      for await (const item of source) out.push(item);
      return out;
    };
    expect(await readBody(chunks("x".repeat(64)), 64)).toBe("x".repeat(64));
    await expect(readBody(chunks("x".repeat(40), "x".repeat(25)), 64)).rejects.toBeInstanceOf(McpError);
    expect(await all(sseMessages(chunks('data: {"a"', ":1}\r", "\n\r\ndata: 2\n"), policy))).toEqual([{ a: 1 }, 2]);
    await expect(all(sseMessages(chunks(`data: ${"1".repeat(20)}\n\n`), policy))).rejects.toThrow("event");
    await expect(all(sseMessages(chunks("data: 12345678\ndata: 12345678\n\n"), policy))).rejects.toThrow("event");
    await expect(all(sseMessages(chunks(...Array<string>(10).fill("data: 1\n\n")), policy))).rejects.toThrow(
      "larger than the limit",
    );
  });

  it("trusts a self-signed loopback certificate only when asked", async () => {
    const { execFileSync } = await import("node:child_process");
    const { mkdtempSync, readFileSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const https = await import("node:https");
    const dir = mkdtempSync(join(tmpdir(), "agentruntime-tls-"));
    try {
      execFileSync(
        "openssl",
        [
          "req",
          "-x509",
          "-newkey",
          "ec",
          "-pkeyopt",
          "ec_paramgen_curve:prime256v1",
          "-nodes",
          "-days",
          "1",
          "-subj",
          "/CN=127.0.0.1",
          "-addext",
          "subjectAltName=IP:127.0.0.1",
          "-keyout",
          join(dir, "key.pem"),
          "-out",
          join(dir, "cert.pem"),
        ],
        { stdio: "ignore" },
      );
    } catch {
      return;
    }
    const secure = https.createServer(
      { key: readFileSync(join(dir, "key.pem")), cert: readFileSync(join(dir, "cert.pem")) },
      (req, res) => server.emit("request", req, res),
    );
    await new Promise<void>((resolve) => secure.listen(0, "127.0.0.1", resolve));
    const target = `https://127.0.0.1:${(secure.address() as AddressInfo).port}/mcp`;
    try {
      expect(
        await mcpModule(() => Promise.resolve([{ name: "local", url: target }]), { publicOnly: false }).build(request),
      ).toEqual([]);
      const trusted = (await mcpModule(() => Promise.resolve([{ name: "local", url: target }]), {
        publicOnly: false,
        trustLoopbackTls: true,
      }).build(request)) as unknown as { name: string }[];
      expect(trusted.map((t) => t.name)).toEqual(["local__lookup", "local__picture"]);
      expect(
        await mcpModule(() => Promise.resolve([{ name: "local", url: target }]), { allowLoopback: true }).build(
          request,
        ),
      ).toEqual([]);
      const desktop = (await mcpModule(() => Promise.resolve([{ name: "local", url: target }]), {
        allowLoopback: true,
        trustLoopbackTls: true,
      }).build(request)) as unknown as { name: string }[];
      expect(desktop.map((t) => t.name)).toEqual(["local__lookup", "local__picture"]);
    } finally {
      await new Promise<void>((resolve) => secure.close(() => resolve()));
    }
  });
});
