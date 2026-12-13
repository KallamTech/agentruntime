import { AIMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import type { Configurable } from "../src/context.js";
import { createAgentRuntime } from "../src/graph.js";
import type { Hop, McpReply, McpSend } from "../src/mcp.js";
import { isTool } from "../src/messages.js";
import { ModularTools } from "../src/modules.js";
import { pendingInterrupt } from "../src/runner.js";
import { Resume, type RunInput } from "../src/runtime.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import {
  formatResults,
  htmlText,
  parseResults,
  redirectTo,
  SearchService,
  type SiteApproval,
  siteOf,
  webModule,
  type WebModuleOptions,
} from "../src/web.js";

const CONFIG = { configurable: { thread_id: "t1" } };
const PAGE = `<html><head><title>Flour prices &amp; trends</title><script>steal()</script><style>p{}</style></head>
<body><nav>Menu</nav><main><h1>Wheat flour</h1><p>T55 sells for EUR&nbsp;0.84 per kg.</p><ul><li>One</li><li>Two</li><li> </li></ul></main><footer>About</footer></body></html>`;

interface Served {
  status: number;
  headers?: Record<string, string>;
  body?: string;
}

/** A network where `pages` answers by URL; every address resolves to a public one. */
function network(pages: Record<string, Served>) {
  const asked: Hop[] = [];
  const send: McpSend = (hop) => {
    asked.push(hop);
    const page = pages[hop.url] ?? { status: 404 };
    const reply: McpReply = {
      status: page.status,
      headers: { "content-type": "text/html; charset=utf-8", ...page.headers },
      chunks: async function* () {
        yield new TextEncoder().encode(page.body ?? "");
      },
      close: () => {},
    };
    return Promise.resolve(reply);
  };
  return { asked, network: { send, resolve: () => Promise.resolve(["93.184.216.34"]), proxyFor: () => null } };
}

class Sites implements SiteApproval {
  kept = new Set<string>();
  allowed(_c: Configurable, site: string): boolean {
    return this.kept.has(site);
  }
  allow(_c: Configurable, site: string): void {
    this.kept.add(site);
  }
}

async function drive(model: ScriptedChatModel, options: WebModuleOptions) {
  const host = makeHost(model, new ModularTools([webModule(options)]));
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
  const go = async (input: RunInput) => {
    for await (const _ of runtime.stream(input, CONFIG));
  };
  await go({ messages: [new HumanMessage("look it up")] });
  const results = async () =>
    ((await runtime.getState(CONFIG)).values.messages as ToolMessage[]).filter(isTool).map((m) => String(m.content));
  return { runtime, go, results };
}

const read = (url: string, id = "r1", start?: number) =>
  toolCall("read_web_page", id, start === undefined ? { url } : { url, start });

describe("reading pages", () => {
  it("turns HTML into text, without scripts, styles or markup", () => {
    expect(htmlText(PAGE)).toEqual({
      title: "Flour prices & trends",
      text: "Wheat flour\n\nT55 sells for EUR 0.84 per kg.\n\n- One\n- Two",
    });
    expect(siteOf("https://www.Example.com/a?b")).toBe("example.com");
    expect(siteOf("not a url")).toBe("");
    expect(htmlText("<p>a<br>b</p><table><tr><td>1</td><td>2</td></tr></table>").text).toBe("a\nb\n\n1 | 2 |");
    expect(htmlText("a <> b < c").text).toBe("a <> b < c");
    expect(htmlText("<body>x<!-- y --></body>z<!-- open").text).toBe("x");
    expect(htmlText("<form>keep").text).toBe("keep");
    expect(htmlText("&#65;&#x42;&#0;&#xD800;&#99999999;&AMP;&bogus;").text).toBe("AB&#0;&#xD800;&#99999999;&&bogus;");
    expect(htmlText("<scripts>kept</scripts><SCRIPT>gone</script >").text).toBe("kept");
  });

  it("takes time in proportion to the page's length, whatever its markup", () => {
    const started = Date.now();
    for (const page of [
      "<".repeat(400_000),
      "<form>".repeat(100_000),
      "<script>".repeat(100_000) + "</script",
      "<!--".repeat(100_000),
      "<title>".repeat(100_000),
      "<main>".repeat(100_000) + "</main".repeat(100_000),
    ])
      htmlText(page);
    expect(Date.now() - started).toBeLessThan(10_000);
  });

  it("reads sites and redirect targets the same way in every language", () => {
    expect(siteOf("https://user@www.a.example:8443/")).toBe("a.example");
    expect(siteOf("https://[2606:4700::1]:443/")).toBe("[2606:4700::1]");
    expect(siteOf("https://evil.example\\@good.example/")).toBe("");
    expect(siteOf("ftp://a.example/")).toBe("");
    const base = "https://a.example/docs/page?x=1";
    expect(redirectTo(base, "HTTPS://b.example/")).toBe("HTTPS://b.example/");
    expect(redirectTo(base, "//c.example/x")).toBe("https://c.example/x");
    expect(redirectTo(base, "/root")).toBe("https://a.example/root");
    expect(redirectTo(base, "?y=2")).toBe("https://a.example/docs/page?y=2");
    expect(redirectTo(base, "next")).toBe("https://a.example/docs/next");
    expect(redirectTo("https://a.example", "next")).toBe("https://a.example/next");
    expect(() => redirectTo(base, "javascript:alert(1)")).toThrow("the URL must be http or https");
    expect(() => redirectTo(base, "/a b")).toThrow("not a plain");
  });

  it("counts a page's characters as code points, and stops a slow site at the deadline", async () => {
    const { network: net } = network({
      "https://a.example/long": { status: 200, body: `<p>${"😀".repeat(30)}</p>` },
      "https://a.example/big": { status: 200, body: "x".repeat(3000) },
    });
    const slow = { ...net, send: () => new Promise<never>(() => {}) };
    const model = new ScriptedChatModel({
      responses: [read("https://a.example/long", "1", 20), read("https://a.example/big", "2"), new AIMessage("ok")],
    });
    const { results } = await drive(model, { network: net, pageChars: 20, policy: { maxBodyBytes: 2048 } });
    expect(await results()).toEqual([
      `Address: https://a.example/long\nFrom character 20 of 30.\n\n${"😀".repeat(10)}`,
      "The page could not be read: the page is larger than 0 MB.",
    ]);
    const stalled = await drive(
      new ScriptedChatModel({ responses: [read("https://a.example/x"), new AIMessage("No.")] }),
      { network: slow, policy: { callSeconds: 0.05 } },
    );
    expect(await stalled.results()).toEqual(["The page could not be read: the site took longer than 0.05 seconds."]);
  });

  it("asks the owner before a new site, and remembers a site allowed always", async () => {
    const { network: net, asked } = network({ "https://flour.example/prices": { status: 200, body: PAGE } });
    const sites = new Sites();
    const model = new ScriptedChatModel({
      responses: [
        read("https://flour.example/prices"),
        read("https://flour.example/prices", "r2", 10),
        new AIMessage("EUR 0.84."),
      ],
    });
    const { runtime, go, results } = await drive(model, { sites, network: net });
    expect(await pendingInterrupt(runtime, CONFIG)).toEqual({
      type: "site_approval",
      prompt: "Let the agent read flour.example?",
      site: "flour.example",
      url: "https://flour.example/prices",
    });
    expect(asked).toEqual([]);
    await go(new Resume("always"));
    expect(sites.kept).toEqual(new Set(["flour.example"]));
    const [first, second] = await results();
    expect(first).toBe(
      "Title: Flour prices & trends\nAddress: https://flour.example/prices\n\nWheat flour\n\nT55 sells for EUR 0.84 per kg.\n\n- One\n- Two",
    );
    expect(second).toContain("From character 10 of");
    expect(await pendingInterrupt(runtime, CONFIG)).toBeNull();
    expect(asked[0]).toMatchObject({ url: "https://flour.example/prices", addresses: ["93.184.216.34"] });
  });

  it("reads nothing from a site the owner refuses, and asks again next time for a site allowed once", async () => {
    for (const [reply, said] of [
      [null, "The owner did not allow reading flour.example. Don't try it again in this job."],
      ["once", "Title: Flour prices & trends"],
    ] as const) {
      const { network: net, asked } = network({ "https://flour.example/": { status: 200, body: PAGE } });
      const sites = new Sites();
      const model = new ScriptedChatModel({ responses: [read("https://flour.example/"), new AIMessage("Ok.")] });
      const { go, results } = await drive(model, { sites, network: net });
      await go(new Resume(reply));
      expect((await results())[0]).toContain(said);
      expect(sites.kept.size).toBe(0);
      expect(asked.length).toBe(reply ? 1 : 0);
    }
  });

  it("follows redirects within a site, stops at another site, and refuses private or plain-http addresses", async () => {
    const { network: net } = network({
      "https://a.example/old": { status: 301, headers: { location: "/new" } },
      "https://a.example/new": { status: 200, body: "<p>moved here</p>" },
      "https://a.example/away": { status: 302, headers: { location: "https://b.example/" } },
      "https://a.example/gone": { status: 410 },
      "https://a.example/img": { status: 200, headers: { "content-type": "image/png" }, body: "x" },
    });
    const model = new ScriptedChatModel({
      responses: [
        read("https://a.example/old", "1"),
        read("https://a.example/away", "2"),
        read("https://a.example/gone", "3"),
        read("https://a.example/img", "4"),
        read("http://a.example/", "5"),
        read("ftp://a.example/", "6"),
        new AIMessage("Done."),
      ],
    });
    const { results } = await drive(model, { network: net });
    expect(await results()).toEqual([
      "Address: https://a.example/new\n\nmoved here",
      "The page has moved to another site: https://b.example/\nRead that address instead.",
      "The site answered 410.",
      "The page is image/png, which can't be read as text.",
      "That address can't be read: the URL must be https.",
      "Give a full web address, starting with https://.",
    ]);

    const privateNet = { ...net, resolve: () => Promise.resolve(["10.0.0.5"]) };
    const blocked = await drive(
      new ScriptedChatModel({ responses: [read("https://intranet.example/"), new AIMessage("No.")] }),
      { network: privateNet },
    );
    expect(await blocked.results()).toEqual(["That address can't be read: the host resolves to a non-public address."]);
  });

  it("gives a long page in parts", async () => {
    const body = `<p>${"a".repeat(30)}</p>`;
    const { network: net } = network({ "https://long.example/": { status: 200, body } });
    const model = new ScriptedChatModel({
      responses: [read("https://long.example/", "1"), read("https://long.example/", "2", 20), new AIMessage("ok")],
    });
    const { results } = await drive(model, { network: net, pageChars: 20 });
    const [first, second] = await results();
    expect(first).toBe(
      `Address: https://long.example/\n\n${"a".repeat(20)}\n\n[The page goes on: call again with start=20 to read more.]`,
    );
    expect(second).toBe(`Address: https://long.example/\nFrom character 20 of 30.\n\n${"a".repeat(10)}`);
  });
});

describe("searching", () => {
  const replies: Record<string, unknown> = {
    brave: {
      web: { results: [{ url: "https://x.example", title: "X", description: "about x" }, { title: "no url" }] },
    },
    tavily: { results: [{ url: "https://y.example", content: "about y" }] },
    searxng: { results: [{ url: "https://z.example", title: "Z", content: "about z" }] },
  };

  it("reads each service's reply the same way", () => {
    expect(parseResults("brave", replies.brave)).toEqual([
      { url: "https://x.example", title: "X", snippet: "about x" },
    ]);
    expect(parseResults("tavily", replies.tavily)).toEqual([
      { url: "https://y.example", title: "https://y.example", snippet: "about y" },
    ]);
    expect(parseResults("searxng", "nonsense")).toEqual([]);
    expect(formatResults([])).toBe("The search found nothing.");
    expect(formatResults(parseResults("searxng", replies.searxng))).toBe("[1] Z\nhttps://z.example\nabout z");
  });

  it("asks each service in its own way, with its key, and never follows a redirect", async () => {
    const calls: [string, RequestInit][] = [];
    const fake = (status = 200, body: unknown = replies.brave) =>
      ((url: string, init: RequestInit) => {
        calls.push([url, init]);
        return Promise.resolve(new Response(JSON.stringify(body), { status }));
      }) as unknown as typeof fetch;

    await new SearchService({ provider: "brave", apiKey: "k1", fetch: fake() }).search("rye flour");
    await new SearchService({ provider: "tavily", apiKey: "k2", fetch: fake(200, replies.tavily) }).search("rye");
    await new SearchService({
      provider: "searxng",
      url: "http://localhost:8888/",
      fetch: fake(200, replies.searxng),
    }).search("rye");
    expect(calls.map(([url]) => url)).toEqual([
      "https://api.search.brave.com/res/v1/web/search?q=rye+flour&count=8",
      "https://api.tavily.com/search",
      "http://localhost:8888/search?q=rye&format=json",
    ]);
    expect(calls[0]![1]).toMatchObject({ redirect: "manual", headers: { "x-subscription-token": "k1" } });
    expect(calls[1]![1]).toMatchObject({ method: "POST", headers: { authorization: "Bearer k2" } });
    expect(JSON.parse(String(calls[1]![1].body))).toEqual({ query: "rye", max_results: 8 });

    await expect(new SearchService({ provider: "brave", apiKey: "bad", fetch: fake(401) }).search("q")).rejects.toThrow(
      "the search service rejected the key",
    );
    await expect(
      new SearchService({ provider: "searxng", url: "http://s", fetch: fake(302) }).search("q"),
    ).rejects.toThrow("the search service answered 302");
    expect(() => new SearchService({ provider: "tavily" })).toThrow("this search service needs a key");
    expect(() => new SearchService({ provider: "searxng" })).toThrow("must start with http");
  });

  it("offers web_search only with a search service, and says plainly when a search fails", async () => {
    const failing = { search: () => Promise.reject(new Error("the search service is limiting requests")) };
    const model = new ScriptedChatModel({
      responses: [toolCall("web_search", "s1", { query: "flour" }), new AIMessage("It failed.")],
    });
    const { results } = await drive(model, { search: failing });
    expect(await results()).toEqual(["The search failed: the search service is limiting requests."]);

    const tools = new ModularTools([webModule()]);
    const built = await tools.tools({ configurable: {}, store: null } as never);
    expect(built.tools.map((t) => t.name)).toEqual(["read_web_page"]);
    expect([...built.external!]).toEqual(["read_web_page"]);
  });
});
