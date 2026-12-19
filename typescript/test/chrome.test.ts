// ChromeBrowser and its proxy. The browser test needs a Chrome on this computer;
// AGENTRUNTIME_BROWSER_REQUIRED=1 fails it instead of skipping. AGENTRUNTIME_BROWSER_HEADED=1 also opens a window.

import { mkdtempSync } from "node:fs";
import http from "node:http";
import net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AIMessage, type BaseMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { BrowserError, browserModule } from "../src/browser.js";
import { ChromeBrowser, NOT_STARTED, outline, PinningProxy } from "../src/chrome/index.js";
import { createAgentRuntime } from "../src/graph.js";
import { DEFAULT_MCP_POLICY, type McpPolicy } from "../src/mcp.js";
import { isTool } from "../src/messages.js";
import { ModularTools } from "../src/modules.js";
import { pendingInterrupt } from "../src/runner.js";
import { Resume, type RunInput } from "../src/runtime.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";

const LOOPBACK: McpPolicy = { ...DEFAULT_MCP_POLICY, allowLoopback: true, callSeconds: 15 };
const DIRECT = { proxyFor: () => null };

const home = (other: string) => `<title>Mill shop</title><main>
<h1>Mill shop</h1>
<a href="/flour">Flour</a>
<a href="${other}/elsewhere?account=7">Our bank</a>
<a href="/flour" target="_blank">Flour in a new window</a>
<form action="/found"><label>Find <input name="q"></label><button>Search</button></form>
<label>Year <select name="year"><option>2024</option><option>2025</option></select></label>
<label>Password <input type="password" name="p"></label>
<img src="http://169.254.169.254/latest">
</main>`;

let server: http.Server;
let site = "";

beforeEach(async () => {
  server = http.createServer((request, response) => {
    const port = (server.address() as net.AddressInfo).port;
    const other = `http://localhost:${port}`;
    const url = new URL(request.url ?? "/", "http://x");
    const page = (body: string) => response.writeHead(200, { "content-type": "text/html; charset=utf-8" }).end(body);
    if (url.pathname === "/") page(home(other));
    else if (url.pathname === "/flour") page("<title>Flour</title><p>T55 costs EUR 0.84 per kg.</p>");
    else if (url.pathname === "/found") page(`<title>Found</title><p>Results for ${url.searchParams.get("q")}</p>`);
    else if (url.pathname === "/elsewhere") page("<title>Bank</title><p>Elsewhere.</p>");
    else if (url.pathname === "/cookie") {
      response.setHeader("set-cookie", "visit=1; Path=/");
      page(`<title>Cookie</title><p>Cookie: ${request.headers.cookie ?? "none"}</p>`);
    } else if (url.pathname === "/moved") response.writeHead(302, { location: `${other}/elsewhere` }).end();
    else if (url.pathname === "/hop") response.writeHead(302, { location: "/flour" }).end();
    else response.writeHead(404).end();
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  site = `http://127.0.0.1:${(server.address() as net.AddressInfo).port}`;
});

afterEach(() => {
  server.closeAllConnections();
  server.close();
});

function through(port: number, request: string, then = ""): Promise<string> {
  return new Promise((resolve, reject) => {
    const socket = net.connect(port, "127.0.0.1");
    let seen = "";
    let sent = !then;
    socket.on("data", (chunk) => {
      seen += chunk.toString("latin1");
      if (!sent && seen.includes("\r\n\r\n")) {
        sent = true;
        seen = "";
        socket.write(then);
      }
    });
    socket.on("close", () => resolve(seen));
    socket.on("error", reject);
    socket.write(request);
  });
}

describe("PinningProxy", () => {
  it("forwards a checked address and refuses the rest", async () => {
    const proxy = new PinningProxy(LOOPBACK, DIRECT);
    const port = await proxy.start();
    const host = site.replace("http://", "");
    try {
      const plain = await through(
        port,
        `GET ${site}/flour HTTP/1.1\r\nhost: ${host}\r\nproxy-connection: keep-alive\r\n\r\n`,
      );
      expect(plain).toContain("T55 costs");
      const tunnelled = await through(
        port,
        `CONNECT ${host} HTTP/1.1\r\nhost: ${host}\r\n\r\n`,
        `GET /flour HTTP/1.1\r\nhost: ${host}\r\nconnection: close\r\n\r\n`,
      );
      expect(tunnelled).toContain("T55 costs");
      const priv = await through(port, "CONNECT 10.0.0.7:443 HTTP/1.1\r\n\r\n");
      expect(priv.startsWith("HTTP/1.1 403")).toBe(true);
      expect(priv).toContain("non-public");
      expect(
        (await through(port, "GET http://169.254.169.254/latest HTTP/1.1\r\n\r\n")).startsWith("HTTP/1.1 403"),
      ).toBe(true);
      expect(proxy.refused).toEqual(["https://10.0.0.7/", "http://169.254.169.254/latest"]);
      expect(await through(port, "nonsense\r\n\r\n")).toBe("");
      expect((await through(port, "CONNECT 127.0.0.1:1 HTTP/1.1\r\n\r\n")).startsWith("HTTP/1.1 502")).toBe(true);
    } finally {
      await proxy.close();
    }
  });

  it("leaves link addresses out of the outline", () => {
    const snapshot = '- link "Flour" [ref=e2]:\n  - /url: /flour\n- paragraph [ref=e3]: /url: kept';
    expect(outline(snapshot)).toBe('- link "Flour" [ref=e2]:\n- paragraph [ref=e3]: /url: kept');
  });
});

const refOf = (text: string, label: string): string =>
  text
    .split("\n")
    .find((line) => line.includes(label))!
    .split("[ref=")[1]!
    .split("]")[0]!;

async function code(action: Promise<unknown>): Promise<string> {
  try {
    await action;
    return "none";
  } catch (error) {
    return error instanceof BrowserError ? error.code : `other: ${String(error)}`;
  }
}

describe("ChromeBrowser", () => {
  it("reads and acts, and stays on its site", async (test) => {
    const required = process.env.AGENTRUNTIME_BROWSER_REQUIRED === "1";
    const browser = new ChromeBrowser(join(mkdtempSync(join(tmpdir(), "agentruntime-chrome-")), "profile"), {
      policy: LOOPBACK,
      network: DIRECT,
      seconds: 15,
    });
    expect(await code(browser.click("e1"))).toBe("no_page");
    expect(await browser.view()).toBeNull();
    expect(await browser.picture()).toBeNull();
    let first;
    try {
      first = await browser.open(site + "/");
    } catch (error) {
      await browser.close();
      if (required || !(error instanceof BrowserError) || !error.message.startsWith(NOT_STARTED)) throw error;
      test.skip();
      return;
    }
    try {
      let page = first;
      expect(page).toMatchObject({ title: "Mill shop", url: site + "/", blocked: "" });
      expect(page.text).toContain('link "Flour" [ref=');
      expect(page.text).not.toContain("/url:");
      expect(browser.proxy.refused).toEqual(["http://169.254.169.254/latest"]);

      const flour = await browser.click(refOf(page.text, 'link "Flour"'));
      expect(flour.url).toBe(site + "/flour");
      expect(flour.text).toContain("T55 costs");
      page = await browser.back();
      expect(page.url).toBe(site + "/");

      expect((await browser.click(refOf(page.text, "new window"))).url).toBe(site + "/flour");
      page = await browser.back();

      const found = await browser.fill(refOf(page.text, 'textbox "Find"'), "rye flour", true);
      expect(found.url).toBe(site + "/found?q=rye+flour");
      expect(found.text).toContain("Results for rye flour");
      page = await browser.back();

      expect((await browser.select(refOf(page.text, "combobox"), "2025")).url).toBe(site + "/");
      await expect(browser.select(refOf(page.text, "combobox"), "1999")).rejects.toThrow("there is no option 1999");
      expect(await code(browser.fill(refOf(page.text, 'textbox "Password"'), "hunter2", false))).toBe("secret");
      expect(await code(browser.click("zz99"))).toBe("gone");
      expect(await code(browser.click("not a ref"))).toBe("gone");

      const stayed = await browser.click(refOf(page.text, "Our bank"));
      expect(stayed.url).toBe(site + "/");
      expect(stayed.blocked).toContain("/elsewhere?account=7");
      expect((await browser.view())!.blocked).toBe("");

      expect((await browser.press("End")).url).toBe(site + "/");
      expect((await browser.picture())!.subarray(0, 2)).toEqual(Buffer.from([0xff, 0xd8]));

      const moved = await browser.open(site + "/moved");
      expect(moved.url).toBe("about:blank");
      expect(moved.blocked).toContain("/elsewhere");
      expect((await browser.open(site + "/hop")).url).toBe(site + "/flour");
      expect(await code(browser.open("https://10.0.0.7/"))).toBe("failed");
      expect(await browser.view()).toBeNull();

      if (process.env.AGENTRUNTIME_BROWSER_HEADED === "1") {
        await browser.open(site + "/cookie");
        await browser.show();
        await browser.show();
        const left = await browser.hide();
        expect(left!.text).toContain("visit=1");
        expect((await browser.hide())!.url).toBe(left!.url);
      }
    } finally {
      await browser.close();
    }
    expect(await browser.view()).toBeNull();
  }, 120_000);

  it("anySite: a page moves to another site, nothing stopped", async (test) => {
    const browser = new ChromeBrowser(join(mkdtempSync(join(tmpdir(), "agentruntime-chrome-")), "profile"), {
      policy: LOOPBACK,
      network: DIRECT,
      seconds: 15,
      anySite: true,
    });
    try {
      let moved;
      try {
        moved = await browser.open(site + "/moved");
      } catch (error) {
        if (process.env.AGENTRUNTIME_BROWSER_REQUIRED === "1" || !(error instanceof BrowserError)) throw error;
        return test.skip();
      }
      expect(moved.blocked ?? "").toBe("");
      expect(moved.url).toContain("/elsewhere");
      expect(moved.text).toContain("Elsewhere.");
    } finally {
      await browser.close();
    }
  }, 60_000);

  it.skipIf(process.env.AGENTRUNTIME_BROWSER_HEADED !== "1")(
    "visible: a window from the start, handed over and back without starting again, still on its site",
    async () => {
      const browser = new ChromeBrowser(join(mkdtempSync(join(tmpdir(), "agentruntime-chrome-")), "profile"), {
        policy: LOOPBACK,
        network: DIRECT,
        seconds: 15,
        visible: true,
      });
      try {
        const opened = await browser.open(site + "/cookie");
        const page = (browser as unknown as { page: unknown }).page;
        await browser.show();
        // Not started again: the same page, not loaded again.
        expect((await browser.hide())!.text).toBe(opened.text);
        expect((browser as unknown as { page: unknown }).page).toBe(page);
        expect((await browser.open(site + "/moved")).blocked).toContain("/elsewhere");
      } finally {
        await browser.close();
      }
    },
    120_000,
  );
});

/** A model that decides each call from the page it was last shown, as an agent would. */
class Reader extends ScriptedChatModel {
  constructor(private readonly moves: ((page: string) => AIMessage)[]) {
    super({ responses: [] });
  }

  override _generate(...args: Parameters<ScriptedChatModel["_generate"]>) {
    const messages: BaseMessage[] = args[0];
    const page = String(messages[messages.length - 1]!.content);
    const move = page.includes(NOT_STARTED) ? () => new AIMessage("I have no browser.") : this.moves.shift();
    if (move) this.responses.push(move(page));
    return super._generate(...args);
  }
}

describe("an agent with a Chrome of its own", () => {
  it("asks before a new site, acts on the page by its refs and stays on the site", async (test) => {
    const headed = process.env.AGENTRUNTIME_BROWSER_HEADED === "1";
    const browser = new ChromeBrowser(join(mkdtempSync(join(tmpdir(), "agentruntime-chrome-")), "profile"), {
      policy: LOOPBACK,
      network: DIRECT,
      seconds: 15,
    });
    const allowed: string[] = [];
    const module = browserModule(browser, {
      policy: LOOPBACK,
      network: DIRECT,
      sites: { allowed: (_c, site) => allowed.includes(site), allow: (_c, site) => void allowed.push(site) },
    });
    const model = new Reader([
      () => toolCall("browser_open", "b1", { url: site + "/" }),
      (page) => toolCall("browser_click", "b2", { ref: refOf(page, "Our bank") }),
      (page) => toolCall("browser_type", "b3", { ref: refOf(page, 'textbox "Find"'), text: "rye", submit: true }),
      ...(headed ? [() => toolCall("browser_hand_over", "b4", { reason: "Please sign in." })] : []),
      () => new AIMessage("There are results for rye."),
    ]);
    const config = { configurable: { thread_id: "browsing" } };
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, new ModularTools([module])) });
    const go = async (input: RunInput) => {
      for await (const _ of runtime.stream(input, config));
    };
    try {
      await go({ messages: [new HumanMessage("Find rye in the shop.")] });
      expect(await pendingInterrupt(runtime, config)).toEqual({
        type: "site_approval",
        prompt: "Let the agent open 127.0.0.1 in its browser?",
        site: "127.0.0.1",
        url: site + "/",
      });
      expect(browser.proxy.refused).toEqual([]);
      await go(new Resume("always"));
      const results = async () =>
        ((await runtime.getState(config)).values.messages as ToolMessage[])
          .filter(isTool)
          .map((m) => String(m.content));
      const first = (await results())[0]!;
      if (first.includes(NOT_STARTED) && process.env.AGENTRUNTIME_BROWSER_REQUIRED !== "1") {
        test.skip();
        return;
      }
      if (headed) {
        expect(await pendingInterrupt(runtime, config)).toMatchObject({ type: "browser_handover", site: "127.0.0.1" });
        await go(new Resume({ accepted: true }));
      }
      const [opened, clicked, typed, handed] = await results();
      expect(allowed).toEqual(["127.0.0.1"]);
      expect(opened).toContain(`Title: Mill shop\nAddress: ${site}/\n\n`);
      expect(clicked).toContain("The page tried to move to another site, which was stopped: http://localhost:");
      expect(clicked).toContain(`Address: ${site}/\n`);
      expect(typed).toContain(`Title: Found\nAddress: ${site}/found?q=rye\n\n`);
      expect(typed).toContain("Results for rye");
      if (headed) expect(handed).toContain("The owner has handed the browser back.");
      expect(await pendingInterrupt(runtime, config)).toBeNull();
    } finally {
      await browser.close();
    }
  }, 120_000);
});
