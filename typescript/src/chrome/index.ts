// A `Browser` on Chrome, driven with Playwright (SPEC §37.3). Needs the optional peer
// `playwright-core` and a Chrome on the computer (or Playwright's own Chromium). Chrome reaches
// the network only through `PinningProxy`, which checks every address against the policy and
// connects to the address it checked.

import { mkdir } from "node:fs/promises";
import net from "node:net";

import type { BrowserContext, CDPSession, Locator, Page } from "playwright-core";

import { type Browser, BROWSER_SECONDS, BrowserError, type PageView } from "../browser.js";
import {
  checkHop,
  DEFAULT_MCP_NETWORK,
  DEFAULT_MCP_POLICY,
  type McpNetwork,
  type McpPolicy,
  McpUrlBlocked,
} from "../mcp.js";
import { siteOf } from "../web.js";

const HEAD_BYTES = 64 * 1024;
const CONNECT_SECONDS = 10;
const SETTLE_SECONDS = 2;
export const NOT_STARTED = "Chrome could not be started";
const REF = /^[A-Za-z0-9]{1,32}$/;
const HOP_HEADERS = new Set(["proxy-connection", "proxy-authorization", "connection", "keep-alive"]);
// Links and forms that would open another window open in this one, where the site is checked.
const ONE_WINDOW = `
(() => {
  const here = (event) => {
    const el = event.target && event.target.closest && event.target.closest('a[target], form[target]');
    if (el) el.removeAttribute('target');
  };
  document.addEventListener('click', here, true);
  document.addEventListener('submit', here, true);
  window.open = (url) => { if (url) window.location.assign(url); return null; };
})();
`;

/** Runs in the page: whether the element is a password field. */
const isSecret = (el: unknown): boolean => {
  const field = el as { tagName?: string; type?: string };
  return field.tagName === "INPUT" && field.type === "password";
};

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

function reasonOf(error: unknown): string {
  const first = messageOf(error).trim().split("\n", 1)[0]!;
  return /^(page|locator)\./i.test(first) ? first.slice(first.lastIndexOf(": ") + 2) : first;
}

function connect(host: string, port: number): Promise<net.Socket> {
  return new Promise((resolve, reject) => {
    const socket = net.connect({ host, port });
    const timer = setTimeout(() => socket.destroy(new Error("timed out")), CONNECT_SECONDS * 1000);
    socket.once("connect", () => {
      clearTimeout(timer);
      resolve(socket);
    });
    socket.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
  });
}

/**
 * An HTTP proxy on loopback: each request's address is checked with `checkHop`, and the
 * connection goes to the address that was checked.
 */
export class PinningProxy {
  readonly refused: string[] = [];
  private server: net.Server | null = null;
  private readonly network: McpNetwork;

  constructor(
    readonly policy: McpPolicy,
    network: Partial<McpNetwork> = {},
  ) {
    this.network = { ...DEFAULT_MCP_NETWORK, ...network };
  }

  start(): Promise<number> {
    const server = net.createServer((socket) => void this.serve(socket));
    this.server = server;
    return new Promise((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => resolve((server.address() as net.AddressInfo).port));
    });
  }

  close(): Promise<void> {
    const server = this.server;
    this.server = null;
    return new Promise((resolve) => (server ? server.close(() => resolve()) : resolve()));
  }

  private async upstream(url: string): Promise<net.Socket> {
    const hop = await checkHop(url, this.policy, { resolve: this.network.resolve, proxyFor: this.network.proxyFor });
    if (hop.proxy) throw new McpUrlBlocked("an environment proxy would carry it");
    const parts = new URL(url);
    const port = Number(parts.port) || (parts.protocol === "https:" ? 443 : 80);
    const addresses = hop.addresses.length ? hop.addresses : [parts.hostname.replace(/^\[|\]$/g, "")];
    let last: unknown = new Error("no address");
    for (const address of addresses) {
      try {
        return await connect(address, port);
      } catch (error) {
        last = error;
      }
    }
    throw last;
  }

  private head(socket: net.Socket): Promise<{ lines: string[]; rest: Buffer } | null> {
    return new Promise((resolve) => {
      let seen = Buffer.alloc(0);
      const done = (found: { lines: string[]; rest: Buffer } | null) => {
        clearTimeout(timer);
        socket.off("data", read);
        socket.off("close", closed);
        resolve(found);
      };
      const closed = () => done(null);
      const timer = setTimeout(closed, CONNECT_SECONDS * 1000);
      const read = (chunk: Buffer) => {
        seen = Buffer.concat([seen, chunk]);
        const end = seen.indexOf("\r\n\r\n");
        if (end < 0) return seen.length > HEAD_BYTES ? done(null) : undefined;
        socket.pause();
        done({ lines: seen.subarray(0, end).toString("latin1").split("\r\n"), rest: seen.subarray(end + 4) });
      };
      socket.on("data", read);
      socket.once("close", closed);
    });
  }

  private async serve(socket: net.Socket): Promise<void> {
    socket.on("error", () => socket.destroy());
    const found = await this.head(socket);
    const [method, target] = found?.lines[0]?.split(" ") ?? [];
    if (!found || !method || !target) {
      socket.destroy();
      return;
    }
    const tunnel = method === "CONNECT";
    const at = target.lastIndexOf(":");
    const url = tunnel
      ? `https://${target.slice(0, at)}${target.slice(at + 1) === "443" ? "" : target.slice(at)}/`
      : target;
    let up: net.Socket;
    try {
      up = await this.upstream(url);
    } catch (error) {
      if (error instanceof McpUrlBlocked) {
        this.refused.push(url);
        socket.end(`HTTP/1.1 403 Forbidden\r\nconnection: close\r\n\r\n${error.message}`);
      } else socket.end("HTTP/1.1 502 Bad Gateway\r\nconnection: close\r\n\r\n");
      return;
    }
    up.on("error", () => socket.destroy());
    socket.on("close", () => up.destroy());
    up.on("close", () => socket.destroy());
    if (tunnel) socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
    else {
      const parts = new URL(url);
      const kept = found.lines.slice(1).filter((h) => !HOP_HEADERS.has(h.split(":", 1)[0]!.trim().toLowerCase()));
      const request = [`${method} ${parts.pathname}${parts.search} HTTP/1.1`, ...kept, "connection: close"];
      up.write(Buffer.from(request.join("\r\n") + "\r\n\r\n", "latin1"));
    }
    if (found.rest.length) up.write(found.rest);
    socket.pipe(up);
    up.pipe(socket);
    socket.resume();
  }
}

/** The snapshot without its link addresses: an agent acts by ref. */
export function outline(snapshot: string): string {
  return snapshot
    .split("\n")
    .filter((line) => !line.trimStart().startsWith("- /url:"))
    .join("\n");
}

export interface ChromeBrowserOptions {
  policy?: Partial<McpPolicy>;
  network?: Partial<McpNetwork>;
  /** An installed browser (`chrome`, `msedge`); null with no `executable`: Playwright's own Chromium. */
  channel?: string | null;
  executable?: string;
  seconds?: number;
  /** A window from the start, so its owner watches it work; `show()` and `hide()` then only hand it over and back. */
  visible?: boolean;
  /** The page may move to any site: no move is stopped (its owner lets it open any site without asking). */
  anySite?: boolean;
}

/** One agent's Chrome, with its own profile in `profile`. The window is hidden until `show()`, unless `visible`. */
export class ChromeBrowser implements Browser {
  readonly proxy: PinningProxy;
  private readonly seconds: number;
  private readonly channel: string | undefined;
  private context: BrowserContext | null = null;
  private page: Page | null = null;
  private port = 0;
  private site = "";
  private blocked = "";
  private shown = false;
  private frame = "";
  private queue: Promise<unknown> = Promise.resolve();

  constructor(
    readonly profile: string,
    private readonly options: ChromeBrowserOptions = {},
  ) {
    this.seconds = options.seconds ?? BROWSER_SECONDS;
    this.channel = options.channel === undefined ? "chrome" : (options.channel ?? undefined);
    const policy: McpPolicy = { ...DEFAULT_MCP_POLICY, callSeconds: this.seconds, ...options.policy };
    this.proxy = new PinningProxy(policy, options.network);
  }

  /** One action at a time. */
  private alone<T>(action: () => Promise<T>): Promise<T> {
    const next = this.queue.then(action, action);
    this.queue = next.catch(() => undefined);
    return next;
  }

  private async launch(headless: boolean, cookies?: Parameters<BrowserContext["addCookies"]>[0]): Promise<void> {
    const playwright = await import("playwright-core").catch(() => null);
    if (!playwright) throw new BrowserError("failed", "the browser needs Playwright: install playwright-core");
    if (!this.port) this.port = await this.proxy.start();
    await mkdir(this.profile, { recursive: true });
    const context = await playwright.chromium.launchPersistentContext(this.profile, {
      headless,
      // Chrome's own sandbox stays on (Playwright turns it off by default, and Chrome warns of it).
      chromiumSandbox: true,
      channel: this.options.executable ? undefined : this.channel,
      executablePath: this.options.executable,
      acceptDownloads: false,
      proxy: { server: `http://127.0.0.1:${this.port}`, bypass: "<-loopback>" },
      args: ["--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
    });
    this.context = context;
    context.setDefaultTimeout(this.seconds * 1000);
    await context.addInitScript(ONE_WINDOW);
    if (cookies?.length) await context.addCookies(cookies);
    const page = context.pages()[0] ?? (await context.newPage());
    this.page = page;
    context.on("page", (extra) => {
      if (extra !== this.page) void extra.close().catch(() => undefined);
    });
    const session = await context.newCDPSession(page);
    this.frame = (await session.send("Page.getFrameTree")).frameTree.frame.id;
    session.on("Fetch.requestPaused", (event) => void this.paused(session, event));
    await session.send("Fetch.enable", { patterns: [{ resourceType: "Document", requestStage: "Request" }] });
  }

  private async start(headless: boolean, cookies?: Parameters<BrowserContext["addCookies"]>[0]): Promise<void> {
    try {
      await this.launch(headless, cookies);
    } catch (error) {
      if (error instanceof BrowserError) throw error;
      this.context = null;
      this.page = null;
      throw new BrowserError("failed", `${NOT_STARTED}: ${reasonOf(error)}`);
    }
  }

  /** A document about to be requested: the top-level page stays on its site. */
  private async paused(
    session: CDPSession,
    event: { requestId: string; frameId: string; request: { url: string } },
  ): Promise<void> {
    const url = event.request.url;
    const away =
      !this.options.anySite &&
      event.frameId === this.frame &&
      !this.shown &&
      this.site !== "" &&
      siteOf(url) !== this.site;
    try {
      if (away) {
        this.blocked = url;
        // No content: the page stays as it is instead of showing an error page.
        await session.send("Fetch.fulfillRequest", { requestId: event.requestId, responseCode: 204 });
      } else await session.send("Fetch.continueRequest", { requestId: event.requestId });
    } catch {
      // The page went away while its request was paused.
    }
  }

  private open_(): Page | null {
    const page = this.page;
    return page && !page.isClosed() && page.url() !== "" && page.url() !== "about:blank" ? page : null;
  }

  private required(): Page {
    const page = this.open_();
    if (!page) throw new BrowserError("no_page");
    return page;
  }

  /** No page open, once whatever the failed page was doing has ended. */
  private async blank(page: Page): Promise<void> {
    for (let attempt = 0; attempt < 3 && page.url() !== "about:blank"; attempt++) {
      await page.waitForLoadState("load", { timeout: SETTLE_SECONDS * 1000 }).catch(() => undefined);
      await page.goto("about:blank").catch(() => undefined);
    }
  }

  private async settle(page: Page): Promise<void> {
    await page.waitForTimeout(150);
    for (const [state, seconds] of [
      ["load", this.seconds],
      ["networkidle", SETTLE_SECONDS],
    ] as const) {
      await page.waitForLoadState(state, { timeout: seconds * 1000 }).catch(() => undefined);
    }
  }

  private async seen(page: Page): Promise<PageView> {
    const blocked = this.blocked;
    this.blocked = "";
    const text = outline(await page.ariaSnapshot({ mode: "ai" }));
    return { url: page.url(), title: await page.title(), text, blocked };
  }

  private async element(ref: string): Promise<Locator> {
    const page = this.required();
    if (!REF.test(ref)) throw new BrowserError("gone");
    const found = page.locator(`aria-ref=${ref}`);
    const count = await found.count().catch(() => 0);
    if (count !== 1) throw new BrowserError("gone");
    return found;
  }

  private async acted(page: Page, action: () => Promise<unknown>): Promise<PageView> {
    try {
      await action();
    } catch (error) {
      throw new BrowserError("failed", reasonOf(error));
    }
    await this.settle(page);
    return this.seen(page);
  }

  open(url: string): Promise<PageView> {
    return this.alone(async () => {
      if (!this.context) await this.start(!this.options.visible);
      const page = this.page!;
      this.site = siteOf(url);
      this.blocked = "";
      try {
        await page.goto(url, { waitUntil: "load" });
      } catch (error) {
        const blocked = this.blocked;
        this.blocked = "";
        await this.blank(page);
        if (blocked) return { url: "about:blank", title: "", text: "", blocked };
        throw new BrowserError("failed", reasonOf(error));
      }
      await this.settle(page);
      return this.seen(page);
    });
  }

  view(): Promise<PageView | null> {
    return this.alone(async () => {
      const page = this.open_();
      return page ? this.seen(page) : null;
    });
  }

  click(ref: string): Promise<PageView> {
    return this.alone(async () => {
      const found = await this.element(ref);
      return this.acted(this.required(), () => found.click());
    });
  }

  fill(ref: string, text: string, submit: boolean): Promise<PageView> {
    return this.alone(async () => {
      const found = await this.element(ref);
      const secret = await found.evaluate(isSecret);
      if (secret) throw new BrowserError("secret");
      return this.acted(this.required(), async () => {
        await found.fill(text);
        if (submit) await found.press("Enter");
      });
    });
  }

  select(ref: string, option: string): Promise<PageView> {
    return this.alone(async () => {
      const found = await this.element(ref);
      const page = this.required();
      try {
        await found.selectOption({ label: option }, { timeout: SETTLE_SECONDS * 1000 });
      } catch {
        throw new BrowserError("failed", `there is no option ${option}`);
      }
      await this.settle(page);
      return this.seen(page);
    });
  }

  press(key: string): Promise<PageView> {
    return this.alone(async () => {
      const page = this.required();
      return this.acted(page, () => page.keyboard.press(key));
    });
  }

  back(): Promise<PageView> {
    return this.alone(async () => {
      const page = this.required();
      let reply: unknown;
      try {
        reply = await page.goBack({ waitUntil: "load" });
      } catch (error) {
        throw new BrowserError("failed", reasonOf(error));
      }
      if (reply === null && !this.open_()) {
        await page.goForward({ waitUntil: "load" });
        throw new BrowserError("failed", "there is no earlier page");
      }
      await this.settle(page);
      return this.seen(page);
    });
  }

  private async relaunch(headless: boolean): Promise<void> {
    const url = this.open_()?.url() ?? "";
    let cookies: Parameters<BrowserContext["addCookies"]>[0] | undefined;
    try {
      cookies = (await this.context!.storageState()).cookies;
      await this.context!.close();
    } catch {
      cookies = undefined;
    }
    await this.start(headless, cookies);
    if (url) {
      this.site = siteOf(url);
      await this.page!.goto(url, { waitUntil: "load" }).catch(() => undefined);
    }
  }

  show(): Promise<void> {
    return this.alone(async () => {
      if (this.shown || !this.context) return;
      this.shown = true;
      if (!this.options.visible) await this.relaunch(false);
    });
  }

  hide(): Promise<PageView | null> {
    return this.alone(async () => {
      if (this.shown) {
        if (!this.options.visible) await this.relaunch(true);
        this.shown = false;
        this.blocked = "";
      }
      const page = this.open_();
      return page ? this.seen(page) : null;
    });
  }

  /** The page as the browser shows it now, as a JPEG. */
  picture(): Promise<Buffer | null> {
    return this.alone(async () => {
      const page = this.open_();
      return page ? page.screenshot({ type: "jpeg", quality: 60 }) : null;
    });
  }

  close(): Promise<void> {
    return this.alone(async () => {
      await this.context?.close().catch(() => undefined);
      this.context = null;
      this.page = null;
      await this.proxy.close();
      this.port = 0;
    });
  }
}
