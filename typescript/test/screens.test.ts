import { type ChildProcess, execFile, spawn } from "node:child_process";
import { promisify } from "node:util";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { b64, Identity, unb64 } from "../src/peers/identity.js";
import {
  deviceSignedText,
  linkScreen,
  readScreenCode,
  ScreenHost,
  type ScreenLink,
  screenCode,
  screenKeys,
  screenPairProof,
  screenSignedText,
  Sealer,
} from "../src/peers/screens.js";
import { PYTHON } from "./support/python.js";

const VECTORS = resolve(import.meta.dirname, "../../conformance/peers/vectors.json");

describe("screens (PEERS.md §13)", () => {
  it("computes the shared vectors: the proof, the signed texts, the keys and a sealed message", () => {
    type Key =
      | "secret"
      | "device"
      | "screen"
      | "screen_eph"
      | "device_eph"
      | "shared"
      | "proof"
      | "device_text"
      | "screen_text"
      | "to_device"
      | "to_screen"
      | "sealed_first"
      | "sealed_second";
    const v = (JSON.parse(readFileSync(VECTORS, "utf8")) as { screens: Record<Key, string> }).screens;
    expect(screenPairProof(unb64(v.secret), v.device, v.screen, v.screen_eph)).toBe(v.proof);
    expect(deviceSignedText(v.device, v.screen, v.screen_eph, v.device_eph).toString()).toBe(v.device_text);
    expect(screenSignedText(v.device, v.screen, v.screen_eph, v.device_eph).toString()).toBe(v.screen_text);
    const [toDevice, toScreen] = screenKeys(unb64(v.shared), v.screen_eph, v.device_eph);
    expect([b64(toDevice), b64(toScreen)]).toEqual([v.to_device, v.to_screen]);
    const sealer = new Sealer(toDevice, "s2d");
    expect(sealer.seal({ t: "req", id: 1 })).toBe(v.sealed_first);
    expect(sealer.seal({ t: "req", id: 2 })).toBe(v.sealed_second);
    const opener = new Sealer(toDevice, "s2d");
    expect(opener.open(v.sealed_first)).toEqual({ t: "req", id: 1 });
    expect(() => new Sealer(toDevice, "d2s").open(v.sealed_first)).toThrow("failed its check");
  });

  it("reads a code, and refuses what isn't one", () => {
    const code = {
      n: "Ada's floor",
      id: "a".repeat(64),
      r: "wss://relay.example.com/peer-relay",
      t: b64(Buffer.alloc(32, 1)),
      s: b64(Buffer.alloc(32, 2)),
    };
    expect(readScreenCode(` ${screenCode(code)} `)).toEqual(code);
    expect(() => readScreenCode("KARE1.abc")).toThrow("not a screen code");
    expect(() => readScreenCode(screenCode({ ...code, id: "nope" }))).toThrow("not a screen code");
  });
});

const hosts: ScreenHost[] = [];
const relays: ChildProcess[] = [];
afterEach(async () => {
  await Promise.allSettled(hosts.splice(0).map((h) => h.stop()));
  for (const r of relays.splice(0)) r.kill();
});

async function until<T>(get: () => T | undefined | null | false, seconds = 20): Promise<T> {
  const end = Date.now() + seconds * 1000;
  for (;;) {
    const value = get();
    if (value) return value;
    if (Date.now() > end) throw new Error("timed out");
    await new Promise((r) => setTimeout(r, 50));
  }
}

async function relay(): Promise<string> {
  const dir = mkdtempSync(join(tmpdir(), "agentruntime-screens-"));
  writeFileSync(join(dir, "tokens"), "device-token\n");
  const child = spawn(
    `${PYTHON} -m agentruntime.peers --host 127.0.0.1 --port 0 --data '${join(dir, "data")}' --token-file '${join(dir, "tokens")}'`,
    { shell: true, stdio: ["ignore", "ignore", "pipe"] },
  );
  relays.push(child);
  let text = "";
  child.stderr!.on("data", (c: Buffer) => (text += c.toString()));
  const port = await until(() => /relay listening on .*?(\d+)\)/.exec(text)?.[1], 60);
  return `tcp://127.0.0.1:${port}`;
}

describe.skipIf(!PYTHON)("screens through a relay (Python relay)", () => {
  it("stops at once even when stopped while it is still connecting to the relay", async () => {
    const address = await relay();
    const host = new ScreenHost(mkdtempSync(join(tmpdir(), "agentruntime-screen-host-")), {
      name: "Ada's floor",
      relay: address,
      // Slow to give its token: stop() comes while it is still connecting.
      relayToken: () => new Promise((resolve) => setTimeout(() => resolve("device-token"), 300)),
      onLink: async () => undefined,
    });
    host.start();
    await new Promise((resolve) => setTimeout(resolve, 50));
    const stopped = host.stop().then(() => "stopped");
    const timeout = new Promise((resolve) => setTimeout(() => resolve("hung"), 5000));
    expect(await Promise.race([stopped, timeout])).toBe("stopped");
    expect(host.connected).toBe(false);
  });

  it("pairs a screen by its code, then links it again without one, end to end", async () => {
    const address = await relay();
    const dir = mkdtempSync(join(tmpdir(), "agentruntime-screen-host-"));
    const served: string[] = [];
    let changes = 0;
    const relayStates: string[] = [];
    const host = new ScreenHost(dir, {
      name: "Ada's floor",
      relay: address,
      relayToken: async () => "device-token",
      onChange: () => changes++,
      onRelay: (state) => relayStates.push(state),
      onLink: async (link: ScreenLink) => {
        for (;;) {
          const message = await link.recv();
          if (!message) return;
          served.push(String(message.text));
          await link.send({ t: "echo", text: String(message.text).toUpperCase() });
        }
      },
    });
    hosts.push(host);
    expect(host.relayState).toBe("connecting");
    host.start();
    await until(() => host.connected);
    expect(host.relayState).toBe("connected");
    expect(relayStates).toEqual(["connected"]);
    const phone = Identity.generate("Phone");
    const code = readScreenCode(host.invite());
    await new Promise((r) => setTimeout(r, 200));

    const first = await linkScreen(phone, { code }, "Ada's phone");
    expect(first.welcome).toEqual({ t: "welcome", name: "Ada's floor", paired: true });
    expect(host.screens()).toMatchObject([{ id: phone.id, name: "Ada's phone" }]);
    expect(changes).toBe(1);
    await first.link.send({ text: "hello" });
    expect(await first.link.recv(5)).toEqual({ t: "echo", text: "HELLO" });
    first.link.close();

    await new Promise((r) => setTimeout(r, 200));
    const again = await linkScreen(phone, { id: host.id, relay: address });
    expect(again.welcome).toMatchObject({ paired: false });
    await again.link.send({ text: "again" });
    expect(await again.link.recv(5)).toEqual({ t: "echo", text: "AGAIN" });
    again.link.close();
    expect(served).toEqual(["hello", "again"]);

    const thief = Identity.generate("Thief");
    await expect(linkScreen(thief, { code })).rejects.toThrow();
    const fresh = readScreenCode(host.invite());
    await new Promise((r) => setTimeout(r, 200));
    await expect(linkScreen(thief, { code: { ...fresh, s: b64(Buffer.alloc(32, 9)) } })).rejects.toThrow();
    await expect(linkScreen(thief, { id: host.id, relay: address })).rejects.toThrow();
    expect(host.screens().map((s) => s.id)).toEqual([phone.id]);

    expect(host.remove(phone.id)).toBe(true);
    await new Promise((r) => setTimeout(r, 200));
    await expect(linkScreen(phone, { id: host.id, relay: address })).rejects.toThrow();
  }, 90_000);

  it("links a Python screen to a Node device, end to end", async () => {
    const address = await relay();
    const dir = mkdtempSync(join(tmpdir(), "agentruntime-screen-host-"));
    const host = new ScreenHost(dir, {
      name: "Node floor",
      relay: address,
      relayToken: async () => "device-token",
      onLink: async (link) => {
        const message = await link.recv(10);
        if (message) await link.send({ t: "echo", text: `node saw ${String(message.text)}` });
      },
    });
    hosts.push(host);
    host.start();
    await until(() => host.connected);
    const code = host.invite();
    await new Promise((r) => setTimeout(r, 200));
    const script = [
      "import asyncio, json, sys",
      "from agentruntime.peers.identity import Identity",
      "from agentruntime.peers.screens import link_screen, read_screen_code",
      "async def main():",
      "    link, welcome = await link_screen(Identity.generate('Py'), code=read_screen_code(sys.argv[1]), name='Python phone')",
      "    await link.send({'text': 'hi'})",
      "    print(json.dumps({'welcome': welcome, 'echo': await link.recv(10)}))",
      "    link.close()",
      "asyncio.run(main())",
    ].join("\n");
    // Not execFileSync: this process's floor must keep answering while the Python screen runs.
    const { stdout: out } = await promisify(execFile)("sh", ["-c", `${PYTHON} -c "$0" "$1"`, script, code], {
      encoding: "utf8",
    });
    expect(JSON.parse(out.trim().split("\n").at(-1)!)).toEqual({
      welcome: { t: "welcome", name: "Node floor", paired: true },
      echo: { t: "echo", text: "node saw hi" },
    });
    expect(host.screens().map((s) => s.name)).toEqual(["Python phone"]);
  }, 90_000);

  it("closes a link whose messages fail their check", async () => {
    const address = await relay();
    const dir = mkdtempSync(join(tmpdir(), "agentruntime-screen-host-"));
    let ended = false;
    const host = new ScreenHost(dir, {
      name: "Floor",
      relay: address,
      relayToken: async () => "device-token",
      onLink: async (link) => {
        try {
          while (await link.recv()) {
            /* nothing */
          }
        } catch {
          /* a forged message */
        }
        ended = true;
      },
    });
    hosts.push(host);
    host.start();
    await until(() => host.connected);
    const code = readScreenCode(host.invite());
    await new Promise((r) => setTimeout(r, 200));
    const { link } = await linkScreen(Identity.generate("Phone"), { code });
    await (link as unknown as { frames: { send(v: unknown): Promise<void> } }).frames.send({
      c: b64(Buffer.alloc(40, 7)),
    });
    await until(() => ended);
  }, 90_000);
});

describe("a screen host's relay connection", () => {
  it("is told as it fails to be made, without touching the paired screens", async () => {
    const dir = mkdtempSync(join(tmpdir(), "agentruntime-screen-host-"));
    const states: string[] = [];
    let changes = 0;
    const host = new ScreenHost(dir, {
      name: "Ada's floor",
      relay: "tls://127.0.0.1:9#spki=" + "A".repeat(43),
      onLink: () => undefined,
      onChange: () => changes++,
      onRelay: (state) => states.push(state),
    });
    hosts.push(host);
    host.start();
    await until(() => host.relayState === "unreachable");
    expect(states).toEqual(["unreachable"]);
    expect(changes).toBe(0);
    await host.stop();
  });
});
