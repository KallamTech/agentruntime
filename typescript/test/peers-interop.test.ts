import { type ChildProcess, spawn } from "node:child_process";
import crypto from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { z } from "zod";

import { createAgentRuntime } from "../src/graph.js";
import type { EngineTool } from "../src/host.js";
import { ModularTools, moduleOf } from "../src/modules.js";
import { entryValid, newRoom, roomValid, signEntry, signRoom } from "../src/peers/board.js";
import { tag } from "../src/peers/discovery.js";
import { b64, canonical, checkNumber, Identity, safetyNumber } from "../src/peers/identity.js";
import {
  COMPLETED,
  type ContactRequest,
  type Pairing,
  type Peer,
  PeerNode,
  type PeerNodeOptions,
  PeerStore,
  PeerStoreError,
  peersModule,
  Ratchet,
  seal,
  tokenHash,
} from "../src/peers/index.js";
import { certificatePin, relayAuthMessage, relayPost } from "../src/peers/relay.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { ASK_USER } from "../src/tools/index.js";
import { FIXTURES, PYTHON } from "./support/python.js";

type Json = Record<string, unknown>;

class PythonPeer {
  private next = 0;
  private waiting = new Map<number, [(v: unknown) => void, (e: Error) => void]>();
  readonly child: ChildProcess;
  stderr = "";

  constructor() {
    this.child = spawn(`${PYTHON} '${resolve(FIXTURES, "python_peers.py")}'`, {
      shell: true,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.child.stderr!.on("data", (chunk: Buffer) => (this.stderr += chunk.toString()));
    createInterface({ input: this.child.stdout! }).on("line", (line) => {
      const message = JSON.parse(line) as { id: number; ok?: unknown; error?: string };
      const [ok, fail] = this.waiting.get(message.id) ?? [];
      this.waiting.delete(message.id);
      if (message.error !== undefined) fail?.(new Error(message.error));
      else ok?.(message.ok);
    });
  }

  call<T = unknown>(cmd: string, args: Json = {}): Promise<T> {
    this.next += 1;
    const id = this.next;
    return new Promise<T>((ok, fail) => {
      this.waiting.set(id, [ok as (v: unknown) => void, fail]);
      this.child.stdin!.write(JSON.stringify({ id, cmd, ...args }) + "\n");
    });
  }

  async close(): Promise<void> {
    await this.call("stop").catch(() => undefined);
    this.child.stdin!.end();
    this.child.kill();
  }
}

const search = tool(({ topic }: { topic: string }) => `[Document 1, Page 3] The ${topic} is the 2024 lease.`, {
  name: "search",
  description: "Search the documents.",
  schema: z.object({ topic: z.string() }),
}) as unknown as EngineTool;

const checks: string[] = [];
const pairings: Pairing[] = [];
const started: PeerNode[] = [];
const pythons: PythonPeer[] = [];

afterEach(async () => {
  await Promise.allSettled(started.splice(0).map((n) => n.stop()));
  await Promise.allSettled(pythons.splice(0).map((p) => p.close()));
});

async function until<T>(condition: () => T | Promise<T>, seconds = 20): Promise<NonNullable<T>> {
  const deadline = Date.now() + seconds * 1000;
  while (Date.now() < deadline) {
    const value = await condition();
    if (value) return value as NonNullable<T>;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error("timed out");
}

const folder = () => mkdtempSync(join(tmpdir(), "agentruntime-interop-"));

async function tsNode(name: string, options: Partial<PeerNodeOptions> = {}): Promise<PeerNode> {
  const node = new PeerNode(join(folder(), name), {
    name,
    listen: "127.0.0.1:0",
    confirmPairing: async (check, pairing) => (checks.push(check), pairings.push(pairing), true),
    approve: async () => "allow",
    modules: { docs: moduleOf("docs", [search]) },
    ...options,
    limits: { retryMaxSeconds: 0.2, syncSeconds: 0.2, mailboxAfterSeconds: 0.3 },
  });
  await node.start();
  started.push(node);
  return node;
}

async function pyNode(name: string, args: Json = {}): Promise<[PythonPeer, Json]> {
  const peer = new PythonPeer();
  pythons.push(peer);
  const info = await peer.call<Json>("start", { folder: join(folder(), name), name, ...args });
  return [peer, info];
}

/** A Python relay process over TLS, its self-signed (Ed25519) certificate pinned in the address,
 * or over WebSocket on loopback, as behind an ingress that ends TLS. */
async function relayProcess(dir: string, kind: "tls" | "ws" = "tls"): Promise<[ChildProcess, string]> {
  const [cert, key] = Identity.generate("relay").certificatePem();
  writeFileSync(join(dir, "relay-cert.pem"), cert);
  writeFileSync(join(dir, "relay-key.pem"), key, { mode: 0o600 });
  const pin = certificatePin(new crypto.X509Certificate(cert));
  const flags =
    kind === "tls"
      ? `--port 0 --tls-cert '${join(dir, "relay-cert.pem")}' --tls-key '${join(dir, "relay-key.pem")}'`
      : "--ws-port 0 --ws-path /peer-relay";
  const relay = spawn(`${PYTHON} -m agentruntime.peers --host 127.0.0.1 --data '${join(dir, "relay")}' ${flags}`, {
    shell: true,
    stdio: ["ignore", "ignore", "pipe"],
  });
  let text = "";
  relay.stderr!.on("data", (chunk: Buffer) => (text += chunk.toString()));
  const port = await until(() => /relay (?:WebSocket )?listening on .*?(\d+)\)/.exec(text)?.[1], 60);
  return [relay, kind === "tls" ? `tls://127.0.0.1:${port}#spki=${pin}` : `ws://127.0.0.1:${port}/peer-relay`];
}

describe.skipIf(!PYTHON)("peers interop with Python", () => {
  let fixed: PythonPeer;
  beforeAll(() => {
    fixed = new PythonPeer();
  });
  afterAll(async () => {
    fixed.child.stdin!.end();
    fixed.child.kill();
  });

  it("computes the same check numbers, tags, canonical JSON and relay auth text", async () => {
    const [na, nb] = [crypto.randomBytes(32), crypto.randomBytes(32)];
    expect(await fixed.call("check_number", { a: "aa", b: "bb", na: b64(na), nb: b64(nb) })).toBe(
      checkNumber("aa", "bb", na, nb),
    );
    const secret = crypto.randomBytes(32);
    expect(await fixed.call("tag", { secret: b64(secret), hour: 491_234 })).toBe(tag(secret, 491_234));
    const value = { z: [1, -2, { b: 'é ☕ \u0001   "q" \\' }], a: "日本", m: null, t: true, n: 1234567890123 };
    expect(await fixed.call("canonical", { value })).toBe(canonical(value).toString());
    expect(await fixed.call("relay_auth", { nonce: "N", kind: "post", target: "abc" })).toBe(
      relayAuthMessage("N", "post", "abc").toString(),
    );
  });

  it("validates each other's rooms and entries, and refuses tampered ones", async () => {
    const creator = Identity.generate("Créateur");
    const member = Identity.generate("Membre");
    const members = [{ id: member.id, name: "Membre ☕", key: b64(member.publicKey) }];
    const ours = newRoom(creator, "Smith v. Jones — été", members);
    expect(await fixed.call("room_valid", { doc: ours, key: b64(creator.publicKey) })).toBe(true);
    expect(await fixed.call("room_valid", { doc: { ...ours, name: "Other" }, key: b64(creator.publicKey) })).toBe(
      false,
    );
    const theirs = await fixed.call<Json>("new_room", { creator: creator.toJson(), name: "Café", members });
    expect(roomValid(theirs, creator.publicKey)).toBe(true);
    expect(roomValid({ ...theirs, version: 2 }, creator.publicKey)).toBe(false);
    const stolen = signRoom(member, { ...ours, version: 2 });
    expect(await fixed.call("room_valid", { doc: stolen, key: b64(creator.publicKey) })).toBe(false);
    const entry = signEntry(member, { room: ours.id, seq: 1, key: "liens", text: "Deux privilèges ☕", at: 1 });
    expect(await fixed.call("entry_valid", { entry, author: member.id, key: b64(member.publicKey) })).toBe(true);
    expect(
      await fixed.call("entry_valid", { entry: { ...entry, seq: 2 }, author: member.id, key: b64(member.publicKey) }),
    ).toBe(false);
    expect(entryValid(entry, new Map([[member.id, member.publicKey]]))).toBe(true);
  });

  it("pairs in both directions, and both sides agree on the safety number", async () => {
    checks.length = 0;
    pairings.length = 0;
    const alice = await tsNode("Alice");
    const [bob, bobInfo] = await pyNode("Bob");
    await bob.call("join", { code: alice.invite() });
    await until(() => String(bobInfo.id) in alice.peers);
    const bobChecks = await bob.call<string[]>("checks");
    expect(bobChecks).toEqual([checks[0]]);
    expect(pairings.at(-1)).toEqual({ id: bobInfo.id, name: "Bob", incoming: true, nearby: false });
    expect(await bob.call("pairings")).toEqual([{ id: alice.id, name: "Alice", incoming: false, nearby: false }]);
    expect(alice.peers[String(bobInfo.id)]!.post_token).toBeTruthy();
    expect(alice.ratchets[String(bobInfo.id)]).toBeTruthy();
    expect((await bob.call<Json>("peer", { peer: alice.id })).post_token).toBeTruthy();
    expect(await bob.call("safety", { peer: alice.id })).toBe(alice.safetyNumber(String(bobInfo.id)));
    const [k1, k2] = [Identity.generate("x").publicKey, Identity.generate("y").publicKey];
    expect(await fixed.call("safety_number", { a: b64(k1), b: b64(k2) })).toBe(safetyNumber(k2, k1));

    const carol = await tsNode("Carol");
    const code = await bob.call<string>("invite");
    await carol.join(code);
    expect(await bob.call<string[]>("peers")).toContain(carol.id);
    expect((await bob.call<string[]>("checks")).at(-1)).toBe(checks.at(-1));
    expect(await bob.call("safety", { peer: carol.id })).toBe(carol.safetyNumber(String(bobInfo.id)));
  });

  it("shows each other's presence across languages, once shared (PEERS.md §12)", async () => {
    const alice = await tsNode("Alice");
    const [bob, bobInfo] = await pyNode("Bob");
    const bobId = String(bobInfo.id);
    await bob.call("join", { code: alice.invite() });
    await until(() => bobId in alice.peers);
    await bob.call("set_presence", { status: "working", team: "Accounts" });
    await bob.call("share_presence", { peer: alice.id, on: true });
    await until(() => alice.presenceOf(bobId)?.status === "working");
    expect(alice.presenceOf(bobId)).toMatchObject({ status: "working", team: "Accounts" });
    alice.setPresence("waiting");
    alice.sharePresence(bobId, true);
    await until(async () => (await bob.call<Json | null>("presence_of", { peer: alice.id }))?.status === "waiting");
    expect(await bob.call<Json>("presence_of", { peer: alice.id })).toMatchObject({ status: "waiting", team: null });
    await bob.call("share_presence", { peer: alice.id, on: false });
    await until(() => alice.presenceOf(bobId) === null);
  });

  it("pairs with a visible device without a code, in both directions", async () => {
    checks.length = 0;
    const alice = await tsNode("Alice");
    const [bob, bobInfo] = await pyNode("Bob");
    const bobAddresses = bobInfo.addresses as string[];
    await expect(alice.pairNearby(String(bobInfo.id), bobAddresses)).rejects.toThrow("not accepting pairing requests");
    await bob.call("set_visible");
    await alice.pairNearby(String(bobInfo.id), bobAddresses);
    expect(await until(async () => (await bob.call<string[]>("peers")).includes(alice.id))).toBe(true);
    expect(await bob.call<string[]>("checks")).toEqual([checks.at(-1)]);
    expect(await bob.call("pairings")).toEqual([{ id: alice.id, name: "Alice", incoming: true, nearby: true }]);
    expect(pairings.at(-1)).toEqual({ id: bobInfo.id, name: "Bob", incoming: false, nearby: true });
    expect(await until(async () => !(await bob.call<boolean>("visible")))).toBe(true);
    const stored = await bob.call<Json>("peer", { peer: alice.id });
    expect(stored).toMatchObject({ discovery: b64(alice.discoveryKey) });
    expect(stored.post_token).toBeTruthy();
    expect(alice.peers[String(bobInfo.id)]!.post_token).toBeTruthy();
    expect(alice.peers[String(bobInfo.id)]!.discovery).toBeTruthy();

    const carol = await tsNode("Carol");
    await expect(bob.call("pair_nearby", { peer: carol.id, addresses: carol.addresses })).rejects.toThrow(
      "not accepting pairing requests",
    );
    carol.setVisible();
    expect(await bob.call("pair_nearby", { peer: carol.id, addresses: carol.addresses })).toBe(carol.id);
    await until(() => String(bobInfo.id) in carol.peers);
    expect((await bob.call<string[]>("checks")).at(-1)).toBe(checks.at(-1));
    expect(pairings.at(-1)).toEqual({ id: bobInfo.id, name: "Bob", incoming: true, nearby: true });
    expect((await bob.call<Pairing[]>("pairings")).at(-1)).toEqual({
      id: carol.id,
      name: "Carol",
      incoming: false,
      nearby: true,
    });
    expect(carol.visible).toBe(false);
    expect(carol.peers[String(bobInfo.id)]!.post_token).toBeTruthy();
    expect((await bob.call<Json>("peer", { peer: carol.id })).post_token).toBeTruthy();
    expect(await bob.call("safety", { peer: carol.id })).toBe(carol.safetyNumber(String(bobInfo.id)));
  });

  it("a Node agent asks a Python agent, and the reply starts a run", async () => {
    const model = new ScriptedChatModel({
      responses: [
        toolCall("ask_peer", "c1", { peer: "Bob", request: "Which lease governs?" }),
        new AIMessage("I asked Bob."),
        new AIMessage("Bob says 2024."),
      ],
    });
    const alice = await tsNode("Alice");
    alice.runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, new ModularTools([peersModule(alice)])),
    });
    const [bob] = await pyNode("Bob", {
      answers: [{ tool: "search", id: "s1", args: { topic: "lease" } }, { text: "The 2024 lease (page 3)." }],
    });
    await bob.call("join", { code: alice.invite() });
    await bob.call("grant", { peer: "Alice", modules: ["docs"] });
    const config = { configurable: { thread_id: "t1" } };
    for await (const _ of alice.runtime.stream({ messages: [new HumanMessage("Ask Bob.")] }, config)) void _;
    const history = await until(async () => {
      const values = (await alice.runtime!.getState(config)).values.messages as BaseMessage[];
      return values.at(-1)?.content === "Bob says 2024." ? values : null;
    });
    const reply = history.find((m) => ToolMessage.isInstance(m) && String(m.content).startsWith("[Reply from Bob"));
    expect(String(reply?.content)).toContain("The 2024 lease (page 3).");
  }, 60_000);

  it("a Python agent asks a Node agent, and the reply starts a run", async () => {
    const answerModel = new ScriptedChatModel({
      responses: [toolCall("search", "s1", { topic: "deed" }), new AIMessage("Recorded in 2019 (page 3).")],
    });
    const alice = await tsNode("Alice", { host: makeHost(answerModel, []) });
    const [bob] = await pyNode("Bob", {
      asks: [
        { tool: "ask_peer", id: "c1", args: { peer: "Alice", request: "When was the deed recorded?" } },
        { text: "I asked Alice." },
        { text: "Alice says 2019." },
      ],
    });
    await alice.join(await bob.call<string>("invite"));
    alice.setGrant("Bob", { modules: ["docs"], approve: "allow" });
    await bob.call("turn", { text: "Ask Alice about the deed." });
    const history = await until(async () => {
      const values = await bob.call<{ type: string; content: string }[]>("messages");
      return values.at(-1)?.content === "Alice says 2019." ? values : null;
    });
    expect(history.some((m) => m.type === "tool" && m.content.includes("Recorded in 2019 (page 3)."))).toBe(true);
    expect(String(answerModel.calls[0]![0]!.content)).toContain('the agent of "Bob"');
  }, 60_000);

  it("sends an escalated task's question to the asker and resumes with its answer, both ways", async () => {
    const asking = [{ tool: "ask_user", id: "q1", args: { question: "Which year?" } }, { text: "The 2024 lease." }];
    const alice = await tsNode("Alice", {
      host: makeHost(
        new ScriptedChatModel({
          responses: [toolCall("ask_user", "q1", { question: "Which year?" }), new AIMessage("The 2024 lease.")],
        }),
        [],
      ),
      modules: { ask: ASK_USER },
    });
    const [bob] = await pyNode("Bob", { answers: asking });
    await bob.call("join", { code: alice.invite() });
    await bob.call("grant", { peer: "Alice", modules: ["ask"], escalate: true });
    alice.setGrant("Bob", { modules: ["ask"], approve: "allow", escalate: true });

    const mine = await alice.ask("Bob", "Which lease?", { threadId: "t1" });
    await until(() => alice.asked[mine]!.question);
    expect(alice.asked[mine]!.question).toMatchObject({ prompt: "Which year?" });
    expect(alice.answerQuestion(mine, "2024")).toBe(true);
    await until(() => alice.asked[mine]!.state === COMPLETED);
    expect(alice.asked[mine]!.answer).toBe("The 2024 lease.");

    const theirs = await bob.call<string>("ask", { peer: "Alice", text: "Which lease?" });
    const asked = await until(async () => (await bob.call<Json>("asked", { request: theirs }))?.question as Json);
    expect(asked).toMatchObject({ prompt: "Which year?" });
    expect(await bob.call("answer_question", { request: theirs, answer: "2024" })).toBe(true);
    await until(async () => (await bob.call<Json>("asked", { request: theirs })).state === COMPLETED);
  }, 60_000);

  it.each(["tls", "ws"] as const)(
    "asks across languages through the Python relay (%s), both ways",
    async (kind) => {
      const [relay, address] = await relayProcess(folder(), kind);
      try {
        const model = new ScriptedChatModel({
          responses: [
            toolCall("ask_peer", "c1", { peer: "Bob", request: "Q1?" }),
            new AIMessage("Sent."),
            new AIMessage("Relayed from Python."),
          ],
        });
        const answerModel = new ScriptedChatModel({ responses: [new AIMessage("Node answer.")] });
        const alice = await tsNode("Alice", { relay: address, host: makeHost(answerModel, []) });
        alice.runtime = createAgentRuntime(new MemoryThreadStore(), {
          host: makeHost(model, new ModularTools([peersModule(alice)])),
        });
        const [bob] = await pyNode("Bob", {
          relay: address,
          answers: [{ text: "Python answer." }],
          asks: [
            { tool: "ask_peer", id: "c1", args: { peer: "Alice", request: "Q2?" } },
            { text: "Sent." },
            { text: "Relayed from Node." },
          ],
        });
        await bob.call("join", { code: alice.invite() });
        await bob.call("grant", { peer: "Alice", modules: ["docs"] });
        alice.setGrant("Bob", { approve: "allow" });
        alice.setAddresses("Bob", []);
        await bob.call("set_addresses", { peer: "Alice", addresses: [] });
        await until(async () => alice.relayFrames !== null && (await bob.call<boolean>("relayed")));

        const config = { configurable: { thread_id: "t1" } };
        for await (const _ of alice.runtime.stream({ messages: [new HumanMessage("Ask Bob.")] }, config)) void _;
        const history = await until(async () => {
          const values = (await alice.runtime!.getState(config)).values.messages as BaseMessage[];
          return values.at(-1)?.content === "Relayed from Python." ? values : null;
        });
        expect(history.some((m) => String(m.content).includes("Python answer."))).toBe(true);

        await bob.call("turn", { text: "Ask Alice." });
        const theirs = await until(async () => {
          const values = await bob.call<{ type: string; content: string }[]>("messages");
          return values.at(-1)?.content === "Relayed from Node." ? values : null;
        });
        expect(theirs.some((m) => m.content.includes("Node answer."))).toBe(true);
      } finally {
        relay.kill();
      }
    },
    90_000,
  );

  it("keeps a ratchet conversation across languages through the relay, out of order and with losses", async () => {
    const dir = folder();
    const [relay, address] = await relayProcess(dir);
    try {
      const replies: Json[] = [];
      const alice = await tsNode("Alice", {
        relay: address,
        onReply: async (record) => (replies.push(record), true),
      });
      const calls: Json[] = [];
      const rpc = (alice as unknown as { rpc: (p: string, m: string, a: Json) => Promise<unknown> }).rpc.bind(alice);
      (alice as unknown as { rpc: unknown }).rpc = (peer: string, method: string, params: Json) => (
        calls.push({ peer, method, params }),
        rpc(peer, method, params)
      );
      const bobFolder = join(folder(), "Bob");
      let [bob, bobInfo] = await pyNode("Bob", { relay: address, folder: bobFolder });
      const bobId = String(bobInfo.id);
      await bob.call("join", { code: alice.invite() });
      await until(
        async () => alice.relayFrames !== null && (await bob.call<boolean>("relayed")) && bobId in alice.peers,
      );

      const session = Ratchet.fromJson(alice.ratchets[bobId]!);
      const envelopes = [0, 1, 2, 3, 4].map((n) =>
        seal(session, alice.id, bobId, `ts-${n}`, Math.floor(Date.now() / 1000), {
          method: "test/Echo",
          params: { n },
        }),
      );
      alice.ratchets[bobId] = session.toJson();
      const token = alice.peers[bobId]!.post_token;
      await until(() =>
        relayPost(address, bobId, token, envelopes[3]!).then(
          () => true,
          () => false,
        ),
      );
      for (const n of [0, 4, 1]) await relayPost(address, bobId, token, envelopes[n]!);
      await expect(relayPost(address, bobId, b64(Buffer.alloc(32, 5)), envelopes[2]!)).rejects.toThrow("refused");
      const echoed = await until(async () => {
        const got = await bob.call<Json[]>("calls", { method: "test/Echo" });
        return got.length === 4 ? got : null;
      });
      expect(echoed.map((c) => (c.params as Json).n)).toEqual([3, 0, 4, 1]);
      expect(echoed.every((c) => c.peer === alice.id)).toBe(true);

      await bob.call("mail", { peer: alice.id, method: "test/Echo", count: 4, order: [2, 0, 3] });
      const theirs = await until(() => {
        const got = calls.filter((c) => c.method === "test/Echo");
        return got.length === 3 ? got : null;
      });
      expect(theirs.map((c) => (c.params as Json).n)).toEqual([2, 0, 3]);
      expect(theirs.every((c) => c.peer === bobId)).toBe(true);

      // The real outbox: Bob is offline, so the request waits in the mailbox under Bob's token.
      await bob.call("grant", { peer: "Alice", modules: ["docs"] });
      await bob.close();
      pythons.splice(pythons.indexOf(bob), 1);
      const request = await alice.ask("Bob", "Which lease governs?", { threadId: "t1" });
      await until(() => !alice.outbox.some((m) => m.method === "SendMessage"), 30);
      // The relay's database: one row, keyed by HMACs; no device id or token hash in the clear.
      const box = await fixed.call<Json[]>("relay_items", { db: join(dir, "relay", "relay.db") });
      expect(box).toHaveLength(1);
      expect(Object.keys(box[0]!).sort()).toEqual([
        "account",
        "at",
        "device",
        "envelope",
        "id",
        "sealed_token",
        "size",
        "token",
      ]);
      expect(Object.keys(box[0]!.envelope as Json).sort()).toEqual(["ct", "h", "n"]);
      for (const secret of [alice.id, bobId, tokenHash(alice.peers[bobId]!.post_token)]) {
        expect(JSON.stringify(box)).not.toContain(secret);
      }

      [bob, bobInfo] = await pyNode("Bob", {
        relay: address,
        folder: bobFolder,
        answers: [{ text: "The 2024 lease, from the mailbox." }],
      });
      expect(bobInfo.id).toBe(bobId);
      const record = await until(() => replies.find((r) => r.id === request), 30);
      expect(String(record.answer)).toBe("The 2024 lease, from the mailbox.");
    } finally {
      relay.kill();
    }
  }, 120_000);

  it("pairs by address and request through the relay both ways, and the ratchets match (PEERS.md §5.2)", async () => {
    const dir = folder();
    const [relay, address] = await relayProcess(dir);
    try {
      const shown: ContactRequest[] = [];
      const accepted: Peer[] = [];
      const alice = await tsNode("Alice", {
        relay: address,
        onContactRequest: (r) => shown.push(r),
        onAccepted: (p) => accepted.push(p),
      });
      const calls: Json[] = [];
      const rpc = (alice as unknown as { rpc: (p: string, m: string, a: Json) => Promise<unknown> }).rpc.bind(alice);
      (alice as unknown as { rpc: unknown }).rpc = (peer: string, method: string, params: Json) => (
        calls.push({ peer, method, params }),
        rpc(peer, method, params)
      );
      const [bob, bobInfo] = await pyNode("Bob", { relay: address });
      const bobId = String(bobInfo.id);
      await until(async () => alice.relayFrames !== null && (await bob.call<boolean>("relayed")));

      // Bob (Python) asks Alice (Node) by her address; she allows.
      const card = alice.address();
      await new Promise((r) => setTimeout(r, 300));
      const sent = await bob.call<Json>("request", { address: card, note: "Bob, from accounts ☕" });
      expect(sent.posted).toBe(true);
      await until(() => shown.length);
      expect([shown[0]!.peer, shown[0]!.name, shown[0]!.note]).toEqual([bobId, "Bob", "Bob, from accounts ☕"]);
      await alice.allow(shown[0]!);
      expect(await until(async () => (await bob.call<string[]>("accepted")).includes(alice.id))).toBe(true);
      expect(await bob.call("safety", { peer: alice.id })).toBe(alice.safetyNumber(bobId));
      // Mail both ways through the mailbox: Alice is the first sender, Bob the joining device.
      const session = Ratchet.fromJson(alice.ratchets[bobId]!);
      const echo = seal(session, alice.id, bobId, "ts-1", Math.floor(Date.now() / 1000), {
        method: "test/Echo",
        params: { n: 1 },
      });
      alice.ratchets[bobId] = session.toJson();
      await relayPost(address, bobId, alice.peers[bobId]!.post_token, echo);
      await until(async () => (await bob.call<Json[]>("calls", { method: "test/Echo" })).length === 1);
      await bob.call("mail", { peer: alice.id, method: "test/Echo", count: 1, order: [0] });
      await until(() => calls.some((c) => c.method === "test/Echo" && c.peer === bobId));

      // Alice (Node) asks Carol (Python) by Carol's address; Carol allows.
      const [carol, carolInfo] = await pyNode("Carol", { relay: address });
      const carolId = String(carolInfo.id);
      await until(async () => await carol.call<boolean>("relayed"));
      const carolCard = await carol.call<string>("address");
      expect(alice.parseAddress(carolCard).id).toBe(carolId);
      await new Promise((r) => setTimeout(r, 300));
      expect((await alice.request(carolCard, "Alice here")).posted).toBe(true);
      const waiting = await until(async () => (await carol.call<Json[]>("contact_requests"))[0]);
      expect([waiting.peer, waiting.note]).toEqual([alice.id, "Alice here"]);
      expect(await carol.call("allow", { request: waiting.id })).toBe(alice.id);
      await until(() => accepted.some((p) => p.id === carolId));
      expect(alice.peers[carolId]!.verified).toBe(false);
      expect(alice.outgoingRequests()).toEqual([]);
      await carol.call("mail", { peer: alice.id, method: "test/Echo", count: 1, order: [0] });
      await until(() => calls.some((c) => c.method === "test/Echo" && c.peer === carolId));
      const back = Ratchet.fromJson(alice.ratchets[carolId]!);
      const toCarol = seal(back, alice.id, carolId, "ts-2", Math.floor(Date.now() / 1000), {
        method: "test/Echo",
        params: { n: 2 },
      });
      alice.ratchets[carolId] = back.toJson();
      await relayPost(address, carolId, alice.peers[carolId]!.post_token, toCarol);
      await until(async () => (await carol.call<Json[]>("calls", { method: "test/Echo" })).length === 1);
    } finally {
      relay.kill();
    }
  }, 120_000);

  it.each(["tls", "ws"] as const)(
    "joins through the relay (%s) in the code when the inviter's addresses fail, both ways",
    async (kind) => {
      const dir = folder();
      const [relay, address] = await relayProcess(dir, kind);
      try {
        const alice = await tsNode("Alice", { relay: address });
        const [bob, bobInfo] = await pyNode("Bob", { relay: address });
        await until(async () => alice.relayFrames !== null && (await bob.call<boolean>("relayed")));
        alice.addresses = ["127.0.0.1:1"];
        expect(await bob.call("join", { code: alice.invite() })).toBe(alice.id);
        await until(() => String(bobInfo.id) in alice.peers);
        expect((await bob.call<Json>("peer", { peer: alice.id })).addresses).toEqual(["127.0.0.1:1"]);

        await bob.call("set_own_addresses", { addresses: ["127.0.0.1:1"] });
        const carol = await tsNode("Carol", { relay: address });
        const peer = await carol.join(await bob.call<string>("invite"));
        expect(peer.id).toBe(bobInfo.id);
        expect(await until(async () => (await bob.call<string[]>("peers")).includes(carol.id))).toBe(true);
        expect(carol.ratchets[String(bobInfo.id)]).toBeTruthy();
      } finally {
        relay.kill();
      }
    },
    60_000,
  );

  it("gives a Python relay's authorizer the Node device's token", async () => {
    const address = await fixed.call<string>("relay", { token: "good" });
    const good = await tsNode("Good", { relay: address, relayToken: async () => "good" });
    const bad = await tsNode("Bad", { relay: address, relayToken: async () => "bad" });
    await until(() => good.relayFrames);
    const calls = await until(async () => {
      const got = await fixed.call<string[][]>("relay_calls");
      return got.some((c) => c[1] === bad.id) ? got : null;
    });
    expect(calls).toContainEqual(["register", good.id, "good"]);
    expect(calls).toContainEqual(["register", bad.id, "bad"]);
    expect(bad.relayFrames).toBeNull();
  });

  it("re-authorizes a Node device's register stream with a fresh token, and drops it when refused", async () => {
    const relay = new PythonPeer();
    pythons.push(relay);
    const address = await relay.call<string>("relay", { token: "ok", reauth: 0.6 });
    let token = "ok-1";
    const alice = await tsNode("Alice", { relay: address, relayToken: async () => token });
    await until(() => alice.relayConnected);
    token = "ok-2";
    await until(async () => (await relay.call<string[][]>("relay_calls")).some((c) => c[2] === "ok-2"));
    expect(alice.relayConnected).toBe(true);
    token = "revoked";
    await until(() => !alice.relayConnected);
  });

  it("reads and writes each other's encrypted stores", async () => {
    const key = crypto.randomBytes(32);
    const where = join(folder(), "Bob");
    const [bob, bobInfo] = await pyNode("Bob", { folder: where, store_key: b64(key) });
    await bob.close();
    pythons.splice(pythons.indexOf(bob), 1);
    const again = new PeerNode(where, { name: "Bob", storeKey: key });
    expect(again.id).toBe(bobInfo.id);
    expect(() => new PeerNode(where, { name: "Bob", storeKey: crypto.randomBytes(32) })).toThrow(/key is wrong/);
    expect(() => new PeerNode(where, { name: "Bob" })).toThrow(PeerStoreError);

    const shared = folder();
    new PeerStore(shared, key).save("peers", { x: ["é ☕", 1] });
    expect(await fixed.call("store_load", { folder: shared, key: b64(key), name: "peers" })).toEqual({
      x: ["é ☕", 1],
    });
    await fixed.call("store_save", { folder: shared, key: b64(key), name: "rooms", value: { y: "日本" } });
    expect(new PeerStore(shared, key).load("rooms", null)).toEqual({ y: "日本" });
    await expect(
      fixed.call("store_load", { folder: shared, key: b64(crypto.randomBytes(32)), name: "rooms" }),
    ).rejects.toThrow("key is wrong");
  });

  it.skipIf(!process.env.AGENTRUNTIME_MDNS)(
    "finds each other by mDNS across languages (AGENTRUNTIME_MDNS=1)",
    async () => {
      const alice = await tsNode("Alice", { discovery: true });
      const [bob, bobInfo] = await pyNode("Bob", { discovery: true });
      await bob.call("join", { code: alice.invite() });
      await until(() => String(bobInfo.id) in alice.peers);
      alice.setAddresses("Bob", []);
      await bob.call("set_addresses", { peer: "Alice", addresses: [] });
      await until(() => alice.peers[String(bobInfo.id)]!.addresses.length, 45);
      // zeroconf's browser resolves a name once: a new announcement makes Python look again.
      const discovery = (alice as unknown as { discovery: { rename(): void; announce(): void } }).discovery;
      discovery.rename();
      discovery.announce();
      await until(async () => (await bob.call<string[]>("addresses", { peer: "Alice" })).length, 45);
    },
    120_000,
  );

  it.skipIf(!process.env.AGENTRUNTIME_MDNS)(
    "lists visible devices by mDNS across languages and pairs (AGENTRUNTIME_MDNS=1)",
    async () => {
      const alice = await tsNode("Alice", { discovery: true });
      const [bob, bobInfo] = await pyNode("Bob", { discovery: true });
      await bob.call("set_visible");
      const listed = await until(() => alice.nearby().find((d) => d.id === bobInfo.id), 30);
      expect(listed.name).toBe("Bob");
      alice.setVisible();
      const theirs = await until(
        async () => (await bob.call<{ id: string; name: string }[]>("nearby")).find((d) => d.id === alice.id),
        30,
      );
      expect(theirs.name).toBe("Alice");
      await alice.pairNearby(String(bobInfo.id));
      await until(async () => (await bob.call<string[]>("peers")).includes(alice.id));
      await bob.call("set_visible", { seconds: 0 });
      await until(() => !(String(bobInfo.id) in alice.found), 30);
      alice.setVisible(0);
      await until(async () => !(await bob.call<{ id: string }[]>("nearby")).some((d) => d.id === alice.id), 30);
    },
    120_000,
  );

  it("shares a board across both languages, through the room's creator", async () => {
    const alice = await tsNode("Alice");
    const carol = await tsNode("Carol");
    const [bob, bobInfo] = await pyNode("Bob");
    await bob.call("join", { code: alice.invite() });
    await carol.join(alice.invite());
    const room = alice.createRoom("Smith v. Jones", ["Bob", "Carol"]);
    await until(async () => (await bob.call<string[]>("rooms")).includes(room) && room in carol.boards);
    await bob.call("post", { room, key: "liens", text: "Deux privilèges, levés." });
    await until(() => carol.boards[room]!.render(carol.id).includes("Deux privilèges"));
    expect(carol.boards[room]!.render(carol.id)).toContain("- Bob · liens: Deux privilèges, levés.");
    await carol.post(room, "deed", "Recorded 2019.");
    await until(async () => String(await bob.call("render", { room })).includes("Carol · deed: Recorded 2019."));

    const theirRoom = await bob.call<string>("create_room", { name: "Python's room", members: ["Alice"] });
    await until(() => theirRoom in alice.boards);
    await alice.post(theirRoom, "k", "from Node");
    await until(async () => String(await bob.call("render", { room: theirRoom })).includes("Alice · k: from Node"));
    expect(alice.boards[theirRoom]!.doc.creator).toBe(bobInfo.id);
  }, 60_000);
});
