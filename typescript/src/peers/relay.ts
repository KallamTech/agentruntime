// The device side of an AgentRuntime relay (PEERS.md §8). The relay itself is Python's
// `python -m agentruntime.peers`. It speaks TLS (`tls://host:port`, checked against the system's trust
// store or pinned with `#spki=<b64>`), or WebSocket behind an HTTPS ingress (`wss://host/path`,
// needs the optional `ws` package); `tcp://` and `ws://` are for tests and local use.

import crypto from "node:crypto";
import net from "node:net";
import tls from "node:tls";
import { Duplex } from "node:stream";

import type { WebSocket } from "ws";

import { log } from "../log.js";
import { b64, type Identity, keyBytes, unb64 } from "./identity.js";
import type { Envelope } from "./ratchet.js";
import { Frames, MailHeld, PeerError, splitAddress, startTlsClient, startTlsServer, TIMEOUT } from "./wire.js";

export const PROTOCOL = "kare-relay/1";
const LINK_SECONDS = 10_000;
/** WebSocket messages carry the stream in pieces of at most this; a larger one closes it. */
export const WS_CHUNK = 64 * 1024;
/** A side that heard nothing for this long pings; it closes after `WS_MISSED_PONGS` unanswered. */
export const WS_PING_MS = 30_000;
export const WS_MISSED_PONGS = 2;

export function relayAuthMessage(nonce: string, kind: string, target: string): Buffer {
  return Buffer.from(`kare-relay-auth-v1\n${nonce}\n${kind}\n${target}`);
}

function target(frame: Record<string, unknown>): string {
  if (frame.type === "connect") return String(frame.to ?? "");
  if (frame.type === "accept") return String(frame.link ?? "");
  return "";
}

export interface RelayAddress {
  scheme: "tls" | "tcp" | "wss" | "ws";
  host: string;
  port: number;
  pin: Buffer | null;
  path: string;
}

/** `tls://host:port[#spki=<b64>]`, `wss://host[:port][/path]`, or `tcp://host:port` and
 * `ws://host[:port][/path]` on loopback only; throws otherwise. */
export function parseRelay(address: string): RelayAddress {
  const ws = /^(wss?):\/\//.exec(String(address));
  if (ws) return parseWs(ws[1] as "wss" | "ws", String(address));
  const match = /^(tls|tcp):\/\/([^#]+)(?:#(.*))?$/.exec(String(address));
  if (!match) throw new Error(`a relay address is tls://host:port, wss://host/path or tcp://host:port: '${address}'`);
  const scheme = match[1] as "tls" | "tcp";
  let pin: Buffer | null = null;
  if (match[3] !== undefined) {
    if (scheme !== "tls" || !match[3].startsWith("spki=")) {
      throw new Error(`a relay pin is #spki=<b64>, on tls:// only: '${address}'`);
    }
    pin = keyBytes(match[3].slice("spki=".length));
  }
  const [host, port] = splitAddress(match[2]!);
  if (!host || !(port > 0 && port < 65536)) throw new Error(`not a relay address: '${address}'`);
  if (scheme === "tcp" && !loopback(host)) throw new Error(`plain TCP relays are refused off loopback: '${address}'`);
  return { scheme, host, port, pin, path: "/" };
}

function parseWs(scheme: "wss" | "ws", address: string): RelayAddress {
  if (/[#?@]/.test(address.slice(scheme.length + 3))) {
    throw new Error(`a WebSocket relay address is ${scheme}://host[:port][/path]: '${address}'`);
  }
  let url: URL;
  try {
    url = new URL(address);
  } catch {
    throw new Error(`not a relay address: '${address}'`);
  }
  const host = url.hostname.replace(/^\[|\]$/g, "");
  const port = url.port ? Number(url.port) : scheme === "wss" ? 443 : 80;
  if (!host || !(port > 0 && port < 65536)) throw new Error(`not a relay address: '${address}'`);
  if (scheme === "ws" && !loopback(host))
    throw new Error(`plain WebSocket relays are refused off loopback: '${address}'`);
  return { scheme, host, port, pin: null, path: url.pathname || "/" };
}

function loopback(host: string): boolean {
  if (host === "localhost") return true;
  if (net.isIPv4(host)) return host.startsWith("127.");
  return net.isIPv6(host) && (host === "::1" || host === "0:0:0:0:0:0:0:1");
}

/** The `#spki=` pin of a certificate: the SHA-256 of its public key, so it holds across
 * renewals that keep the key. */
export function certificatePin(cert: crypto.X509Certificate): string {
  return b64(
    crypto
      .createHash("sha256")
      .update(cert.publicKey.export({ type: "spki", format: "der" }))
      .digest(),
  );
}

function trusted(): string[] | undefined {
  const system = (tls as unknown as { getCACertificates?: (type: string) => string[] }).getCACertificates;
  return system ? [...new Set([...tls.rootCertificates, ...system("system")])] : undefined;
}

async function dial(relay: RelayAddress): Promise<Duplex> {
  if (relay.scheme === "wss" || relay.scheme === "ws") return dialWs(relay);
  const socket =
    relay.scheme === "tcp"
      ? net.connect({ host: relay.host, port: relay.port })
      : tls.connect({
          host: relay.host,
          port: relay.port,
          servername: net.isIP(relay.host) ? undefined : relay.host,
          minVersion: "TLSv1.2",
          rejectUnauthorized: relay.pin === null,
          ca: relay.pin === null ? trusted() : undefined,
        });
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      socket.destroy();
      reject(new PeerError("relay timed out"));
    }, TIMEOUT);
    socket.once(relay.scheme === "tcp" ? "connect" : "secureConnect", () => {
      clearTimeout(timer);
      resolve();
    });
    socket.once("error", (error) => {
      clearTimeout(timer);
      reject(error);
    });
  });
  if (relay.pin !== null) {
    const cert = (socket as tls.TLSSocket).getPeerX509Certificate();
    if (!cert || !unb64(certificatePin(cert)).equals(relay.pin)) {
      socket.destroy();
      throw new PeerError("the relay's key is not the pinned one");
    }
  }
  return socket;
}

async function dialWs(relay: RelayAddress): Promise<Duplex> {
  let WebSocketClass: typeof WebSocket;
  try {
    ({ WebSocket: WebSocketClass } = await import("ws"));
  } catch {
    throw new Error("a WebSocket relay needs the optional 'ws' package: npm install ws");
  }
  const host = net.isIPv6(relay.host) ? `[${relay.host}]` : relay.host;
  const ws = new WebSocketClass(`${relay.scheme}://${host}:${relay.port}${relay.path}`, {
    perMessageDeflate: false,
    maxPayload: WS_CHUNK,
    handshakeTimeout: TIMEOUT,
    minVersion: "TLSv1.2",
    ca: relay.scheme === "wss" ? trusted() : undefined,
  });
  // Before the upgrade completes: the relay's hello can arrive with the upgrade's response.
  const stream = wsStream(ws);
  // Until it opens, a failure reaches the caller as the rejection below.
  const quiet = () => undefined;
  stream.on("error", quiet);
  try {
    await new Promise<void>((resolve, reject) => {
      ws.once("open", () => resolve());
      ws.once("unexpected-response", (_request, response) => {
        ws.terminate();
        reject(new PeerError(`the relay refused the WebSocket: HTTP ${response.statusCode}`));
      });
      ws.once("error", reject);
    });
  } catch (error) {
    stream.destroy();
    throw error;
  }
  stream.off("error", quiet);
  return stream;
}

/** A stream over `ws`: each binary message carries the stream's next bytes, as TCP would
 * (PEERS.md §8). Pings once nothing has come in for `pingMs`, so an ingress keeps an idle
 * connection, and closes after `WS_MISSED_PONGS` pings in a row went unanswered. */
export function wsStream(ws: WebSocket, pingMs = WS_PING_MS): Duplex {
  let heard = Date.now();
  let missed = 0;
  const timer = setInterval(() => {
    if (ws.readyState !== ws.OPEN || Date.now() - heard < pingMs) {
      missed = 0;
      return;
    }
    if (missed >= WS_MISSED_PONGS) {
      ws.close(1011, "keepalive ping timeout");
      return;
    }
    missed += 1;
    ws.ping();
  }, pingMs);
  timer.unref();
  const stream = new Duplex({
    read() {
      ws.resume();
    },
    write(chunk: Buffer, _encoding, callback) {
      if (!chunk.length) return callback();
      for (let at = 0; at < chunk.length; at += WS_CHUNK) {
        const last = at + WS_CHUNK >= chunk.length;
        ws.send(chunk.subarray(at, at + WS_CHUNK), { binary: true }, last ? callback : undefined);
      }
    },
    final(callback) {
      ws.close(1000);
      callback();
    },
    destroy(error, callback) {
      clearInterval(timer);
      if (ws.readyState === ws.OPEN) ws.close(1000);
      callback(error);
    },
  });
  ws.on("message", (data: Buffer, binary: boolean) => {
    if (!binary) {
      ws.close(1003);
      return;
    }
    heard = Date.now();
    if (!stream.push(data)) ws.pause();
  });
  ws.on("pong", () => (missed = 0));
  ws.on("close", () => {
    clearInterval(timer);
    stream.push(null);
    stream.destroy();
  });
  ws.on("error", (error) => stream.destroy(error));
  return stream;
}

async function hello(address: string): Promise<[Frames, string]> {
  const frames = new Frames(await dial(parseRelay(address)));
  try {
    const first = await frames.recv();
    if (first.type !== "hello" || first.protocol !== PROTOCOL) throw new PeerError("not an AgentRuntime relay");
    return [frames, String(first.nonce)];
  } catch (error) {
    frames.close();
    throw error;
  }
}

export async function relayHello(
  me: Identity,
  address: string,
  frame: Record<string, unknown>,
  token: string | null = null,
): Promise<[Frames, Record<string, unknown>]> {
  const [frames, nonce] = await hello(address);
  try {
    await frames.send({
      ...frame,
      id: me.id,
      key: b64(me.publicKey),
      sig: b64(me.sign(relayAuthMessage(nonce, String(frame.type), target(frame)))),
      ...(token ? { token } : {}),
    });
    const answer = await frames.recv(LINK_SECONDS + TIMEOUT);
    if (answer.type !== "ok" && answer.type !== "linked") throw new PeerError(String(answer.error ?? "relay refused"));
    return [frames, answer];
  } catch (error) {
    frames.close();
    throw error;
  }
}

/** A TLS stream to `target` through the relay (this side is the TLS client). */
export async function relayOpen(
  me: Identity,
  address: string,
  target: string,
  token: string | null = null,
): Promise<tls.TLSSocket> {
  const [frames] = await relayHello(me, address, { type: "connect", to: target }, token);
  return startTlsClient({ socket: frames.detach() });
}

/** Register `me` once and hang up: the relay answered and took the access token. */
export async function relayCheck(me: Identity, address: string, token: string | null = null): Promise<void> {
  const [frames] = await relayHello(me, address, { type: "register" }, token);
  frames.close();
}

/** Leave `envelope` for `to`, presenting the delivery token it gave this device. The relay
 * checks the token before it takes the envelope. */
export async function relayPost(
  address: string,
  to: string,
  token: string,
  envelope: Envelope | Record<string, unknown>,
): Promise<void> {
  const [frames] = await hello(address);
  try {
    await frames.send({ type: "post", to, token });
    let answer = await frames.recv();
    if (answer.type !== "send") throw new PeerError(String(answer.error ?? "relay refused"));
    await frames.send(envelope);
    answer = await frames.recv();
    if (answer.type !== "ok") throw new PeerError(String(answer.error ?? "relay refused"));
  } finally {
    frames.close();
  }
}

export interface RelayHost {
  identity: Identity;
  relay: string | null;
  relayToken: (() => Promise<string | null>) | null;
  tlsOptions: tls.TlsOptions;
  relayFrames: Frames | null;
  relayAccess(): Promise<string | null>;
  rotateTokens(): string[];
  pushTokens(): void;
  /** `item` is the relay's id for it, for mail acknowledged later (held, PEERS.md §5.2). */
  receiveMail(token: string, envelope: unknown, item?: unknown): Promise<void>;
  handleSocket(socket: tls.TLSSocket, via?: "relay"): Promise<void>;
  /** A host that takes relayed links as raw bytes, without TLS (screens, PEERS.md §13). */
  handleLink?(stream: Duplex): Promise<void>;
  spawn(promise: Promise<unknown>): void;
}

/** Hold `node`'s control connection: take relayed links and mailbox messages, and give the
 * relay a fresh access token before it asks again. */
export async function relayRegister(node: RelayHost): Promise<void> {
  const token = await node.relayAccess();
  node.rotateTokens();
  const [frames, ok] = await relayHello(node.identity, node.relay!, { type: "register" }, token);
  node.relayFrames = frames;
  node.pushTokens();
  let renew: NodeJS.Timeout | null = null;
  if (typeof ok.reauth === "number" && ok.reauth > 0 && node.relayToken) {
    renew = setInterval(
      () =>
        void node
          .relayAccess()
          .then((fresh) => frames.send({ type: "auth", token: fresh }))
          .catch((error) => {
            log.debug(`peers: relay re-authorisation ended the connection: ${String(error)}`);
            frames.close();
          }),
      (ok.reauth * 1000) / 2,
    );
    renew.unref();
  }
  try {
    for (;;) {
      const frame = await frames.recv(null);
      if (frame.type === "incoming") node.spawn(acceptLink(node, String(frame.link)));
      else if (frame.type === "mail") {
        const ids: unknown[] = [];
        for (const item of (frame.items as Record<string, unknown>[] | undefined) ?? []) {
          if (typeof item !== "object" || item === null) continue;
          try {
            await node.receiveMail(String(item.token), item.envelope, item.id);
          } catch (error) {
            // Not acknowledged: the relay offers it again. Mail held for a request's accept is
            // acknowledged once that has come.
            if (error instanceof MailHeld) log.debug(`peers: ${error.message}`);
            else log.warn(`peers: a mailbox message could not be handled: ${String(error)}`);
            continue;
          }
          ids.push(item.id);
        }
        await frames.send({ type: "ack", ids });
      }
    }
  } finally {
    if (renew) clearInterval(renew);
    frames.close();
  }
}

async function acceptLink(node: RelayHost, link: string): Promise<void> {
  let socket: tls.TLSSocket;
  try {
    const [frames] = await relayHello(node.identity, node.relay!, { type: "accept", link }, await node.relayAccess());
    await frames.send({ type: "ready" });
    if (node.handleLink) {
      await node.handleLink(frames.detach());
      return;
    }
    socket = await startTlsServer(frames.detach(), node.tlsOptions);
  } catch {
    return;
  }
  await node.handleSocket(socket, "relay");
}
