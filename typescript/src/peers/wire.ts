// Connections between devices: length-prefixed JSON frames over TLS 1.3 (PEERS.md §4).
// The reached device proves its key in the TLS handshake (its id is pinned); the
// connecting device signs the other's nonce inside the channel.

import crypto from "node:crypto";
import type net from "node:net";
import { Duplex } from "node:stream";
import tls from "node:tls";

import { b64, certificateKey, type Identity, keyBytes, peerId, signatureBytes, verify } from "./identity.js";

export const ALPN = "kare-peer/1";
export const MAX_FRAME = 4 * 1024 * 1024;
/** Frames before the other side is authenticated. */
export const MAX_HANDSHAKE_FRAME = 16 * 1024;
export const MAX_HANDSHAKES = 64;
/** Of those, from one address at once: one machine on the network can't take them all. */
export const MAX_HANDSHAKES_PER_ADDRESS = 4;
export const TIMEOUT = 15_000;

export class PeerError extends Error {}

/** The host gives no relay credential now: the relay is not dialled at all, so it learns
 * neither this device's address nor its id. */
export class NoRelayToken extends PeerError {}

/** Ratchet mail under an outgoing request's token that came before its accept (PEERS.md
 * §5.2): not acknowledged, and handled once the accept has come. */
export class MailHeld extends PeerError {}

export class RpcError extends PeerError {
  constructor(
    readonly code: number,
    readonly rpcMessage: string,
  ) {
    super(`${code}: ${rpcMessage}`);
  }
}

export type Json = Record<string, unknown>;

/** Frames over a stream. It reads only what each frame needs, so `detach` hands the
 * stream on with any later bytes (a relayed TLS handshake) still unread. */
export class Frames {
  private buffer = Buffer.alloc(0);
  private waiter: (() => void) | null = null;
  private ended: Error | null = null;
  private limit = MAX_FRAME;
  private readonly onData = (chunk: Buffer) => {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    // More than one frame's worth waiting: stop reading until it is taken.
    if (this.buffer.length > this.limit + 4) this.socket.pause();
    this.notify();
  };
  private readonly onEnd = () => {
    this.ended ??= new PeerError("the connection closed");
    this.notify();
  };
  private readonly onError = (error: Error) => {
    this.ended ??= error;
    this.notify();
  };

  constructor(readonly socket: Duplex) {
    socket.on("data", this.onData);
    socket.on("end", this.onEnd);
    socket.on("close", this.onEnd);
    socket.on("error", this.onError);
  }

  private notify(): void {
    const waiter = this.waiter;
    this.waiter = null;
    waiter?.();
  }

  private async take(n: number, deadline: number | null): Promise<Buffer> {
    if (this.buffer.length < n) {
      let timer: NodeJS.Timeout | undefined;
      try {
        await new Promise<void>((resolve, reject) => {
          if (deadline !== null) {
            const left = deadline - Date.now();
            if (left <= 0) return reject(new PeerError("timed out"));
            timer = setTimeout(() => reject(new PeerError("timed out")), left);
          }
          const check = () => {
            if (this.buffer.length >= n) resolve();
            else if (this.ended) reject(this.ended);
            else {
              this.waiter = check;
              this.socket.resume();
            }
          };
          check();
        });
      } finally {
        clearTimeout(timer);
        this.waiter = null;
      }
    }
    const out = this.buffer.subarray(0, n);
    this.buffer = this.buffer.subarray(n);
    if (this.buffer.length <= this.limit + 4) this.socket.resume();
    return out;
  }

  async recv(timeout: number | null = TIMEOUT, limit = MAX_FRAME): Promise<Json> {
    this.limit = limit;
    const deadline = timeout === null ? null : Date.now() + timeout;
    const size = (await this.take(4, deadline)).readUInt32BE(0);
    if (size > limit) throw new PeerError("frame too large");
    return JSON.parse((await this.take(size, deadline)).toString("utf8")) as Json;
  }

  send(value: unknown): Promise<void> {
    const data = Buffer.from(JSON.stringify(value));
    if (data.length > MAX_FRAME) return Promise.reject(new PeerError("frame too large"));
    const head = Buffer.alloc(4);
    head.writeUInt32BE(data.length);
    return new Promise((resolve, reject) =>
      this.socket.write(Buffer.concat([head, data]), (error) => (error ? reject(error) : resolve())),
    );
  }

  /** The stream with the unread bytes in front, for a TLS session over it. */
  detach(): Duplex {
    this.socket.off("data", this.onData);
    this.socket.off("end", this.onEnd);
    this.socket.off("close", this.onEnd);
    this.socket.off("error", this.onError);
    return withPrefix(this.socket, this.buffer);
  }

  close(): void {
    this.socket.destroy();
  }
}

function withPrefix(socket: Duplex, prefix: Buffer): Duplex {
  const duplex = new Duplex({
    read() {
      socket.resume();
    },
    write(chunk, _encoding, callback) {
      socket.write(chunk, callback);
    },
    final(callback) {
      socket.end(callback);
    },
    destroy(error, callback) {
      socket.destroy(error ?? undefined);
      callback(error);
    },
  });
  if (prefix.length) duplex.push(prefix);
  socket.on("data", (chunk: Buffer) => {
    if (!duplex.push(chunk)) socket.pause();
  });
  socket.on("end", () => duplex.push(null));
  socket.on("close", () => duplex.destroy());
  socket.on("error", (error) => duplex.destroy(error));
  return duplex;
}

export function authMessage(serverId: string, nonce: string): Buffer {
  return Buffer.from(`kare-peer-auth-v1\n${serverId}\n${nonce}`);
}

export function pairProof(secret: Uint8Array, joinerId: string, nonce: string): string {
  return b64(crypto.createHmac("sha256", secret).update(`kare-pair-v1\n${joinerId}\n${nonce}`).digest());
}

export function serverOptions(identity: Identity): tls.TlsOptions {
  const [cert, key] = identity.certificatePem();
  return { cert, key, minVersion: "TLSv1.3", ALPNProtocols: [ALPN] };
}

export function tlsPeerKey(socket: tls.TLSSocket): Buffer {
  const cert = socket.getPeerX509Certificate();
  if (!cert) throw new PeerError("no certificate");
  return certificateKey(cert);
}

export function tlsPeerId(socket: tls.TLSSocket): string {
  return peerId(tlsPeerKey(socket));
}

export function splitAddress(address: string): [string, number] {
  const at = address.lastIndexOf(":");
  return [address.slice(0, at).replace(/^\[|\]$/g, ""), Number(address.slice(at + 1))];
}

function withTimeout<T>(promise: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: NodeJS.Timeout;
  return Promise.race([
    promise,
    new Promise<T>((_, reject) => {
      timer = setTimeout(() => reject(new PeerError(`${what} timed out`)), ms);
    }),
  ]).finally(() => clearTimeout(timer));
}

/** The TLS client side over `socket` (a relayed stream), or to `address`. */
export function startTlsClient(
  options: { socket?: Duplex; address?: string },
  timeout = TIMEOUT,
): Promise<tls.TLSSocket> {
  const common: tls.ConnectionOptions = {
    rejectUnauthorized: false,
    minVersion: "TLSv1.3",
    ALPNProtocols: [ALPN],
    servername: "kare-peer",
  };
  let socket: tls.TLSSocket;
  if (options.socket) socket = tls.connect({ ...common, socket: options.socket });
  else {
    const [host, port] = splitAddress(options.address!);
    socket = tls.connect({ ...common, host, port });
  }
  return withTimeout(
    new Promise<tls.TLSSocket>((resolve, reject) => {
      socket.once("secureConnect", () =>
        socket.alpnProtocol === ALPN ? resolve(socket) : reject(new PeerError("not an AgentRuntime peer")),
      );
      socket.once("error", reject);
    }),
    timeout,
    "connecting",
  ).catch((error) => {
    socket.destroy();
    throw error;
  });
}

/** The TLS server side over a stream a relay linked. */
export function startTlsServer(stream: Duplex, options: tls.TlsOptions): Promise<tls.TLSSocket> {
  const socket = new tls.TLSSocket(stream as net.Socket, {
    isServer: true,
    secureContext: tls.createSecureContext(options),
    ALPNProtocols: [ALPN],
  });
  return withTimeout(
    new Promise<tls.TLSSocket>((resolve, reject) => {
      socket.once("secure", () =>
        socket.alpnProtocol === ALPN ? resolve(socket) : reject(new PeerError("not an AgentRuntime peer")),
      );
      socket.once("error", reject);
    }),
    TIMEOUT,
    "TLS",
  ).catch((error) => {
    socket.destroy();
    throw error;
  });
}

/** An authenticated connection to a peer; the side that connected makes the calls. */
export class Link {
  private next = 0;

  constructor(
    readonly frames: Frames,
    readonly peer: string,
  ) {}

  async call(method: string, params: Json, timeout = TIMEOUT): Promise<unknown> {
    this.next += 1;
    await this.frames.send({ jsonrpc: "2.0", id: this.next, method, params });
    const reply = await this.frames.recv(timeout);
    if ("error" in reply) {
      const error = (reply.error ?? {}) as Json;
      throw new RpcError(Number(error.code ?? -32000), String(error.message ?? ""));
    }
    return reply.result;
  }

  close(): void {
    this.frames.close();
  }
}

/** The connecting side's handshake on an open TLS stream; returns the server's hello. */
export async function authenticate(
  frames: Frames,
  socket: tls.TLSSocket,
  me: Identity,
  expect: string,
  extra?: Json,
  addresses?: string[],
): Promise<Json> {
  if (tlsPeerId(socket) !== expect) throw new PeerError("the device's key is not the one paired");
  const hello = await frames.recv();
  if (hello.type !== "hello" || hello.id !== expect) throw new PeerError("unexpected hello");
  const nonce = String(hello.nonce ?? "");
  await frames.send({
    type: extra ? "pair" : "auth",
    id: me.id,
    key: b64(me.publicKey),
    sig: b64(me.sign(authMessage(expect, nonce))),
    ...(addresses?.length ? { addresses: [...addresses] } : {}),
    ...(extra ?? {}),
  });
  return hello;
}

export type Opener = (address: string) => Promise<tls.TLSSocket>;

/** An authenticated link to the device `expect` at `address`; `addresses` are this device's own,
 * sent so the other side can call back. */
export async function connect(
  me: Identity,
  address: string,
  expect: string,
  opener?: Opener,
  addresses?: string[],
): Promise<Link> {
  const socket = await (opener ? opener(address) : startTlsClient({ address }));
  const frames = new Frames(socket);
  try {
    await authenticate(frames, socket, me, expect, undefined, addresses);
    const answer = await frames.recv();
    if (answer.type !== "ok") throw new PeerError(String(answer.error ?? "refused"));
  } catch (error) {
    frames.close();
    throw error;
  }
  return new Link(frames, expect);
}

/** The reached side's handshake; returns the connecting device's verified `auth` or
 * `pair` frame and the nonce. An `auth` frame from an unpaired key is refused. */
export async function accept(
  frames: Frames,
  me: Identity,
  isPaired: (id: string, key: Buffer) => boolean,
): Promise<[Json, string]> {
  const nonce = b64(crypto.randomBytes(32));
  await frames.send({ type: "hello", id: me.id, nonce });
  const frame = await frames.recv(TIMEOUT, MAX_HANDSHAKE_FRAME);
  if (typeof frame !== "object" || frame === null || Array.isArray(frame)) throw new PeerError("authentication failed");
  let valid = false;
  let key: Buffer = Buffer.alloc(0);
  try {
    key = keyBytes(frame.key);
    valid =
      ["auth", "pair"].includes(String(frame.type)) &&
      peerId(key) === frame.id &&
      verify(key, signatureBytes(frame.sig), authMessage(me.id, nonce));
  } catch {
    valid = false;
  }
  if (!valid) {
    await frames.send({ type: "error", error: "authentication failed" });
    throw new PeerError("authentication failed");
  }
  if (frame.type === "auth" && !isPaired(String(frame.id), key)) {
    await frames.send({ type: "error", error: "not paired" });
    throw new PeerError(`unpaired device ${String(frame.id).slice(0, 12)}`);
  }
  return [frame, nonce];
}

/** Answer JSON-RPC requests from `peer` until it hangs up. */
export async function serveRpc(
  frames: Frames,
  peer: string,
  handle: (peer: string, method: string, params: Json) => Promise<unknown>,
): Promise<void> {
  for (;;) {
    let request: Json;
    try {
      request = await frames.recv(300_000);
    } catch {
      return;
    }
    const id = request.id ?? null;
    let reply: Json;
    try {
      const result = await handle(peer, String(request.method), (request.params ?? {}) as Json);
      reply = { jsonrpc: "2.0", id, result };
    } catch (error) {
      reply =
        error instanceof RpcError
          ? { jsonrpc: "2.0", id, error: { code: error.code, message: error.rpcMessage } }
          : { jsonrpc: "2.0", id, error: { code: -32603, message: (error as Error)?.name ?? "Error" } };
    }
    await frames.send(reply);
  }
}
