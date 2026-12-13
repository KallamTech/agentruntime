// The Double Ratchet with header encryption (Signal's specification, §4) for messages that
// wait in a relay's mailbox (PEERS.md §8.1). A pair's session is seeded at pairing from a
// transcript of it; each message gets its own key and a random nonce, and its header is
// encrypted, so the relay sees neither the ratchet key nor the counters.

import crypto from "node:crypto";

import {
  b64,
  canonical,
  keyBytes,
  rawPublic,
  strictUnb64,
  unb64,
  wellFormed,
  x25519Private,
  x25519Public,
} from "./identity.js";

export const VERSION = "kare-ratchet-v1";
const RK_INFO = Buffer.from("kare-ratchet-root-v1");
const MESSAGE_INFO = Buffer.from("kare-ratchet-msg-v1");
export const MAX_SKIP = 1000;
export const MAX_SKIPPED = 1000;
/** A relay keeps mail this long, so a skipped key for mail still on its way lives as long. */
export const MAIL_SECONDS = 30 * 24 * 3600;
/** Skipped keys go once this many more DH steps were taken on mailbox mail (not on healing). */
export const MAX_STEPS = 5;
export const HEADER_BYTES = 40;
export const NONCE_BYTES = 12;
export const ENC_HEADER_BYTES = NONCE_BYTES + HEADER_BYTES + 16;

export class RatchetError extends Error {}

type Json = Record<string, unknown>;

/** A new X25519 private key, raw. */
export function generate(): Buffer {
  const key = crypto.generateKeyPairSync("x25519").privateKey;
  return (key.export({ type: "pkcs8", format: "der" }) as Buffer).subarray(-32);
}

export function publicOf(privateKey: Uint8Array): Buffer {
  return rawPublic(crypto.createPublicKey(x25519Private(privateKey)));
}

export function dh(privateKey: Uint8Array, publicKey: Uint8Array): Buffer {
  let shared: Buffer;
  try {
    shared = crypto.diffieHellman({ privateKey: x25519Private(privateKey), publicKey: x25519Public(publicKey) });
  } catch (error) {
    throw new RatchetError("bad ratchet key", { cause: error });
  }
  if (shared.every((b) => b === 0)) throw new RatchetError("bad ratchet key");
  return shared;
}

function hkdf(ikm: Uint8Array, salt: Uint8Array, info: Uint8Array, length: number): Buffer {
  return Buffer.from(crypto.hkdfSync("sha256", ikm, salt, info, length));
}

/** The pairing the session is bound to: A invited, B joined; keys are public. */
export function transcript(
  idA: string,
  keyA: Uint8Array,
  idB: string,
  keyB: Uint8Array,
  nonceA: Uint8Array,
  nonceB: Uint8Array,
  ratchetA: Uint8Array,
  ratchetB: Uint8Array,
): Buffer {
  return canonical({
    v: VERSION,
    a: idA,
    b: idB,
    ka: b64(keyA),
    kb: b64(keyB),
    na: b64(nonceA),
    nb: b64(nonceB),
    ra: b64(ratchetA),
    rb: b64(ratchetB),
  });
}

export type Secrets = [Buffer, Buffer, Buffer];

/** The root key and the two shared header keys (A's first sending one, B's next one). */
export function rootSecrets(
  ownPrivate: Uint8Array,
  theirPublic: Uint8Array,
  nonceA: Uint8Array,
  nonceB: Uint8Array,
  record: Uint8Array,
): Secrets {
  const info = crypto.createHash("sha256").update(record).digest();
  const out = hkdf(dh(ownPrivate, theirPublic), Buffer.concat([nonceA, nonceB]), info, 96);
  return [out.subarray(0, 32), out.subarray(32, 64), out.subarray(64)];
}

/** The next root key, a chain key and the next header key. */
export function kdfRk(rk: Uint8Array, dhOut: Uint8Array): Secrets {
  const out = hkdf(dhOut, rk, RK_INFO, 96);
  return [out.subarray(0, 32), out.subarray(32, 64), out.subarray(64)];
}

/** The next chain key and this message's key. */
export function kdfCk(ck: Uint8Array): [Buffer, Buffer] {
  const mac = (byte: number) =>
    crypto
      .createHmac("sha256", ck)
      .update(Buffer.from([byte]))
      .digest();
  return [mac(2), mac(1)];
}

export function messageKey(mk: Uint8Array): Buffer {
  return hkdf(mk, Buffer.alloc(0), MESSAGE_INFO, 32);
}

export function encodeHeader(publicKey: Uint8Array, pn: number, n: number): Buffer {
  const counts = Buffer.alloc(8);
  counts.writeUInt32BE(pn, 0);
  counts.writeUInt32BE(n, 4);
  return Buffer.concat([publicKey, counts]);
}

export function decodeHeader(header: Uint8Array): [Buffer, number, number] {
  if (header.length !== HEADER_BYTES) throw new RatchetError("malformed header");
  const data = Buffer.from(header);
  return [data.subarray(0, 32), data.readUInt32BE(32), data.readUInt32BE(36)];
}

function aeadSeal(key: Uint8Array, nonce: Uint8Array, plaintext: Uint8Array, ad: Uint8Array): Buffer {
  const cipher = crypto.createCipheriv("chacha20-poly1305", key, nonce, { authTagLength: 16 });
  cipher.setAAD(ad, { plaintextLength: plaintext.length });
  return Buffer.concat([cipher.update(plaintext), cipher.final(), cipher.getAuthTag()]);
}

function aeadOpen(key: Uint8Array, nonce: Uint8Array, ciphertext: Buffer, ad: Uint8Array): Buffer {
  if (ciphertext.length < 16 || nonce.length !== NONCE_BYTES) throw new RatchetError("cannot decrypt");
  const decipher = crypto.createDecipheriv("chacha20-poly1305", key, nonce, { authTagLength: 16 });
  decipher.setAAD(ad, { plaintextLength: ciphertext.length - 16 });
  decipher.setAuthTag(ciphertext.subarray(-16));
  return Buffer.concat([decipher.update(ciphertext.subarray(0, -16)), decipher.final()]);
}

export function hencrypt(hk: Uint8Array, header: Uint8Array, nonce: Uint8Array): Buffer {
  return Buffer.concat([nonce, aeadSeal(hk, nonce, header, Buffer.alloc(0))]);
}

export function hdecrypt(hk: Buffer | null, encHeader: Buffer): Buffer | null {
  if (hk === null || encHeader.length !== ENC_HEADER_BYTES) return null;
  try {
    return aeadOpen(hk, encHeader.subarray(0, NONCE_BYTES), encHeader.subarray(NONCE_BYTES), Buffer.alloc(0));
  } catch {
    return null;
  }
}

const opt = (value: Buffer | null) => (value === null ? null : b64(value));
const unopt = (value: unknown) => (value === null || value === undefined ? null : unb64(String(value)));

export interface RatchetState {
  dhs: string;
  dhr: string | null;
  rk: string;
  cks: string | null;
  ckr: string | null;
  hks: string | null;
  hkr: string | null;
  nhks: string | null;
  nhkr: string | null;
  ns: number;
  nr: number;
  pn: number;
  steps: number;
  stepped_at: number;
  skipped: [string, number, string, number, number][];
}

export interface RatchetOptions {
  generate?: () => Buffer;
  random?: (n: number) => Buffer;
  clock?: () => number;
  /** Seconds a skipped key is kept. */
  maxAge?: number;
}

interface Skipped {
  hk: Buffer;
  n: number;
  mk: Buffer;
  at: number;
  step: number;
}

/** One side of a pair's session. `generate` makes ratchet keys, `random` nonces and `clock`
 * times (tests script them); skipped keys older than `maxAge` are dropped. */
export class Ratchet {
  dhs: Buffer = Buffer.alloc(0);
  dhr: Buffer | null = null;
  rk: Buffer = Buffer.alloc(0);
  cks: Buffer | null = null;
  ckr: Buffer | null = null;
  hks: Buffer | null = null;
  hkr: Buffer | null = null;
  nhks: Buffer | null = null;
  nhkr: Buffer | null = null;
  ns = 0;
  nr = 0;
  pn = 0;
  /** Receiving DH steps taken on mailbox mail (a `kare/Ratchet`'s, `heal`, don't count, so
   * healing alone never ages out the keys of mail still on its way), and when the last DH step
   * of any kind was (Unix seconds). */
  steps = 0;
  steppedAt = 0;
  /** Skipped message keys by `<b64 header key>:<n>`, oldest first. */
  skipped = new Map<string, Skipped>();
  readonly generate: () => Buffer;
  readonly random: (n: number) => Buffer;
  readonly clock: () => number;
  readonly maxAge: number;

  constructor(options: RatchetOptions = {}) {
    this.generate = options.generate ?? generate;
    this.random = options.random ?? ((n) => crypto.randomBytes(n));
    this.clock = options.clock ?? (() => Date.now() / 1000);
    this.maxAge = options.maxAge ?? MAIL_SECONDS;
  }

  /** The inviting device: it sends first, with its pairing ratchet key. */
  static firstSender(
    secrets: Secrets,
    ownPrivate: Uint8Array,
    theirPublic: Uint8Array,
    options: RatchetOptions = {},
  ): Ratchet {
    const [sk, hka, nhkb] = secrets;
    const r = new Ratchet(options);
    r.dhs = Buffer.from(ownPrivate);
    r.dhr = Buffer.from(theirPublic);
    [r.rk, r.cks, r.nhks] = kdfRk(sk, dh(ownPrivate, theirPublic));
    r.hks = Buffer.from(hka);
    r.nhkr = Buffer.from(nhkb);
    r.steppedAt = r.clock();
    return r;
  }

  /** The joining device: it takes the step a header from `theirPublic` would cause, so it can
   * send at once too. */
  static firstReceiver(
    secrets: Secrets,
    ownPrivate: Uint8Array,
    theirPublic: Uint8Array,
    options: RatchetOptions = {},
  ): Ratchet {
    const [sk, hka, nhkb] = secrets;
    const r = new Ratchet(options);
    r.dhs = Buffer.from(ownPrivate);
    r.rk = Buffer.from(sk);
    r.nhks = Buffer.from(nhkb);
    r.nhkr = Buffer.from(hka);
    r.dhRatchet(Buffer.from(theirPublic));
    return r;
  }

  /** `[encrypted header, nonce, ciphertext]`. */
  encrypt(plaintext: Uint8Array): [Buffer, Buffer, Buffer] {
    if (this.cks === null || this.hks === null) throw new RatchetError("no sending chain");
    const [cks, mk] = kdfCk(this.cks);
    this.cks = cks;
    const header = encodeHeader(publicOf(this.dhs), this.pn, this.ns);
    this.ns += 1;
    const encHeader = hencrypt(this.hks, header, this.random(NONCE_BYTES));
    const nonce = this.random(NONCE_BYTES);
    return [encHeader, nonce, aeadSeal(messageKey(mk), nonce, plaintext, Buffer.concat([encHeader, nonce]))];
  }

  /** The plaintext; on any failure the session stays as it was. */
  decrypt(encHeader: Uint8Array, nonce: Uint8Array, ciphertext: Uint8Array, heal = false): Buffer {
    const saved = this.toJson();
    try {
      return this.open(Buffer.from(encHeader), Buffer.from(nonce), Buffer.from(ciphertext), heal);
    } catch (error) {
      this.load(saved);
      if (error instanceof RatchetError) throw error;
      throw new RatchetError("cannot decrypt", { cause: error });
    }
  }

  private openWith(mk: Buffer, encHeader: Buffer, nonce: Buffer, ciphertext: Buffer): Buffer {
    return aeadOpen(messageKey(mk), nonce, ciphertext, Buffer.concat([encHeader, nonce]));
  }

  private open(encHeader: Buffer, nonce: Buffer, ciphertext: Buffer, heal: boolean): Buffer {
    this.prune();
    const tried = new Map<string, Buffer | null>();
    for (const [id, entry] of this.skipped) {
      const hk = b64(entry.hk);
      if (!tried.has(hk)) tried.set(hk, hdecrypt(entry.hk, encHeader));
      const header = tried.get(hk)!;
      if (header !== null && decodeHeader(header)[2] === entry.n) {
        this.skipped.delete(id);
        return this.openWith(entry.mk, encHeader, nonce, ciphertext);
      }
    }
    let header = hdecrypt(this.hkr, encHeader);
    const step = header === null;
    if (step) {
      header = hdecrypt(this.nhkr, encHeader);
      if (header === null) throw new RatchetError("cannot decrypt the header");
    }
    const [publicKey, pn, n] = decodeHeader(header!);
    if (step) {
      this.skip(pn);
      this.dhRatchet(publicKey, !heal);
    }
    this.skip(n);
    const [ckr, mk] = kdfCk(this.ckr!);
    this.ckr = ckr;
    this.nr += 1;
    return this.openWith(mk, encHeader, nonce, ciphertext);
  }

  /** Skipped keys go after `maxAge`, and once `MAX_STEPS` mailbox DH steps old. */
  prune(): void {
    const now = this.clock();
    for (const [id, entry] of this.skipped) {
      if (now - entry.at > this.maxAge || this.steps - entry.step >= MAX_STEPS) this.skipped.delete(id);
    }
  }

  private skip(until: number): void {
    if (this.nr + MAX_SKIP < until) throw new RatchetError("too many skipped messages");
    if (this.ckr === null) return;
    while (this.nr < until) {
      const [ckr, mk] = kdfCk(this.ckr);
      this.ckr = ckr;
      this.skipped.set(`${b64(this.hkr!)}:${this.nr}`, {
        hk: this.hkr!,
        n: this.nr,
        mk,
        at: this.clock(),
        step: this.steps,
      });
      this.nr += 1;
      while (this.skipped.size > MAX_SKIPPED) this.skipped.delete(this.skipped.keys().next().value!);
    }
  }

  private dhRatchet(publicKey: Buffer, count = true): void {
    this.pn = this.ns;
    this.ns = 0;
    this.nr = 0;
    this.hks = this.nhks;
    this.hkr = this.nhkr;
    this.dhr = publicKey;
    [this.rk, this.ckr, this.nhkr] = kdfRk(this.rk, dh(this.dhs, this.dhr));
    this.dhs = this.generate();
    [this.rk, this.cks, this.nhks] = kdfRk(this.rk, dh(this.dhs, this.dhr));
    if (count) this.steps += 1;
    this.steppedAt = this.clock();
    this.prune();
  }

  toJson(): RatchetState {
    return {
      dhs: b64(this.dhs),
      dhr: opt(this.dhr),
      rk: b64(this.rk),
      cks: opt(this.cks),
      ckr: opt(this.ckr),
      hks: opt(this.hks),
      hkr: opt(this.hkr),
      nhks: opt(this.nhks),
      nhkr: opt(this.nhkr),
      ns: this.ns,
      nr: this.nr,
      pn: this.pn,
      steps: this.steps,
      stepped_at: this.steppedAt,
      skipped: [...this.skipped.values()].map((e) => [b64(e.hk), e.n, b64(e.mk), e.at, e.step]),
    };
  }

  load(data: RatchetState): void {
    this.dhs = unb64(data.dhs);
    this.dhr = unopt(data.dhr);
    this.rk = unb64(data.rk);
    this.cks = unopt(data.cks);
    this.ckr = unopt(data.ckr);
    this.hks = unopt(data.hks);
    this.hkr = unopt(data.hkr);
    this.nhks = unopt(data.nhks);
    this.nhkr = unopt(data.nhkr);
    this.ns = data.ns;
    this.nr = data.nr;
    this.pn = data.pn;
    this.steps = data.steps;
    this.steppedAt = data.stepped_at;
    this.skipped = new Map(
      data.skipped.map(([hk, n, mk, at, step]) => [`${hk}:${n}`, { hk: unb64(hk), n, mk: unb64(mk), at, step }]),
    );
  }

  static fromJson(data: RatchetState, options: RatchetOptions = {}): Ratchet {
    const r = new Ratchet(options);
    r.load(data);
    return r;
  }
}

export interface Envelope {
  h: string;
  n: string;
  ct: string;
}

/** A mailbox envelope `{h, n, ct}` for `body`; advances `ratchet`. */
export function seal(
  ratchet: Ratchet,
  sender: string,
  recipient: string,
  id: string,
  at: number,
  body: Json,
): Envelope {
  const [h, n, ct] = ratchet.encrypt(canonical({ from: sender, to: recipient, id, at, body }));
  return { h: b64(h), n: b64(n), ct: b64(ct) };
}

/** The inner message of an envelope from `peer`; advances `ratchet` only when it checks out.
 * `heal`: it came as a `kare/Ratchet`. */
export function openEnvelope(ratchet: Ratchet, me: string, peer: string, envelope: unknown, heal = false): Json {
  if (typeof envelope !== "object" || envelope === null || Array.isArray(envelope)) {
    throw new RatchetError("malformed envelope");
  }
  const env = envelope as Json;
  let header: Buffer, nonce: Buffer, ciphertext: Buffer;
  try {
    header = strictUnb64(env.h);
    nonce = strictUnb64(env.n);
    ciphertext = strictUnb64(env.ct);
  } catch (error) {
    throw new RatchetError("malformed envelope", { cause: error });
  }
  const saved = ratchet.toJson();
  const plaintext = ratchet.decrypt(header, nonce, ciphertext, heal);
  let inner: unknown = null;
  try {
    inner = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(plaintext));
  } catch {
    inner = null;
  }
  const record = inner as Json;
  if (
    typeof inner !== "object" ||
    inner === null ||
    Array.isArray(inner) ||
    Object.keys(record).sort().join() !== "at,body,from,id,to" ||
    !["from", "to", "id"].every((k) => typeof record[k] === "string" && wellFormed(record[k] as string)) ||
    !Number.isSafeInteger(record.at) ||
    typeof record.body !== "object" ||
    record.body === null ||
    Array.isArray(record.body) ||
    record.from !== peer ||
    record.to !== me
  ) {
    ratchet.load(saved);
    throw new RatchetError("the message is not from this session's peer to this device");
  }
  return record;
}

export function newToken(): Buffer {
  return crypto.randomBytes(32);
}

/** The b64 SHA-256 a relay keeps of a b64 delivery token. */
export function tokenHash(token: string): string {
  return b64(crypto.createHash("sha256").update(keyBytes(token)).digest());
}
