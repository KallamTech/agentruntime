// Device identity: an Ed25519 key; its id is the key's SHA-256.

import crypto, { type KeyObject } from "node:crypto";

import { pyJsonDumps } from "../py.js";

const ED25519_PKCS8 = Buffer.from("302e020100300506032b657004220420", "hex");
const X25519_PKCS8 = Buffer.from("302e020100300506032b656e04220420", "hex");
const ED25519_SPKI = Buffer.from("302a300506032b6570032100", "hex");
const X25519_SPKI = Buffer.from("302a300506032b656e032100", "hex");

export function b64(data: Uint8Array): string {
  return Buffer.from(data).toString("base64url");
}

export function unb64(text: string): Buffer {
  return Buffer.from(text, "base64url");
}

/** `text` decoded only if it is canonical base64url (Node's decoder skips junk silently). */
export function strictUnb64(text: unknown): Buffer {
  if (typeof text !== "string") throw new Error("not base64");
  const data = Buffer.from(text, "base64url");
  if (b64(data) !== text) throw new Error("not canonical base64");
  return data;
}

/** An Ed25519 signature as a peer sent it: 64 bytes, 86 characters of canonical base64url. */
export function signatureBytes(text: unknown): Buffer {
  if (typeof text !== "string" || text.length !== 86) throw new Error("not a signature");
  return strictUnb64(text);
}

/** A raw 32-byte key as a peer sent it. */
export function keyBytes(text: unknown): Buffer {
  const data = strictUnb64(text);
  if (data.length !== 32) throw new Error("not a key");
  return data;
}

/** A 32-byte key (or token) as a peer sent it, or "" when it isn't one. */
export function checkedKey(text: unknown): string {
  try {
    return b64(keyBytes(text));
  } catch {
    return "";
  }
}

/** The bytes a signature covers: JSON with sorted keys and no spaces, as Python writes it. */
export function canonical(value: unknown): Buffer {
  return Buffer.from(pyJsonDumps(value, { sortKeys: true, ensureAscii: false, separators: [",", ":"] }));
}

// Python's str.isspace(): what `str.split()` splits on.
const PY_SPACE = new Set([
  ...Array.from({ length: 5 }, (_, i) => 9 + i),
  ...Array.from({ length: 4 }, (_, i) => 0x1c + i),
  0x20,
  0x85,
  0xa0,
  0x1680,
  ...Array.from({ length: 11 }, (_, i) => 0x2000 + i),
  0x2028,
  0x2029,
  0x202f,
  0x205f,
  0x3000,
]);

/** Peer-written text shown in a prompt: one line, so it can't add sections of its own, and
 * without control or format characters (bidi overrides, zero-width marks) that could
 * disguise it. */
export function oneLine(text: unknown, limit: number): string {
  const words: string[] = [];
  let word = "";
  for (const char of String(text).replace(/\p{Cf}/gu, "")) {
    if (PY_SPACE.has(char.codePointAt(0)!) || /\p{Cc}/u.test(char)) {
      if (word) words.push(word);
      word = "";
    } else word += char;
  }
  if (word) words.push(word);
  return [...words.join(" ")].slice(0, limit).join("");
}

const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/** No lone surrogates: only such text has a UTF-8 form, which Python needs to sign or check it. */
export function wellFormed(text: string): boolean {
  return !LONE_SURROGATE.test(text);
}

/** A device's id: the SHA-256 of its raw Ed25519 public key, in hex. */
export function peerId(publicKey: Uint8Array): string {
  return crypto.createHash("sha256").update(publicKey).digest("hex");
}

export function rawPublic(key: KeyObject): Buffer {
  return (key.export({ type: "spki", format: "der" }) as Buffer).subarray(-32);
}

function rawPrivate(key: KeyObject): Buffer {
  return (key.export({ type: "pkcs8", format: "der" }) as Buffer).subarray(-32);
}

export function ed25519Public(raw: Uint8Array): KeyObject {
  return crypto.createPublicKey({ key: Buffer.concat([ED25519_SPKI, raw]), format: "der", type: "spki" });
}

export function x25519Public(raw: Uint8Array): KeyObject {
  return crypto.createPublicKey({ key: Buffer.concat([X25519_SPKI, raw]), format: "der", type: "spki" });
}

export function x25519Private(raw: Uint8Array): KeyObject {
  return crypto.createPrivateKey({ key: Buffer.concat([X25519_PKCS8, raw]), format: "der", type: "pkcs8" });
}

export function verify(publicKey: Uint8Array, signature: Uint8Array, data: Uint8Array): boolean {
  try {
    return publicKey.length === 32 && crypto.verify(null, data, ed25519Public(publicKey), signature);
  } catch {
    return false;
  }
}

export class Identity {
  constructor(
    readonly name: string,
    readonly signing: KeyObject,
  ) {}

  static generate(name: string): Identity {
    return new Identity(name, crypto.generateKeyPairSync("ed25519").privateKey);
  }

  static fromJson(data: Record<string, unknown>): Identity {
    return new Identity(
      String(data.name),
      crypto.createPrivateKey({
        key: Buffer.concat([ED25519_PKCS8, unb64(String(data.ed25519))]),
        format: "der",
        type: "pkcs8",
      }),
    );
  }

  toJson(): Record<string, string> {
    return { name: this.name, ed25519: b64(rawPrivate(this.signing)) };
  }

  get publicKey(): Buffer {
    return rawPublic(crypto.createPublicKey(this.signing));
  }

  get id(): string {
    return peerId(this.publicKey);
  }

  sign(data: Uint8Array): Buffer {
    return crypto.sign(null, data, this.signing);
  }

  /** A self-signed TLS certificate over the signing key, and the key, as PEM. */
  certificatePem(): [string, string] {
    const der = selfSigned(this);
    const cert = `-----BEGIN CERTIFICATE-----\n${der
      .toString("base64")
      .replace(/.{64}/g, "$&\n")
      .replace(/\n?$/, "\n")}-----END CERTIFICATE-----\n`;
    return [cert, this.signing.export({ type: "pkcs8", format: "pem" }) as string];
  }
}

// --------------------------------------------------------------- DER, by hand

function tlv(tag: number, ...content: Buffer[]): Buffer {
  const body = Buffer.concat(content);
  const n = body.length;
  let length: Buffer;
  if (n < 0x80) length = Buffer.from([n]);
  else {
    const bytes: number[] = [];
    for (let v = n; v > 0; v >>= 8) bytes.unshift(v & 0xff);
    length = Buffer.from([0x80 | bytes.length, ...bytes]);
  }
  return Buffer.concat([Buffer.from([tag]), length, body]);
}

function derTime(date: Date): Buffer {
  const iso = date.toISOString().replace(/[-:T]/g, "").slice(0, 14);
  return date.getUTCFullYear() < 2050 ? tlv(0x17, Buffer.from(`${iso.slice(2)}Z`)) : tlv(0x18, Buffer.from(`${iso}Z`));
}

const ED25519_ALGORITHM = tlv(0x30, tlv(0x06, Buffer.from([0x2b, 0x65, 0x70])));
const NAME = tlv(
  0x30,
  tlv(0x31, tlv(0x30, tlv(0x06, Buffer.from([0x55, 0x04, 0x03])), tlv(0x0c, Buffer.from("kare-peer")))),
);

function selfSigned(identity: Identity): Buffer {
  const serial = crypto.randomBytes(16);
  serial[0] = (serial[0]! & 0x7f) | 0x01;
  const now = Date.now();
  const tbs = tlv(
    0x30,
    tlv(0xa0, tlv(0x02, Buffer.from([2]))),
    tlv(0x02, serial),
    ED25519_ALGORITHM,
    NAME,
    tlv(0x30, derTime(new Date(now - 86_400_000)), derTime(new Date(now + 3650 * 86_400_000))),
    NAME,
    crypto.createPublicKey(identity.signing).export({ type: "spki", format: "der" }) as Buffer,
  );
  const signature = crypto.sign(null, tbs, identity.signing);
  return tlv(0x30, tbs, ED25519_ALGORITHM, tlv(0x03, Buffer.from([0]), signature));
}

/** The raw Ed25519 public key of a certificate; throws for any other key. */
export function certificateKey(cert: crypto.X509Certificate): Buffer {
  if (cert.publicKey.asymmetricKeyType !== "ed25519") throw new Error("not an Ed25519 certificate");
  return rawPublic(cert.publicKey);
}

/** The six digits both users compare when pairing; `a` is the device that invited. */
export function checkNumber(idA: string, idB: string, nonceA: Uint8Array, nonceB: Uint8Array): string {
  const digest = crypto
    .createHash("sha256")
    .update(Buffer.concat([Buffer.from(`kare-check-v1\n${idA}\n${idB}\n`), nonceA, nonceB]))
    .digest();
  return String(digest.readUInt32BE(0) % 1_000_000).padStart(6, "0");
}

const SAFETY_VERSION = 0;
const SAFETY_ITERATIONS = 5200;

function safetyDigits(publicKey: Uint8Array, deviceId: string): string {
  const version = Buffer.alloc(2);
  version.writeUInt16BE(SAFETY_VERSION);
  let digest = Buffer.concat([version, publicKey, Buffer.from(deviceId)]);
  for (let i = 0; i < SAFETY_ITERATIONS; i += 1) {
    digest = crypto.createHash("sha512").update(digest).update(publicKey).digest();
  }
  let out = "";
  for (let i = 0; i < 30; i += 5) out += String(digest.readUIntBE(i, 5) % 100_000).padStart(5, "0");
  return out;
}

/** The 60 digits two paired devices both show (Signal's numeric fingerprint), in 12 groups
 * of 5; the same whichever device computes it. */
export function safetyNumber(keyA: Uint8Array, keyB: Uint8Array): string {
  const digits = [keyA, keyB]
    .map((k) => safetyDigits(k, peerId(k)))
    .sort()
    .join("");
  return digits.match(/.{5}/g)!.join(" ");
}
