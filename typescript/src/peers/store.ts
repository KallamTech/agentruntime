// A device's peer state: JSON files in one folder, each written atomically, and encrypted
// when the host gives a store key (PEERS.md §3.1). With a key, every write takes the next store
// generation, bound into the file; a host that keeps the latest generation outside the store
// (`generation`) has an older copy of the store, or of one file, refused.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import { b64, Identity, unb64 } from "./identity.js";

export class PeerStoreError extends Error {}

const MANIFEST = "generation";

/** The host's copy of the store generation, kept outside the store. */
export interface StoreGeneration {
  get(): number | null;
  set(generation: number): void;
}

const ad = (name: string, generation: number) => Buffer.from(`${name}\n${generation}`);

/** The generation (8 bytes, big-endian), a random nonce, then ChaCha20-Poly1305 over `data`
 * with the file name and the generation as associated data. */
export function encryptFile(key: Uint8Array, name: string, data: Uint8Array, generation = 0): Buffer {
  const head = Buffer.alloc(8);
  head.writeBigUInt64BE(BigInt(generation));
  const nonce = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("chacha20-poly1305", key, nonce, { authTagLength: 16 });
  cipher.setAAD(ad(name, generation), { plaintextLength: data.length });
  return Buffer.concat([head, nonce, cipher.update(data), cipher.final(), cipher.getAuthTag()]);
}

export function decryptFile(key: Uint8Array, name: string, data: Buffer): [number, Buffer] {
  try {
    if (data.length < 36) throw new Error("too short");
    const generation = Number(data.readBigUInt64BE(0));
    const decipher = crypto.createDecipheriv("chacha20-poly1305", key, data.subarray(8, 20), { authTagLength: 16 });
    decipher.setAAD(ad(name, generation), { plaintextLength: data.length - 36 });
    decipher.setAuthTag(data.subarray(-16));
    return [generation, Buffer.concat([decipher.update(data.subarray(20, -16)), decipher.final()])];
  } catch {
    throw new PeerStoreError(
      `cannot decrypt ${name}: the peers store key is wrong, or the file was written without one`,
    );
  }
}

// libuv's fsync is F_FULLFSYNC on macOS, so the data reaches the disk itself; the folder is
// synced too, so the rename survives a power cut.
function syncFolder(folder: string): void {
  let fd: number | null = null;
  try {
    fd = fs.openSync(folder, "r");
    fs.fsyncSync(fd);
  } catch {
    // Windows can't open a folder; its rename is durable once the file is.
  } finally {
    if (fd !== null) fs.closeSync(fd);
  }
}

/** `identity`, `peers`, `outbox`, `asked`, `answering`, `rooms`; the same files as Python's. */
export class PeerStore {
  readonly folder: string;
  private readonly key: Buffer | null;
  private readonly generation: StoreGeneration | null;
  /** The store's generation, and each file's as last written (`generation.json`). */
  gen = 0;
  files: Record<string, number> = {};

  constructor(folder: string, key: Uint8Array | null = null, generation: StoreGeneration | null = null) {
    if (key !== null && key.length !== 32) throw new Error("the peers store key must be 32 bytes");
    if (generation !== null && key === null) throw new Error("a store generation needs a store key");
    this.key = key === null ? null : Buffer.from(key);
    this.generation = generation;
    this.folder = folder;
    fs.mkdirSync(folder, { recursive: true, mode: 0o700 });
    fs.chmodSync(folder, 0o700);
    if (this.key !== null) {
      const file = path.join(folder, `${MANIFEST}.json`);
      if (fs.existsSync(file)) {
        const [gen, data] = decryptFile(this.key, `${MANIFEST}.json`, fs.readFileSync(file));
        this.gen = gen;
        this.files = (JSON.parse(data.toString("utf8")) as { files: Record<string, number> }).files;
      }
    }
    if (generation !== null) {
      const stored = generation.get();
      // Generation 1 with no count is a first write whose count wasn't saved (a crash between
      // them): it holds nothing older to roll back to.
      if (stored === null && this.gen > 1) {
        throw new PeerStoreError(`the peers store is rolled back: generation ${this.gen}, and the host keeps none`);
      }
      const kept = stored ?? 0;
      if (this.gen < kept) {
        throw new PeerStoreError(`the peers store is rolled back: generation ${this.gen}, last written ${kept}`);
      }
      if (this.gen > kept) generation.set(this.gen);
    }
  }

  load<T>(name: string, fallback: T): T {
    const file = path.join(this.folder, `${name}.json`);
    if (!fs.existsSync(file)) {
      if (this.generation !== null && this.files[`${name}.json`]) {
        throw new PeerStoreError(`the peers store is rolled back: ${name}.json is missing`);
      }
      return fallback;
    }
    let data: Buffer = fs.readFileSync(file);
    if (this.key !== null) {
      const [generation, plain] = decryptFile(this.key, `${name}.json`, data);
      if (this.generation !== null && generation < (this.files[`${name}.json`] ?? 0)) {
        throw new PeerStoreError(`the peers store is rolled back: ${name}.json is older`);
      }
      data = plain;
    }
    try {
      return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(data)) as T;
    } catch {
      throw new PeerStoreError(`${name}.json is not JSON: it is encrypted (pass the peers store key) or damaged`);
    }
  }

  save(name: string, value: unknown): void {
    const data = Buffer.from(JSON.stringify(value, null, 1));
    if (this.key === null) {
      this.write(`${name}.json`, data);
      return;
    }
    const generation = this.gen + 1;
    this.write(`${name}.json`, encryptFile(this.key, `${name}.json`, data, generation));
    const files = { ...this.files, [`${name}.json`]: generation };
    const manifest = Buffer.from(JSON.stringify({ files }));
    this.write(`${MANIFEST}.json`, encryptFile(this.key, `${MANIFEST}.json`, manifest, generation));
    this.gen = generation;
    this.files = files;
    this.generation?.set(generation);
  }

  private write(filename: string, data: Buffer): void {
    const file = path.join(this.folder, filename);
    const tmp = path.join(this.folder, `${filename.replace(/\.json$/, "")}.tmp`);
    const fd = fs.openSync(tmp, "w", 0o600);
    try {
      fs.writeSync(fd, data);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmp, file);
    syncFolder(this.folder);
  }

  /** This device's identity (made on first use) and its discovery secret. */
  identity(name: string, rename = false): [Identity, Buffer] {
    let data = this.load<Record<string, string> | null>("identity", null);
    if (data === null) {
      data = { ...Identity.generate(name).toJson(), discovery: b64(crypto.randomBytes(32)) };
      this.save("identity", data);
    } else if (rename && data.name !== name) {
      // Its host renamed it: the same keys, so the same id and address, under the new name.
      data = { ...data, name };
      this.save("identity", data);
    }
    return [Identity.fromJson(data), unb64(data.discovery!)];
  }
}
