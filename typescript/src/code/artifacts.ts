// The interpreters the sandbox runs: pinned builds, checked by digest (SPEC §24.2).
//
// They are not shipped in the package. `agentruntime-code fetch` downloads them once; the sandbox
// reads them from a directory and refuses a file whose SHA-256 is not the pinned one.

import { createHash, randomBytes } from "node:crypto";
import { mkdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { inflateRawSync } from "node:zlib";

import { PRELUDE, TS_STRIP } from "./scripts.generated.js";

export const DIR_ENV = "AGENTRUNTIME_CODE_DIR";

export interface Artifact {
  readonly name: string;
  readonly file: string;
  readonly url: string;
  readonly sha256: string;
  readonly size: number;
  /**
   * For a zip archive: the interpreter inside it, and the folder of files it reads at run
   * time with where the guest finds that folder. Neither: the file is the interpreter.
   */
  readonly wasm?: string;
  readonly library?: readonly [inside: string, mounted: string];
}

export const PYTHON: Artifact = {
  name: "python",
  file: "python-3.15.2-wasi_sdk-33.zip",
  url: "https://github.com/brettcannon/cpython-wasi-build/releases/download/" + "v3.15.2/python-3.15.2-wasi_sdk-33.zip",
  sha256: "b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888",
  size: 15528008,
  wasm: "python.wasm",
  library: ["lib/", "lib/"],
};

export const QUICKJS: Artifact = {
  name: "quickjs",
  file: "qjs-wasi-0.18.0.wasm",
  url: "https://github.com/quickjs-ng/quickjs/releases/download/v0.18.0/qjs-wasi.wasm",
  sha256: "2c218412cb8b17e46ee91bea7556ec38f5b9b6bd6312fddd3ceeed14aa71eaaa",
  size: 1571399,
};

export const ARTIFACTS: readonly Artifact[] = [PYTHON, QUICKJS];

/** The scripts run inside QuickJS (built by sandbox/build.mjs), by SHA-256. */
export const SCRIPTS: Record<string, string> = {
  "prelude.js": "700fe27695d8dc0207ac32cddfcedc0750a01291f72ae1874d4a0b587f412c0d",
  "ts_strip.js": "19dc673ae5f921e094af16d3664769c5cb5be5885542dd422304d5518673bf0f",
};

const SCRIPT_TEXTS: Record<string, string> = { "prelude.js": PRELUDE, "ts_strip.js": TS_STRIP };

export class ArtifactError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ArtifactError";
  }
}

/** `AGENTRUNTIME_CODE_DIR`, else `~/.cache/agentruntime/code`. */
export function defaultDir(): string {
  return process.env[DIR_ENV] || join(homedir(), ".cache", "agentruntime", "code");
}

function sha256(data: Uint8Array | string): string {
  return createHash("sha256").update(data).digest("hex");
}

export function verified(artifact: Artifact, data: Uint8Array): Uint8Array {
  if (data.length !== artifact.size || sha256(data) !== artifact.sha256) {
    throw new ArtifactError(
      `${artifact.file} is not the pinned build (sha256 ${artifact.sha256}). ` +
        "Delete it and run `agentruntime-code fetch`.",
    );
  }
  return data;
}

/** The artifact's bytes from `directory`, checked against its pin. */
export async function load(artifact: Artifact, directory: string): Promise<Uint8Array> {
  const path = join(directory, artifact.file);
  let data: Uint8Array;
  try {
    data = await readFile(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    throw new ArtifactError(`${path} is missing. Run \`agentruntime-code fetch\` to download it.`);
  }
  return verified(artifact, data);
}

const NOT_A_ZIP = "not a zip archive";

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, index) => {
  let value = index;
  for (let bit = 0; bit < 8; bit++) value = value & 1 ? (value >>> 1) ^ 0xedb88320 : value >>> 1;
  return value >>> 0;
});

export function crc32(data: Uint8Array): number {
  let value = 0xffffffff;
  for (let i = 0; i < data.length; i++)
    value = (CRC_TABLE[(value ^ (data[i] as number)) & 0xff] as number) ^ (value >>> 8);
  return (value ^ 0xffffffff) >>> 0;
}

/**
 * The members of a zip archive (stored or deflated, not encrypted) whose name `wanted`
 * accepts, by name, each checked against its size and CRC.
 */
export function unzip(data: Uint8Array, wanted: (name: string) => boolean): Map<string, Uint8Array> {
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  const u16 = (at: number): number => {
    if (at < 0 || at + 2 > bytes.length) throw new ArtifactError(NOT_A_ZIP);
    return bytes.readUInt16LE(at);
  };
  const u32 = (at: number): number => {
    if (at < 0 || at + 4 > bytes.length) throw new ArtifactError(NOT_A_ZIP);
    return bytes.readUInt32LE(at);
  };
  let end = bytes.length - 22;
  while (end >= 0 && end >= bytes.length - 65557 && bytes.readUInt32LE(end) !== 0x06054b50) end--;
  if (end < 0 || end < bytes.length - 65557) throw new ArtifactError(NOT_A_ZIP);
  const members = new Map<string, Uint8Array>();
  const directory = u32(end + 16);
  let at = directory;
  for (let left = u16(end + 10); left > 0; left--) {
    if (u32(at) !== 0x02014b50) throw new ArtifactError(NOT_A_ZIP);
    const encrypted = u16(at + 8) & 1;
    const method = u16(at + 10);
    const crc = u32(at + 16);
    const packed = u32(at + 20);
    const size = u32(at + 24);
    const nameLength = u16(at + 28);
    const local = u32(at + 42);
    const name = bytes.toString("utf8", at + 46, at + 46 + nameLength);
    at += 46 + nameLength + u16(at + 30) + u16(at + 32);
    if (!wanted(name)) continue;
    if (encrypted) throw new ArtifactError(`${name}: encrypted`);
    if (method !== 0 && method !== 8) throw new ArtifactError(`${name}: unsupported compression`);
    if (u32(local) !== 0x04034b50) throw new ArtifactError(NOT_A_ZIP);
    const start = local + 30 + u16(local + 26) + u16(local + 28);
    if (start + packed > bytes.length) throw new ArtifactError(NOT_A_ZIP);
    const stored = bytes.subarray(start, start + packed);
    let member: Uint8Array = stored;
    if (method === 8) {
      try {
        member = inflateRawSync(stored, { maxOutputLength: Math.max(size, 1) });
      } catch {
        throw new ArtifactError(NOT_A_ZIP);
      }
    }
    if (member.length !== size || crc32(member) !== crc) throw new ArtifactError(NOT_A_ZIP);
    members.set(name, member);
  }
  // The end record's count must cover the whole directory: an entry past it would be skipped.
  if (at !== directory + u32(end + 12)) throw new ArtifactError(NOT_A_ZIP);
  return members;
}

/** The interpreter in a verified artifact, and the files it reads, by guest path. */
export function unpacked(
  artifact: Artifact,
  data: Uint8Array,
): { wasm: Uint8Array; files: Record<string, Uint8Array> } {
  if (artifact.wasm === undefined) return { wasm: data, files: {} };
  const [inside, mounted] = artifact.library ?? [null, ""];
  const members = unzip(
    data,
    (name) => name === artifact.wasm || (inside !== null && name.startsWith(inside) && name !== inside),
  );
  const wasm = members.get(artifact.wasm);
  if (wasm === undefined) throw new ArtifactError(`${artifact.file} holds no ${artifact.wasm}`);
  const files: Record<string, Uint8Array> = {};
  if (inside !== null) {
    for (const [name, member] of members) {
      // A name ending in "/" is a folder, kept even when empty.
      if (name.startsWith(inside)) files[mounted + name.slice(inside.length)] = member;
    }
  }
  return { wasm, files };
}

/** A packaged sandbox script, checked against its pin. */
export function script(name: string): string {
  const text = SCRIPT_TEXTS[name];
  if (text === undefined || sha256(text) !== SCRIPTS[name]) throw new ArtifactError(`${name} is not the pinned script`);
  return text;
}

export type Download = (url: string, limit: number) => Promise<Uint8Array>;

const MAX_REDIRECTS = 5;

/** At most `limit + 1` bytes of `url`, over https at every hop. */
export async function download(url: string, limit: number): Promise<Uint8Array> {
  let target = url;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    if (!target.startsWith("https://")) {
      throw new ArtifactError(`refusing to download over anything but https: ${target}`);
    }
    const response = await fetch(target, { redirect: "manual", signal: AbortSignal.timeout(120_000) });
    const location = response.status >= 300 && response.status < 400 ? response.headers.get("location") : null;
    if (location) {
      target = new URL(location, target).href;
      continue;
    }
    if (!response.ok || !response.body) throw new ArtifactError(`${target}: HTTP ${response.status}`);
    const chunks: Uint8Array[] = [];
    let total = 0;
    for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
      chunks.push(chunk);
      total += chunk.length;
      if (total > limit) break;
    }
    return Buffer.concat(chunks).subarray(0, limit + 1);
  }
  throw new ArtifactError(`${url}: too many redirects`);
}

/** Downloads the artifacts `directory` doesn't hold yet; returns their paths. */
export async function fetchArtifacts(
  directory: string = defaultDir(),
  artifacts: readonly Artifact[] = ARTIFACTS,
  get: Download = download,
): Promise<string[]> {
  await mkdir(directory, { recursive: true });
  const paths: string[] = [];
  for (const artifact of artifacts) {
    const path = join(directory, artifact.file);
    paths.push(path);
    if (await exists(path)) {
      await load(artifact, directory);
      continue;
    }
    const data = verified(artifact, await get(artifact.url, artifact.size));
    const partial = `${path}.${randomBytes(6).toString("hex")}`;
    try {
      await writeFile(partial, data, { flag: "wx" });
      await rename(partial, path);
    } catch (error) {
      await rm(partial, { force: true });
      throw error;
    }
  }
  return paths;
}

export async function exists(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isFile();
  } catch {
    return false;
  }
}
