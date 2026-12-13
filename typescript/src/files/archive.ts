// Office files as zip archives, read by hand so both languages accept and refuse the same bytes.
//
// Only stored and deflated, unencrypted, non-zip64 entries; the central directory must end where
// the end record starts and list exactly the entries it counts; names are refused when they hold
// a NUL, start with `/` or a BOM; a local header must repeat its central name; a part must inflate
// to exactly its declared size and CRC; the last of two entries with one name wins.

import type * as Fflate from "fflate";

import { FileError, FileTooLarge, requires } from "./errors.js";

export const MAX_ENTRIES = 10_000;
const CHUNK = 64 * 1024;
const EOCD = 0x06054b50;
const CENTRAL = 0x02014b50;
const LOCAL = 0x04034b50;
const CP437 =
  "ÇüéâäàåçêëèïîìÄÅÉæÆôöòûùÿÖÜ¢£¥₧ƒáíóúñÑªº¿⌐¬½¼¡«»░▒▓│┤╡╢╖╕╣║╗╝╜╛┐└┴┬├─┼╞╟╚╔╩╦╠═╬╧╨╤╥╙╘╒╓╫╪┘┌█▄▌▐▀αßΓπΣσµτΦΘΩδ∞φε∩≡±≥≤⌠⌡÷≈°∙·√ⁿ²■ ";

interface Entry {
  method: number;
  crc: number;
  packed: number;
  size: number;
  body: number;
}

let CRC_TABLE: Uint32Array | null = null;

function crc32(parts: Uint8Array[]): number {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let crc = 0xffffffff;
  for (const part of parts) {
    for (let i = 0; i < part.length; i++) crc = CRC_TABLE[(crc ^ part[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export class Archive {
  private readonly entries = new Map<string, Entry>();
  private readonly view: DataView;
  private left: number;

  constructor(
    private readonly data: Uint8Array,
    readonly kind: string,
    maxTotal: number,
  ) {
    this.left = maxTotal;
    this.view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    const view = this.view;
    const end = this.end();
    const disk = view.getUint16(end + 4, true);
    const startDisk = view.getUint16(end + 6, true);
    const here = view.getUint16(end + 8, true);
    const count = view.getUint16(end + 10, true);
    const size = view.getUint32(end + 12, true);
    const offset = view.getUint32(end + 16, true);
    if (disk === 0xffff || here === 0xffff || count === 0xffff || size === 0xffffffff || offset === 0xffffffff) {
      this.fail("zip64 is not supported");
    }
    if (disk || startDisk || here !== count) this.fail("multi-disk zip");
    if (count > MAX_ENTRIES) throw new FileTooLarge(`${kind} has too many parts`);
    if (offset + size !== end) this.fail("bad central directory");
    let at = offset;
    let seen = 0;
    while (at < end) {
      if (at + 46 > end || view.getUint32(at, true) !== CENTRAL) this.fail("bad central directory");
      const flags = view.getUint16(at + 8, true);
      const method = view.getUint16(at + 10, true);
      const crc = view.getUint32(at + 16, true);
      const packed = view.getUint32(at + 20, true);
      const unpacked = view.getUint32(at + 24, true);
      const nameLen = view.getUint16(at + 28, true);
      const extraLen = view.getUint16(at + 30, true);
      const noteLen = view.getUint16(at + 32, true);
      const local = view.getUint32(at + 42, true);
      const raw = data.subarray(at + 46, at + 46 + nameLen);
      at += 46 + nameLen + extraLen + noteLen;
      if (at > end) this.fail("bad central directory");
      seen += 1;
      if (flags & 0x1) this.fail("encrypted parts are not supported");
      if (method !== 0 && method !== 8) this.fail("unsupported compression");
      const name = this.name(raw, flags);
      if (local + 30 > offset || view.getUint32(local, true) !== LOCAL) this.fail("bad local header");
      const localName = view.getUint16(local + 26, true);
      const localExtra = view.getUint16(local + 28, true);
      if (!sameBytes(data.subarray(local + 30, local + 30 + localName), raw)) this.fail("bad local header");
      const body = local + 30 + localName + localExtra;
      if (body + packed > offset) this.fail("truncated part");
      this.entries.set(name, { method, crc, packed, size: unpacked, body });
    }
    if (seen !== count) this.fail("bad central directory");
  }

  private fail(why: string): never {
    throw new FileError(`unreadable ${this.kind}: ${why}`);
  }

  private end(): number {
    const last = this.data.length - 22;
    for (let at = last; at > Math.max(-1, last - 65536); at--) {
      if (this.view.getUint32(at, true) === EOCD && at + 22 + this.view.getUint16(at + 20, true) === this.data.length) {
        return at;
      }
    }
    return this.fail("not a zip file");
  }

  private name(raw: Uint8Array, flags: number): string {
    let name: string;
    if (flags & 0x800) {
      try {
        name = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(raw);
      } catch {
        return this.fail("bad part name");
      }
    } else {
      name = "";
      for (const byte of raw) name += byte < 0x80 ? String.fromCharCode(byte) : CP437[byte - 0x80]!;
    }
    if (name.includes("\0") || name.startsWith("/") || name.startsWith("﻿")) this.fail("bad part name");
    return name;
  }

  has(name: string): boolean {
    return this.entries.has(name);
  }

  /** The part `name`, refused past `cap` bytes unzipped or the archive's total. */
  async read(name: string, cap: number): Promise<Uint8Array> {
    const entry = this.entries.get(name);
    if (!entry) return this.fail("a part is missing");
    const limit = Math.min(cap, this.left);
    const tooLarge = () => new FileTooLarge(`${this.kind} part is too large`);
    if (entry.size > limit) throw tooLarge();
    const body = this.data.subarray(entry.body, entry.body + entry.packed);
    const parts: Uint8Array[] = [];
    let total = 0;
    if (entry.method === 0) {
      parts.push(body);
      total = body.length;
    } else {
      const fflate: typeof Fflate = await requires("fflate", () => import("fflate"));
      let done = false;
      const inflate = new fflate.Inflate((chunk, final) => {
        total += chunk.length;
        if (total > limit) throw tooLarge();
        parts.push(chunk);
        if (final) done = true;
      });
      try {
        for (let at = 0; at < body.length; at += CHUNK) {
          inflate.push(body.subarray(at, at + CHUNK), at + CHUNK >= body.length);
        }
        if (!body.length) inflate.push(new Uint8Array(0), true);
      } catch (err) {
        if (err instanceof FileError) throw err;
        this.fail(/unexpected EOF/i.test(String(err)) ? "truncated part" : "bad deflate data");
      }
      if (!done) this.fail("truncated part");
    }
    if (total !== entry.size || crc32(parts) !== entry.crc) this.fail("bad CRC-32");
    this.left -= total;
    if (parts.length === 1) return parts[0]!;
    const out = new Uint8Array(total);
    let offset = 0;
    for (const part of parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return out;
  }
}
