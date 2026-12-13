// A folder on disk as a list of files, and what changed in it since it was last listed.

import { type Dirent } from "node:fs";
import { lstat, readdir } from "node:fs/promises";
import { join } from "node:path";

import { DEFAULT_LIMITS } from "./limits.js";

export interface FolderFile {
  /** The file's path inside the folder, its parts joined by `/`. */
  path: string;
  size: number;
  /** When it was last changed, in whole milliseconds since 1970. */
  modified: number;
}

export interface FolderScan {
  files: FolderFile[];
  /** Files left out for being larger than `maxBytes`. */
  tooLarge: string[];
  /** The walk stopped at `maxFiles`: there are more. */
  more: boolean;
  /** Folders (`""`: the root) and files that couldn't be read: what is in them is not known. */
  unread: string[];
}

export interface FolderChanges {
  added: string[];
  changed: string[];
  removed: string[];
}

export interface ScanOptions {
  maxFiles?: number;
  maxBytes?: number;
  depth?: number;
  /** Paths inside the folder (folders or files) left out, with everything under them. */
  ignore?: readonly string[];
}

const bytes = (s: string) => Buffer.from(s, "utf8");
const byBytes = (a: string, b: string) => Buffer.compare(bytes(a), bytes(b));

/** Hidden files, and the lock files Office leaves beside an open document. */
const hidden = (name: string) => name.startsWith(".") || name.startsWith("~$");

/**
 * The files under `root`. Hidden names, links and the paths in `ignore` are skipped; a folder or file that can't be read
 * is named in `unread`. Folders are walked depth-first, each one's entries in the order of their names'
 * bytes, `depth` folders deep at most; the walk stops once `maxFiles` files are found.
 */
export async function scanFolder(root: string, options: ScanOptions = {}): Promise<FolderScan> {
  const maxFiles = options.maxFiles ?? 2000;
  const maxBytes = options.maxBytes ?? DEFAULT_LIMITS.maxBytes;
  const depth = options.depth ?? 16;
  const ignore = new Set(options.ignore ?? []);
  const files: FolderFile[] = [];
  const tooLarge: string[] = [];
  const unread: string[] = [];
  let more = false;
  const walk = async (dir: string, prefix: string, level: number): Promise<void> => {
    let entries: Dirent[];
    try {
      entries = await readdir(dir, { withFileTypes: true });
    } catch {
      unread.push(prefix);
      return;
    }
    entries.sort((a, b) => byBytes(a.name, b.name));
    for (const entry of entries) {
      if (more) return;
      if (hidden(entry.name) || entry.isSymbolicLink()) continue;
      const path = prefix ? `${prefix}/${entry.name}` : entry.name;
      if (ignore.has(path)) continue;
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        if (level < depth) await walk(full, path, level + 1);
        continue;
      }
      if (!entry.isFile()) continue;
      let stat;
      try {
        stat = await lstat(full, { bigint: true });
      } catch {
        unread.push(path);
        continue;
      }
      const size = Number(stat.size);
      if (size > maxBytes) {
        tooLarge.push(path);
        continue;
      }
      if (files.length === maxFiles) {
        more = true;
        return;
      }
      const ns = stat.mtimeNs;
      const ms = ns >= 0n ? ns / 1_000_000n : -((-ns + 999_999n) / 1_000_000n);
      files.push({ path, size, modified: Number(ms) });
    }
  };
  await walk(root, "", 1);
  files.sort((a, b) => byBytes(a.path, b.path));
  tooLarge.sort(byBytes);
  unread.sort(byBytes);
  return { files, tooLarge, more, unread };
}

/**
 * What changed between two listings of a folder: a file whose size or time differs has changed.
 * A listing that stopped at its cap (`more`) removes nothing, and nothing under what it couldn't
 * read (`unread`) is removed: not seeing a file there doesn't mean it went.
 */
export function folderChanges(
  known: FolderFile[],
  found: FolderFile[],
  unread: readonly string[] = [],
  more = false,
): FolderChanges {
  const before = new Map(known.map((f) => [f.path, f]));
  const now = new Set(found.map((f) => f.path));
  const added: string[] = [];
  const changed: string[] = [];
  for (const file of found) {
    const was = before.get(file.path);
    if (!was) added.push(file.path);
    else if (was.size !== file.size || was.modified !== file.modified) changed.push(file.path);
  }
  const unknown = (path: string) => unread.some((u) => u === "" || path === u || path.startsWith(`${u}/`));
  const removed = more ? [] : known.filter((f) => !now.has(f.path) && !unknown(f.path)).map((f) => f.path);
  return { added: added.sort(byBytes), changed: changed.sort(byBytes), removed: removed.sort(byBytes) };
}
