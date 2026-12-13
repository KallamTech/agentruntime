// Why a file could not be read; `code` is what hosts and conformance compare.

export class FileError extends Error {
  code = "unreadable";
  override name = "FileError";
}

export class UnsupportedFile extends FileError {
  override code = "unsupported";
  override name = "UnsupportedFile";
}

export class EmptyFile extends FileError {
  override code = "empty";
  override name = "EmptyFile";
}

export class LockedFile extends FileError {
  override code = "locked";
  override name = "LockedFile";
}

export class FileTooLarge extends FileError {
  override code = "too_large";
  override name = "FileTooLarge";
}

export class ImageOnlyPdf extends FileError {
  override code = "image_only";
  override name = "ImageOnlyPdf";
}

export const TOO_MUCH_MEMORY = "reading the file needed too much memory";
const ALLOCATION = /Invalid (?:string|array|typed array) length|allocation failed|out of memory/i;

/** What a reader's failure on a `kind` file becomes: a file error, never a stray exception. */
export function asFileError(err: unknown, kind: string): Error {
  if (err instanceof FileError || err instanceof MissingDependency) return err;
  if (err instanceof RangeError && ALLOCATION.test(err.message)) return new FileTooLarge(TOO_MUCH_MEMORY);
  return new FileError(`unreadable ${kind}`);
}

/** An optional peer that isn't installed. */
export class MissingDependency extends Error {
  override name = "MissingDependency";
}

/** `name` imported, or an error naming the package to install. */
export async function requires<T>(name: string, load: () => Promise<T>): Promise<T> {
  try {
    return await load();
  } catch (err) {
    throw new MissingDependency(`${name} is missing: install ${name} to read this kind of file`, { cause: err });
  }
}
