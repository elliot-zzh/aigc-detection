import mammoth from "mammoth";

const OLE2_MAGIC = [0xd0, 0xcf, 0x11, 0xe0] as const;
const ZIP_LOCAL_FILE_MAGIC = [0x50, 0x4b, 0x03, 0x04] as const; // PK\x03\x04
const ZIP_EMPTY_ARCHIVE_MAGIC = [0x50, 0x4b, 0x05, 0x06] as const; // PK\x05\x06

// UTF-16LE bytes for "EncryptionInfo" inside OLE2 compound files used by password-protected OOXML.
const ENCRYPTION_INFO_UTF16LE = [
  0x45, 0x00, 0x6e, 0x00, 0x63, 0x00, 0x72, 0x00, 0x79, 0x00, 0x70, 0x00,
  0x74, 0x00, 0x69, 0x00, 0x6f, 0x00, 0x6e, 0x00, 0x49, 0x00, 0x6e, 0x00,
  0x66, 0x00, 0x6f, 0x00,
] as const;

function matchesPrefix(bytes: Uint8Array, magic: readonly number[]): boolean {
  if (bytes.length < magic.length) return false;
  for (let i = 0; i < magic.length; i += 1) {
    if (bytes[i] !== magic[i]) return false;
  }
  return true;
}

function containsBytes(haystack: Uint8Array, needle: readonly number[]): boolean {
  const limit = haystack.length - needle.length;
  if (limit < 0) return false;
  for (let i = 0; i <= limit; i += 1) {
    let matched = true;
    for (let j = 0; j < needle.length; j += 1) {
      if (haystack[i + j] !== needle[j]) {
        matched = false;
        break;
      }
    }
    if (matched) return true;
  }
  return false;
}

function isFriendlyError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return (
    err.message.includes("not supported in browser mode") ||
    err.message.includes("password-protected") ||
    err.message.includes("corrupt") ||
    err.message.includes("empty")
  );
}

function normalizeDocxText(raw: string): string {
  return raw
    .replace(/\r\n?/g, "\n")
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0)
    .join("\n\n");
}

function describeExtractionError(filename: string, err: unknown): Error {
  const msg = err instanceof Error ? err.message : String(err);
  if (/encrypt|password|cipher|drm/i.test(msg)) {
    return new Error(
      `Could not read "${filename}": password-protected or encrypted .docx files are not supported in browser mode. Please remove the password and try again.`,
    );
  }
  if (/corrupt|central directory|end of central|zip|invalid|malformed|document\.xml|main document part|are you sure this is a valid/i.test(msg)) {
    return new Error(
      `Could not read "${filename}": the file appears to be a corrupt or invalid .docx archive.`,
    );
  }
  return new Error(`Could not read "${filename}": failed to parse .docx file (${msg}).`);
}

export async function extractDocxFromArrayBuffer(
  buf: ArrayBuffer,
  filename = "document.docx",
): Promise<string> {
  if (buf.byteLength === 0) {
    throw new Error(
      `Could not read "${filename}": the file is empty.`,
    );
  }

  const bytes = new Uint8Array(buf);

  if (matchesPrefix(bytes, OLE2_MAGIC)) {
    if (containsBytes(bytes, ENCRYPTION_INFO_UTF16LE)) {
      throw new Error(
        `Could not read "${filename}": password-protected or encrypted .docx files are not supported in browser mode. Please remove the password and try again.`,
      );
    }
    throw new Error(
      `Could not read "${filename}": legacy binary .doc (OLE2) files are not supported in browser mode. Please re-save it as a .docx file and upload again.`,
    );
  }

  if (
    !matchesPrefix(bytes, ZIP_LOCAL_FILE_MAGIC) &&
    !matchesPrefix(bytes, ZIP_EMPTY_ARCHIVE_MAGIC)
  ) {
    throw new Error(
      `Could not read "${filename}": the file is not a valid .docx (ZIP) archive and may be corrupt.`,
    );
  }

  let rawText: string;
  try {
    const result = await mammoth.extractRawText({ arrayBuffer: buf });
    rawText = result.value ?? "";
  } catch (err) {
    if (isFriendlyError(err)) throw err;
    throw describeExtractionError(filename, err);
  }

  const normalized = normalizeDocxText(rawText);
  if (!normalized) {
    throw new Error(
      `Could not read "${filename}": no extractable text found in the .docx file (it may be empty or contain only images).`,
    );
  }

  return normalized;
}

export async function extractDocxText(file: File): Promise<string> {
  const buf = await file.arrayBuffer();
  return extractDocxFromArrayBuffer(buf, file.name);
}
