import { GlobalWorkerOptions, OPS, getDocument } from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";

GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

export interface PdfExtractResult {
  text: string;
  pages: number;
}

type PdfDocument = Awaited<ReturnType<typeof getDocument>["promise"]>;
type PdfPage = Awaited<ReturnType<PdfDocument["getPage"]>>;

const PDF_MAGIC = [0x25, 0x50, 0x44, 0x46, 0x2d] as const; // %PDF-
const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]/;

const IMAGE_PAINT_OP_NAMES = [
  "paintImageXObject",
  "paintInlineImageXObject",
  "paintImageMaskXObject",
  "paintJpegXObject",
  "paintImageXObjectRepeat",
  "paintImageMaskXObjectRepeat",
  "paintInlineImageXObjectGroup",
  "paintImageMaskXObjectGroup",
] as const;

const IMAGE_PAINT_OPS: ReadonlySet<number> = new Set(
  IMAGE_PAINT_OP_NAMES.map((name) => (OPS as Record<string, unknown>)[name]).filter(
    (code): code is number => typeof code === "number",
  ),
);

function hasPdfMagicHeader(bytes: Uint8Array): boolean {
  const limit = Math.min(bytes.length, 1024) - PDF_MAGIC.length;
  if (limit < 0) return false;
  for (let i = 0; i <= limit; i += 1) {
    let matched = true;
    for (let j = 0; j < PDF_MAGIC.length; j += 1) {
      if (bytes[i + j] !== PDF_MAGIC[j]) {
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
    err.message.includes("OCR is excluded") ||
    err.message.includes("password-protected") ||
    err.message.includes("corrupt") ||
    err.message.includes("empty")
  );
}

function describePdfError(filename: string, err: unknown): Error {
  const name = err instanceof Error ? err.name : "";
  const msg = err instanceof Error ? err.message : String(err);

  if (name === "PasswordException" || /password|encrypt/i.test(msg)) {
    return new Error(
      `Could not read "${filename}": password-protected or encrypted PDF files are not supported in browser mode. Please remove the password and try again.`,
    );
  }
  if (
    name === "InvalidPDFException" ||
    name === "FormatError" ||
    name === "MissingPDFException" ||
    /invalid pdf|format error|corrupt|missing pdf|xref/i.test(msg)
  ) {
    return new Error(
      `Could not read "${filename}": the file appears to be a corrupt or invalid PDF.`,
    );
  }
  return new Error(`Could not read "${filename}": failed to parse PDF file (${msg}).`);
}

function joinRuns(
  prev: string,
  next: string,
  gapX: number,
  fontSize: number,
): string {
  if (!prev) return next;
  if (!next) return prev;
  if (/\s$/.test(prev) || /^\s/.test(next)) return prev + next;

  const prevLast = prev[prev.length - 1];
  const nextFirst = next[0];
  const prevCjk = CJK_RE.test(prevLast);
  const nextCjk = CJK_RE.test(nextFirst);

  if (prevCjk && nextCjk) {
    return prev + next;
  }
  if (prevCjk || nextCjk) {
    return gapX > Math.max(2, fontSize * 0.22) ? `${prev} ${next}` : prev + next;
  }

  // Non-CJK adjacent runs: add a single space when horizontally separated.
  if (gapX > Math.max(0.5, fontSize * 0.12)) {
    return `${prev} ${next}`;
  }
  return prev + next;
}

async function extractPageText(page: PdfPage): Promise<string> {
  const content = await page.getTextContent();
  const lines: string[] = [];

  let currentLine = "";
  let prevY: number | null = null;
  let prevEndX: number | null = null;
  let prevHeight = 10;

  const flushLine = () => {
    const trimmed = currentLine.replace(/[ \t]{2,}/g, " ").trim();
    if (trimmed.length > 0) {
      lines.push(trimmed);
    }
    currentLine = "";
  };

  for (const rawItem of content.items) {
    if (!("str" in rawItem)) continue;

    const str = rawItem.str;
    const transform = rawItem.transform;
    const x = Number(transform?.[4] ?? 0);
    const y = Number(transform?.[5] ?? 0);
    const rawHeight = Math.abs(
      Number(rawItem.height || transform?.[3] || transform?.[0] || 10),
    );
    const itemHeight = Number.isFinite(rawHeight) && rawHeight > 0 ? rawHeight : 10;
    const width = Number.isFinite(rawItem.width) ? Math.max(0, rawItem.width) : 0;

    if (prevY !== null && str.length > 0) {
      const dy = Math.abs(y - prevY);
      const lineHeight = Math.max(prevHeight, itemHeight, 6);
      if (dy > Math.max(2, lineHeight * 0.45)) {
        flushLine();
        prevEndX = null;
        if (
          dy > Math.max(8, lineHeight * 1.6) &&
          lines.length > 0 &&
          lines[lines.length - 1] !== ""
        ) {
          lines.push("");
        }
      }
    }

    if (str.length > 0) {
      const gapX = prevEndX === null ? 0 : x - prevEndX;
      currentLine = joinRuns(currentLine, str, gapX, Math.max(prevHeight, itemHeight));
      prevY = y;
      prevEndX = x + width;
      prevHeight = itemHeight;
    }

    if (rawItem.hasEOL) {
      flushLine();
      prevEndX = null;
      if (str.length === 0 && Number.isFinite(y)) {
        prevY = prevY ?? y;
      }
    }
  }

  flushLine();

  return lines
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

async function countImagePaintOps(page: PdfPage): Promise<number> {
  if (IMAGE_PAINT_OPS.size === 0) return 0;
  try {
    const opList = await page.getOperatorList();
    let count = 0;
    for (const fn of opList.fnArray) {
      if (IMAGE_PAINT_OPS.has(fn)) {
        count += 1;
      }
    }
    return count;
  } catch {
    return 0;
  }
}

export async function extractPdfFromArrayBuffer(
  buf: ArrayBuffer,
  filename = "document.pdf",
): Promise<PdfExtractResult> {
  if (buf.byteLength === 0) {
    throw new Error(`Could not read "${filename}": the file is empty.`);
  }

  const bytes = new Uint8Array(buf);
  if (!hasPdfMagicHeader(bytes)) {
    throw new Error(
      `Could not read "${filename}": the file is not a valid PDF (missing %PDF- header) and may be corrupt.`,
    );
  }

  const loadingTask = getDocument({
    data: new Uint8Array(bytes),
    cMapUrl: `${import.meta.env.BASE_URL}pdfjs/cmaps/`,
    cMapPacked: true,
    standardFontDataUrl: `${import.meta.env.BASE_URL}pdfjs/standard_fonts/`,
    useSystemFonts: false,
  });

  let doc: PdfDocument | null = null;
  const pagesText: string[] = [];
  let numPages = 0;

  try {
    doc = await loadingTask.promise;
    numPages = doc.numPages;

    for (let pageNum = 1; pageNum <= numPages; pageNum += 1) {
      const page = await doc.getPage(pageNum);
      try {
        pagesText.push(await extractPageText(page));
      } finally {
        page.cleanup();
      }
    }

    const text = pagesText
      .filter((p) => p.length > 0)
      .join("\n\n")
      .trim();
    const nonWsChars = text.replace(/\s+/g, "").length;

    if (nonWsChars < 30 || nonWsChars / Math.max(numPages, 1) < 15) {
      let imageOps = 0;
      for (let pageNum = 1; pageNum <= numPages; pageNum += 1) {
        const page = await doc.getPage(pageNum);
        try {
          imageOps += await countImagePaintOps(page);
        } finally {
          page.cleanup();
        }
        if (imageOps > 0) break;
      }

      if (imageOps > 0) {
        throw new Error(
          `Could not read "${filename}": this PDF appears to be scanned/image-only (no extractable text layer). OCR is excluded; please upload a text-based PDF or another format.`,
        );
      }
      if (nonWsChars < 30) {
        throw new Error(
          `Could not read "${filename}": no extractable text found in this PDF (it may be empty or scanned/image-only). OCR is excluded; please upload a text-based PDF or another format.`,
        );
      }
    }

    return { text, pages: numPages };
  } catch (err) {
    if (isFriendlyError(err)) throw err;
    throw describePdfError(filename, err);
  } finally {
    if (doc) {
      try {
        await doc.cleanup();
      } catch {
        // Preserve any original extraction error.
      }
    }
    try {
      await loadingTask.destroy();
    } catch {
      // Preserve any original extraction error.
    }
  }
}

export async function extractPdfText(file: File): Promise<PdfExtractResult> {
  const buf = await file.arrayBuffer();
  return extractPdfFromArrayBuffer(buf, file.name);
}
