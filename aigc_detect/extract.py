"""Document text extraction for PDF, DOCX, DOC, Markdown, LaTeX, Typst, and plain text."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".docx",
    ".doc",
    ".md",
    ".markdown",
    ".tex",
    ".latex",
    ".typ",
    ".txt",
}


class DocumentExtractError(ValueError):
    """Raised when a document cannot be parsed or has an unsupported format."""


class ScannedPdfError(DocumentExtractError):
    """Raised when a PDF appears to be scanned/image-only with no extractable text layer."""


@dataclass
class ExtractedDocument:
    text: str
    filename: str
    format: str
    pages: Optional[int]
    recommended_mode: str


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030", errors="replace")


def _extract_pdf(data: bytes, filename: str) -> ExtractedDocument:
    import pymupdf

    doc = None
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
        n_pages = len(doc)
        pages_text: list[str] = []
        n_images = 0
        for page in doc:
            pages_text.append(page.get_text("text"))
            n_images += len(page.get_images())
    except ScannedPdfError:
        raise
    except Exception as exc:
        raise DocumentExtractError(f"Failed to read PDF {filename!r}: {exc}") from exc
    finally:
        if doc is not None:
            doc.close()

    text = "\n\n".join(pages_text)
    non_ws_chars = sum(1 for ch in text if not ch.isspace())
    if non_ws_chars < 30 or (non_ws_chars / max(n_pages, 1) < 15 and n_images > 0):
        raise ScannedPdfError(
            "This PDF appears to be scanned/image-only (no extractable text layer). "
            "OCR is excluded; please upload a text-based PDF or another format."
        )
    return ExtractedDocument(
        text=text,
        filename=filename,
        format="pdf",
        pages=n_pages,
        recommended_mode="paper",
    )


def _extract_docx(data: bytes, filename: str) -> ExtractedDocument:
    from docx import Document

    try:
        doc = Document(io.BytesIO(data))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    except Exception as exc:
        raise DocumentExtractError(f"Failed to read DOCX {filename!r}: {exc}") from exc

    return ExtractedDocument(
        text="\n\n".join(paragraphs),
        filename=filename,
        format="docx",
        pages=None,
        recommended_mode="auto",
    )


def _extract_doc(data: bytes, filename: str) -> ExtractedDocument:
    tmp_path: Optional[str] = None
    tmp_dir: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".doc", delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name

        # Prefer macOS built-in textutil
        textutil_bin = "/usr/bin/textutil"
        if os.path.isfile(textutil_bin):
            proc = subprocess.run(
                [textutil_bin, "-convert", "txt", "-stdout", tmp_path],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                return ExtractedDocument(
                    text=proc.stdout,
                    filename=filename,
                    format="doc",
                    pages=None,
                    recommended_mode="auto",
                )

        # Fallback: LibreOffice headless
        soffice = shutil.which("soffice")
        if soffice:
            tmp_dir = tempfile.mkdtemp(prefix="aigc_doc_")
            proc = subprocess.run(
                [soffice, "--headless", "--convert-to", "txt", "--outdir", tmp_dir, tmp_path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            txt_path = Path(tmp_dir) / (Path(tmp_path).stem + ".txt")
            if proc.returncode == 0 and txt_path.is_file():
                return ExtractedDocument(
                    text=_decode_text(txt_path.read_bytes()),
                    filename=filename,
                    format="doc",
                    pages=None,
                    recommended_mode="auto",
                )

        raise DocumentExtractError(
            f"Could not convert legacy .doc file {filename!r} "
            "(textutil failed and soffice is unavailable)."
        )
    except DocumentExtractError:
        raise
    except Exception as exc:
        raise DocumentExtractError(f"Failed to read DOC {filename!r}: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_document(data: bytes, filename: str) -> ExtractedDocument:
    """Extract text and format metadata from uploaded document bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentExtractError(
            f"Unsupported file extension {ext!r}. Supported: {supported}"
        )

    if ext == ".pdf":
        return _extract_pdf(data, filename)
    if ext == ".docx":
        return _extract_docx(data, filename)
    if ext == ".doc":
        return _extract_doc(data, filename)
    if ext in (".tex", ".latex"):
        return ExtractedDocument(
            text=_decode_text(data),
            filename=filename,
            format="latex",
            pages=None,
            recommended_mode="paper",
        )
    if ext == ".typ":
        return ExtractedDocument(
            text=_decode_text(data),
            filename=filename,
            format="typst",
            pages=None,
            recommended_mode="paper",
        )
    if ext in (".md", ".markdown"):
        return ExtractedDocument(
            text=_decode_text(data),
            filename=filename,
            format="markdown",
            pages=None,
            recommended_mode="auto",
        )
    return ExtractedDocument(
        text=_decode_text(data),
        filename=filename,
        format="text",
        pages=None,
        recommended_mode="auto",
    )
