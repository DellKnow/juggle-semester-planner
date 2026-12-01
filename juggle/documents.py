"""Bounded, page-aware text extraction for text-based syllabus PDFs."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

try:
    import pdfplumber
except ImportError:  # Keeps non-document backend commands usable before extras are installed.
    pdfplumber = None


MAX_PDF_BYTES = 10_000_000
MAX_PDF_PAGES = 80
MAX_PAGE_CHARS = 50_000
MAX_DOCUMENT_CHARS = 160_000


class DocumentError(ValueError):
    """A syllabus document could not be safely processed."""


@dataclass(frozen=True)
class ExtractedDocument:
    pages: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(f"[PAGE {number}]\n{text}" for number, text in enumerate(self.pages, 1))


def extract_pdf_pages(source: str | Path | bytes) -> ExtractedDocument:
    """Extract at most 80 pages / 160k characters; scanned PDFs need OCR elsewhere."""
    if pdfplumber is None:
        raise DocumentError("Install project requirements to process syllabus PDFs.")
    if isinstance(source, bytes):
        if len(source) > MAX_PDF_BYTES:
            raise DocumentError("The PDF exceeds the 10 MB processing limit.")
        file_source = BytesIO(source)
    else:
        path = Path(source)
        try:
            if path.stat().st_size > MAX_PDF_BYTES:
                raise DocumentError("The PDF exceeds the 10 MB processing limit.")
        except OSError:
            raise DocumentError("The PDF could not be read.") from None
        file_source = path

    try:
        with pdfplumber.open(file_source) as pdf:
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise DocumentError("The PDF exceeds the 80-page processing limit.")
            pages: list[str] = []
            total_chars = 0
            for page in pdf.pages:
                text = (page.extract_text() or "").strip()
                text = text[:MAX_PAGE_CHARS]
                remaining = MAX_DOCUMENT_CHARS - total_chars
                if remaining <= 0:
                    raise DocumentError("The PDF exceeds the text extraction limit.")
                text = text[:remaining]
                pages.append(text)
                total_chars += len(text)
    except DocumentError:
        raise
    except Exception:
        raise DocumentError("The PDF is invalid, encrypted, or could not be read.") from None

    if not any(page.strip() for page in pages):
        raise DocumentError(
            "No selectable text was found. Scanned PDFs need OCR before extraction."
        )
    return ExtractedDocument(tuple(pages))
