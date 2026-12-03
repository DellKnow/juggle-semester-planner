"""Bounded text extraction for PDFs and other common syllabus formats."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

try:
    import pdfplumber
except ImportError:  # Keeps non-document backend commands usable before extras are installed.
    pdfplumber = None


MAX_DOCUMENT_BYTES = 10_000_000
MAX_PDF_BYTES = MAX_DOCUMENT_BYTES
MAX_PDF_PAGES = 80
MAX_PAGE_CHARS = 50_000
MAX_DOCUMENT_CHARS = 160_000
MAX_DOCX_XML_BYTES = 4_000_000
SUPPORTED_SYLLABUS_FORMATS = (".pdf", ".docx", ".txt", ".md")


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
        raise DocumentError(
            "PDF support is missing from this Python environment. Run "
            "`python -m pip install -r requirements.txt` with the same Python "
            "used to start UI.py, then restart the UI."
        )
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


def _read_document_bytes(source: str | Path | bytes) -> bytes:
    if isinstance(source, bytes):
        data = source
    else:
        try:
            path = Path(source)
            if path.stat().st_size > MAX_DOCUMENT_BYTES:
                raise DocumentError("The document exceeds the 10 MB processing limit.")
            data = path.read_bytes()
        except DocumentError:
            raise
        except OSError:
            raise DocumentError("The document could not be read.") from None
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError("The document exceeds the 10 MB processing limit.")
    return data


def _extract_plain_text(data: bytes) -> ExtractedDocument:
    text = None
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None or any(
        ord(character) < 32 and character not in "\r\n\t\f"
        for character in text
    ):
        raise DocumentError("The text file is not a readable text document.")
    text = text.strip()
    if not text:
        raise DocumentError("The text file is empty.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise DocumentError("The document exceeds the text extraction limit.")
    return ExtractedDocument((text,))


def _extract_docx_text(data: bytes) -> ExtractedDocument:
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    text_tag = f"{{{namespace}}}t"
    paragraph_tag = f"{{{namespace}}}p"
    table_tag = f"{{{namespace}}}tbl"
    row_tag = f"{{{namespace}}}tr"
    cell_tag = f"{{{namespace}}}tc"

    try:
        with ZipFile(BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise DocumentError("The Word document exceeds the extraction limit.")
            with archive.open(info) as xml_file:
                xml_data = xml_file.read(MAX_DOCX_XML_BYTES + 1)
            if len(xml_data) > MAX_DOCX_XML_BYTES:
                raise DocumentError("The Word document exceeds the extraction limit.")
        if re.search(br"<!DOCTYPE|<!ENTITY", xml_data, re.IGNORECASE):
            raise DocumentError("The Word document contains unsupported XML declarations.")
        root = ElementTree.fromstring(xml_data)
        body = root.find(f".//{{{namespace}}}body")
        if body is None:
            raise DocumentError("The Word document has no readable document body.")

        parts: list[str] = []
        for item in body:
            if item.tag == paragraph_tag:
                paragraph = "".join(
                    node.text or "" for node in item.iter(text_tag)
                ).strip()
                if paragraph:
                    parts.append(paragraph)
            elif item.tag == table_tag:
                for row in item.iter(row_tag):
                    cells = []
                    for cell in row.findall(f"./{cell_tag}"):
                        cell_text = " ".join(
                            "".join(node.text or "" for node in para.iter(text_tag)).strip()
                            for para in cell.iter(paragraph_tag)
                        ).strip()
                        cells.append(cell_text)
                    if any(cells):
                        parts.append("\t".join(cells))
        text = "\n".join(parts).strip()
    except DocumentError:
        raise
    except (BadZipFile, KeyError, ElementTree.ParseError, OSError, ValueError):
        raise DocumentError("The Word document is invalid or could not be read.") from None

    if not text:
        raise DocumentError("No readable text was found in the Word document.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise DocumentError("The document exceeds the text extraction limit.")
    return ExtractedDocument((text,))


def extract_document_pages(
    source: str | Path | bytes,
    *,
    file_type: str | None = None,
) -> ExtractedDocument:
    """Extract bounded text from PDF, DOCX, TXT, or Markdown syllabus files.

    Bytes without a filename are treated as PDF for backwards compatibility.
    """
    suffix = (
        file_type.casefold() if file_type else
        Path(source).suffix.casefold() if not isinstance(source, bytes) else ".pdf"
    )
    if suffix not in SUPPORTED_SYLLABUS_FORMATS:
        supported = ", ".join(SUPPORTED_SYLLABUS_FORMATS)
        raise DocumentError(f"Unsupported document type. Use {supported}.")
    if suffix == ".pdf":
        return extract_pdf_pages(source)

    data = _read_document_bytes(source)
    if suffix in {".txt", ".md"}:
        return _extract_plain_text(data)
    return _extract_docx_text(data)
