"""Local document loaders with explicit optional-dependency and parse errors."""

import csv
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .cleaning import clean_text
from .config import IngestionConfig
from .models import Document, EmptyDocumentError, IngestionError, MissingDependencyError

LOGGER = logging.getLogger(__name__)


def _optional_import(module_name: str, package_name: str):
    try:
        return __import__(module_name, fromlist=["*"])
    except ImportError as exc:
        raise MissingDependencyError(
            "This file type requires the optional package {!r}; install it with `pip install {}`".format(
                module_name, package_name
            )
        ) from exc


def _load_pdf(path: Path, config: IngestionConfig) -> Tuple[str, List[Dict[str, int]]]:
    pypdf = _optional_import("pypdf", "pypdf")
    try:
        reader = pypdf.PdfReader(str(path), strict=True)
        if reader.is_encrypted:
            raise IngestionError("PDF is encrypted: {!s}".format(path))
        page_texts = [page.extract_text() or "" for page in reader.pages]
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("Could not parse PDF {!s}: {}".format(path, exc)) from exc

    if config.ocr_scanned_pdfs and any(not text.strip() for text in page_texts):
        fitz = _optional_import("fitz", "pymupdf")
        pytesseract = _optional_import("pytesseract", "pytesseract")
        image_module = _optional_import("PIL.Image", "Pillow")
        try:
            with fitz.open(str(path)) as pdf:
                for index, text in enumerate(page_texts):
                    if text.strip():
                        continue
                    page = pdf.load_page(index)
                    image_bytes = page.get_pixmap(dpi=200).tobytes("png")
                    image = image_module.open(io.BytesIO(image_bytes))
                    page_texts[index] = pytesseract.image_to_string(
                        image, lang=config.ocr_language
                    )
        except Exception as exc:
            raise IngestionError(
                "OCR failed for PDF {!s}; verify PyMuPDF, Tesseract, and OCR language {!r}: {}".format(
                    path, config.ocr_language, exc
                )
            ) from exc
    cleaned_pages = [clean_text(page_text) for page_text in page_texts]
    page_spans = []
    offset = 0
    for page_number, page_text in enumerate(cleaned_pages, 1):
        if page_text:
            page_spans.append(
                {
                    "page": page_number,
                    "start": offset,
                    "end": offset + len(page_text),
                }
            )
        offset += len(page_text) + 2
    return "\n\n".join(cleaned_pages), page_spans


def _load_docx(path: Path) -> str:
    docx = _optional_import("docx", "python-docx")
    try:
        document = docx.Document(str(path))
        lines = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(lines)
    except Exception as exc:
        raise IngestionError("Could not parse DOCX {!s}: {}".format(path, exc)) from exc


def _load_html(path: Path) -> str:
    bs4 = _optional_import("bs4", "beautifulsoup4")
    try:
        soup = bs4.BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
        for element in soup(("script", "style", "noscript", "template")):
            element.decompose()
        return soup.get_text(separator="\n")
    except Exception as exc:
        raise IngestionError("Could not parse HTML {!s}: {}".format(path, exc)) from exc


def _load_csv(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as csv_file:
            rows = list(csv.reader(csv_file))
    except (OSError, csv.Error) as exc:
        raise IngestionError("Could not parse CSV {!s}: {}".format(path, exc)) from exc
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)


def load_document(
    path: str, config: Optional[IngestionConfig] = None
) -> Document:
    config = config or IngestionConfig()
    source_path = Path(path)
    if not source_path.exists():
        raise IngestionError("Source file does not exist: {!s}".format(source_path))
    if not source_path.is_file():
        raise IngestionError("Source path is not a file: {!s}".format(source_path))
    if source_path.stat().st_size == 0:
        raise EmptyDocumentError("Source file is empty: {!s}".format(source_path))

    suffix = source_path.suffix.lower()
    LOGGER.info("Loading %s", source_path)
    metadata = {}
    if suffix in (".txt", ".md", ".markdown"):
        try:
            text = source_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise IngestionError("Could not read {!s}: {}".format(source_path, exc)) from exc
    elif suffix == ".pdf":
        text, metadata["page_spans"] = _load_pdf(source_path, config)
    elif suffix == ".docx":
        text = _load_docx(source_path)
    elif suffix in (".html", ".htm"):
        text = _load_html(source_path)
    elif suffix == ".csv":
        text = _load_csv(source_path)
    else:
        raise IngestionError("Unsupported file extension {!r}: {!s}".format(suffix, source_path))

    text = clean_text(text)
    if not text:
        raise EmptyDocumentError("No extractable text found in {!s}".format(source_path))
    metadata.update({
        "source": str(source_path.resolve()),
        "file_name": source_path.name,
        "extension": suffix,
        "size_bytes": source_path.stat().st_size,
    })
    return Document(text=text, source=metadata["source"], metadata=metadata)
