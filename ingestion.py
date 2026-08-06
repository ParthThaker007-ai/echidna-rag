# ingestion.py
#
# Shared ingestion logic: chunking, metadata, and writing to the
# ChromaDB collection. Used by BOTH ingest.py (CLI, for bulk/local
# use) and the /documents upload endpoint in main.py (for adding
# documents at runtime via the API) - one implementation, so chunking
# behavior never silently drifts between the two paths.

import csv
import io
import logging
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from openpyxl import load_workbook

logger = logging.getLogger(__name__)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# Added .xlsx and .csv so spreadsheets can be uploaded and ingested
# the same way as text/PDF - no separate manual step needed.
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".xlsx", ".csv"}


def _rows_to_text(rows: list[list[str]]) -> str:
    """Turns a list of spreadsheet rows into plain text the embedding
    model / LLM can read - one line per row, cells separated by ' | '.
    Empty trailing cells are dropped so rows don't end in a wall of
    ' | | | '."""
    lines = []
    for row in rows:
        cells = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def extract_text_pages_from_bytes(filename: str, content: bytes) -> list[tuple[str, int | None]]:
    """Returns a list of (text, page_number) tuples. page_number is
    None for plain text/spreadsheet files (no page concept there).
    Works from in-memory bytes so callers don't need to write to disk
    first - useful for both CLI file reads and API upload bodies."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((text, i))
        return pages
    elif suffix in (".txt", ".md"):
        return [(content.decode("utf-8"), None)]
    elif suffix == ".xlsx":
        # Each sheet becomes its own "page" so a workbook with several
        # tabs doesn't get all mashed into one undifferentiated blob -
        # the sheet name is kept as a header line inside the text so
        # the model (and citations) can still tell you which tab an
        # answer came from.
        wb = load_workbook(io.BytesIO(content), data_only=True, read_only=True)
        pages = []
        for sheet in wb.worksheets:
            rows = [list(row) for row in sheet.iter_rows(values_only=True)]
            text = _rows_to_text(rows)
            if text.strip():
                pages.append((f"Sheet: {sheet.title}\n{text}", None))
        return pages
    elif suffix == ".csv":
        text_str = content.decode("utf-8-sig", errors="ignore")
        reader = csv.reader(io.StringIO(text_str))
        rows = list(reader)
        text = _rows_to_text(rows)
        return [(text, None)] if text.strip() else []
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def ingest_bytes(filename: str, content: bytes, collection) -> int:
    """Chunks the given file content and upserts it into the collection.
    Returns the number of chunks written."""
    pages = extract_text_pages_from_bytes(filename, content)

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    chunk_counter = 0
    for text, page_number in pages:
        for chunk in splitter.split_text(text):
            documents.append(chunk)
            metadata = {"source": filename, "chunk_index": chunk_counter}
            if page_number is not None:
                metadata["page"] = page_number
            metadatas.append(metadata)
            ids.append(f"{filename}::chunk_{chunk_counter}")
            chunk_counter += 1

    if not documents:
        logger.warning("No text extracted from %s - nothing ingested", filename)
        return 0

    # upsert (not add): re-ingesting the same filename overwrites its
    # old chunks by id instead of erroring on duplicates or leaving
    # stale chunks behind from a previous version of the file.
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    logger.info("Ingested %d chunk(s) from %s", len(documents), filename)
    return len(documents)