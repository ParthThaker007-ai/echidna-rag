# ingest.py
#
# Loads one or more documents (.txt or .pdf) into the shared ChromaDB
# collection, using a real recursive, overlap-aware text splitter
# instead of naive blank-line splitting, and attaching metadata
# (source file, chunk index, page number for PDFs) to every chunk.
#
# Usage:
#   python ingest.py sample.txt
#   python ingest.py sample.txt other_doc.pdf report.pdf

import sys
import logging
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# chunk_size and chunk_overlap are in characters here (simple, predictable).
# ~1000 chars is roughly 200-250 tokens for English text - a reasonable
# default chunk size for retrieval. overlap keeps context from being lost
# right at a chunk boundary (e.g. a sentence that starts in one chunk and
# finishes in the next still appears whole in at least one chunk).
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    # Tries these separators in order - paragraph, then line, then
    # sentence-ish, then word, then character - falling back only when
    # a larger unit doesn't fit. This is why it's "recursive": it
    # doesn't blindly cut at a fixed character count.
    separators=["\n\n", "\n", ". ", " ", ""],
)


def extract_text_pages(file_path: Path) -> list[tuple[str, int | None]]:
    """Returns a list of (text, page_number) tuples.
    page_number is None for plain text files (no page concept)."""
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((text, i))
        return pages
    elif file_path.suffix.lower() in (".txt", ".md"):
        text = file_path.read_text(encoding="utf-8")
        return [(text, None)]
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")


def ingest_file(file_path: Path, collection):
    pages = extract_text_pages(file_path)

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    chunk_counter = 0
    for text, page_number in pages:
        chunks = splitter.split_text(text)
        for chunk in chunks:
            documents.append(chunk)
            metadata = {"source": file_path.name, "chunk_index": chunk_counter}
            if page_number is not None:
                metadata["page"] = page_number
            metadatas.append(metadata)
            ids.append(f"{file_path.name}::chunk_{chunk_counter}")
            chunk_counter += 1

    if not documents:
        logger.warning("No text extracted from %s - skipping", file_path)
        return 0

    # upsert (not add) so re-running ingestion on an updated file
    # overwrites old chunks instead of erroring on duplicate ids
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    logger.info("Ingested %d chunk(s) from %s", len(documents), file_path.name)
    return len(documents)


def main(file_paths: list[str]):
    chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )
    collection = chroma_client.get_or_create_collection(
        name=settings.collection_name,
        embedding_function=embedding_fn,
    )

    total = 0
    for fp in file_paths:
        path = Path(fp)
        if not path.exists():
            logger.error("File not found: %s", fp)
            continue
        total += ingest_file(path, collection)

    logger.info("Done. %d total chunk(s) in collection '%s'.", total, settings.collection_name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file1> [file2] [file3] ...")
        print("Supported: .txt, .md, .pdf")
        sys.exit(1)
    main(sys.argv[1:])