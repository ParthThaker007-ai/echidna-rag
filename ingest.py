# ingest.py
#
# CLI wrapper for bulk/local ingestion. Uses the same ingestion.py
# logic as the /documents API endpoint - see that file for the
# chunking and metadata details.
#
# Usage:
#   python ingest.py sample.txt
#   python ingest.py sample.txt other_doc.pdf report.pdf

import sys
import logging
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from config import settings
from ingestion import ingest_bytes, SUPPORTED_EXTENSIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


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
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.error("Unsupported file type: %s (supported: %s)", fp, SUPPORTED_EXTENSIONS)
            continue
        total += ingest_bytes(path.name, path.read_bytes(), collection)

    logger.info("Done. %d total chunk(s) in collection '%s'.", total, settings.collection_name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file1> [file2] [file3] ...")
        print(f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        sys.exit(1)
    main(sys.argv[1:])