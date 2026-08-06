# main.py
#
# The FastAPI application. Run with:
#   uvicorn main:app --reload
# Then open http://127.0.0.1:8000/docs

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse

# Rate limiting - protects the free Groq / Render tier from being
# exhausted by one runaway client (or anyone who gets hold of the
# API key) hammering the endpoints that actually cost money/quota.
# Limits are per-IP by default.
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# Logging MUST be configured before importing anything that logs at
# import time (cache.py connects to Redis and logs the result as soon
# as it's imported, not inside a function) - otherwise those INFO-level
# logs get silently dropped by Python's default logging config.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

from config import settings  # noqa: F401,E402 - importing this early sets HF_HUB_OFFLINE
from schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Citation,
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentInfo,
    DocumentDeleteResponse,
)  # noqa: E402
from auth import verify_admin_key, verify_any_key  # noqa: E402
from agent import RAGAgent  # noqa: E402
from cache import query_cache  # noqa: E402
from kafka_producer import event_publisher  # noqa: E402
from ingestion import ingest_bytes, SUPPORTED_EXTENSIONS  # noqa: E402

agent_instance: RAGAgent | None = None

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: build the agent (loads the embedding model, connects to
    # Chroma, compiles the LangGraph graph) exactly once.
    global agent_instance
    logger.info("Initializing RAG agent...")
    agent_instance = RAGAgent()
    logger.info("Agent ready.")

    # Self-healing seed step: on hosts with no persistent disk (e.g.
    # Render's free tier), chroma_data is wiped on every restart. If
    # the collection comes up empty and a "seed_docs/" folder is
    # bundled in the image/repo, re-ingest it automatically so the
    # app isn't stuck with zero documents after every spin-down.
    # Harmless no-op on platforms with real persistent storage, since
    # the collection won't be empty there.
    try:
        existing_count = agent_instance.collection.count()
        seed_dir = Path("seed_docs")
        if existing_count == 0 and seed_dir.is_dir():
            seed_files = [
                f for f in seed_dir.iterdir()
                if f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            if seed_files:
                logger.info("Collection is empty - seeding from %d file(s) in seed_docs/", len(seed_files))
                for f in seed_files:
                    ingest_bytes(f.name, f.read_bytes(), agent_instance.collection)
    except Exception:
        logger.exception("Seed-on-startup failed - continuing with an empty collection")

    yield
    # Shutdown: flush any Kafka messages still in-flight so we don't
    # silently drop the last few audit events when the server stops.
    if event_publisher.producer is not None:
        logger.info("Flushing pending Kafka messages...")
        event_publisher.producer.flush(timeout=5)
    logger.info("Shutting down.")


app = FastAPI(
    title="Agentic RAG API",
    version="0.1.0",
    lifespan=lifespan,
)

# Wire up slowapi: app.state.limiter is what the @limiter.limit(...)
# decorators look up, the exception handler turns a breach into a
# clean 429 response instead of an unhandled error, and the middleware
# adds the Retry-After / X-RateLimit-* headers to responses.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# Dev-only CORS: allows the local UI (opened as a file, or served from
# a different port) to call this API from the browser. allow_origins=["*"]
# is fine here because we don't use cookies/credentials (auth is via the
# X-API-Key header, not a session cookie) - never pair "*" with
# allow_credentials=True, browsers reject that combination anyway.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_ui():
    # Serves index.html at the root URL, so visiting the deployed site
    # directly shows the chat console instead of a bare 404 or the API
    # docs. include_in_schema=False keeps it out of the OpenAPI/Swagger
    # listing, since it's a page, not an API operation.
    return FileResponse("index.html")


@app.get("/health", response_model=HealthResponse)
def health_check():
    # Deliberately NOT behind auth - load balancers / uptime monitors
    # need to reach this without credentials.
    return HealthResponse(status="ok", agent_ready=agent_instance is not None)


@app.post("/query", response_model=QueryResponse)
@limiter.limit("30/hour")
def query(
    request: Request,
    body: QueryRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_any_key),
):
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")

    cached = query_cache.get(body.query, body.n_results)
    if cached is not None:
        background_tasks.add_task(
            event_publisher.publish_audit_log,
            query=body.query,
            answer=cached["answer"],
            validated=cached["validated"],
            attempts=cached["attempts_used"],
        )
        return QueryResponse(**cached, from_cache=True)

    try:
        result = agent_instance.run(body.query, n_results=body.n_results)
    except Exception as e:
        logger.exception("Agent run failed")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

    citations = [
        Citation(
            text=c["text"],
            source=c["metadata"].get("source"),
            page=c["metadata"].get("page"),
            chunk_index=c["metadata"].get("chunk_index"),
        )
        for c in result["chunks"]
    ]

    response = QueryResponse(
        answer=result["answer"],
        validated=result["is_valid"],
        attempts_used=result["attempt"],
        citations=citations,
        from_cache=False,
    )

    # BackgroundTasks: FastAPI runs these AFTER the response has already
    # been sent to the client - the user isn't waiting on Kafka at all.
    # This is the actual decoupling your original diagram was going for,
    # just without needing a separate microservice to achieve it.
    background_tasks.add_task(
        event_publisher.publish_audit_log,
        query=body.query,
        answer=result["answer"],
        validated=result["is_valid"],
        attempts=result["attempt"],
    )
    if not result["is_valid"]:
        background_tasks.add_task(
            event_publisher.publish_validation_failed,
            query=body.query,
            answer=result["answer"],
            chunks_used=[c["text"] for c in result["chunks"]],
        )

    # Only cache answers that actually passed validation - we don't want
    # to serve a known-unverified answer instantly to the next person
    # who asks the same question.
    if result["is_valid"]:
        query_cache.set(
            body.query,
            body.n_results,
            response.model_dump(exclude={"from_cache"}),
        )

    return response


@app.post("/query/stream")
@limiter.limit("30/hour")
def query_stream(request: Request, body: QueryRequest, api_key: str = Depends(verify_any_key)):
    """Streams the answer token-by-token via Server-Sent Events.

    Trade-off vs /query: this path does NOT retry on failed validation
    (streaming has already started/finished by the time we know whether
    the answer passed). Instead it streams the draft as it's generated,
    then sends one final 'done' event carrying the validation verdict
    and citations - the client can show a "verified" badge once that
    arrives, similar to the "Refined" tag in the original architecture
    doc's Adversarial Twin flow, just without the automatic retry.
    """
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")

    def event_stream():
        chunks = agent_instance.retrieve_and_rerank(body.query, body.n_results)
        full_answer_parts: list[str] = []

        for delta in agent_instance.generate_stream(body.query, chunks):
            full_answer_parts.append(delta)
            yield f"data: {json.dumps({'delta': delta})}\n\n"

        full_answer = "".join(full_answer_parts)
        is_valid = agent_instance.validate(body.query, full_answer, chunks)

        citations = [
            {
                "text": c["text"],
                "source": c["metadata"].get("source"),
                "page": c["metadata"].get("page"),
                "chunk_index": c["metadata"].get("chunk_index"),
            }
            for c in chunks
        ]

        done_payload = {
            "answer": full_answer,
            "validated": is_valid,
            "citations": citations,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB - reasonable ceiling for a
                                      # text/PDF/spreadsheet document going
                                      # through an in-memory chunking pipeline


@app.post("/documents", response_model=DocumentUploadResponse)
@limiter.limit("15/hour")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    api_key: str = Depends(verify_admin_key),
):
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(content)} bytes). Max {MAX_UPLOAD_BYTES} bytes.",
        )

    try:
        chunk_count = ingest_bytes(file.filename, content, agent_instance.collection)
    except Exception:
        logger.exception("Ingestion failed for %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to process document")

    if chunk_count == 0:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in this file (empty or unreadable).",
        )

    return DocumentUploadResponse(filename=file.filename, chunks_ingested=chunk_count)


@app.get("/documents", response_model=DocumentListResponse)
def list_documents(api_key: str = Depends(verify_any_key)):
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")

    # Chroma has no native "distinct source" query, so pull all
    # metadata and aggregate client-side. Fine at the scale a single
    # local/demo collection runs at; a high-volume production system
    # would instead maintain a separate documents table for this.
    all_items = agent_instance.collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in all_items.get("metadatas", []) or []:
        source = (meta or {}).get("source", "unknown")
        counts[source] = counts.get(source, 0) + 1

    documents = [DocumentInfo(source=src, chunk_count=cnt) for src, cnt in sorted(counts.items())]
    return DocumentListResponse(documents=documents)


@app.delete("/documents/{source}", response_model=DocumentDeleteResponse)
def delete_document(source: str, api_key: str = Depends(verify_admin_key)):
    if agent_instance is None:
        raise HTTPException(status_code=503, detail="Agent not initialized yet")

    existing = agent_instance.collection.get(where={"source": source}, include=[])
    ids_to_delete = existing.get("ids", [])

    if not ids_to_delete:
        raise HTTPException(status_code=404, detail=f"No chunks found for source '{source}'")

    agent_instance.collection.delete(ids=ids_to_delete)
    return DocumentDeleteResponse(source=source, chunks_deleted=len(ids_to_delete))