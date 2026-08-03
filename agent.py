# agent.py
#
# The core agent: a LangGraph state machine that retrieves a wide pool
# of candidate chunks, reranks them with a cross-encoder for real
# relevance scoring, generates a draft answer from the top reranked
# chunks, validates it, and retries with a wider pool if validation
# fails - up to max_retries times.

import logging
from typing import TypedDict, List

from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder
from langgraph.graph import StateGraph, END

from config import settings

logger = logging.getLogger(__name__)


class Chunk(TypedDict):
    text: str
    metadata: dict


class AgentState(TypedDict):
    query: str
    n_results: int
    candidate_chunks: List[Chunk]  # wide pool, pre-rerank
    chunks: List[Chunk]  # top-k, post-rerank - what actually goes to the LLM
    answer: str
    is_valid: bool
    attempt: int
    max_retries: int


class RAGAgent:
    """Wraps the full retrieve -> rerank -> generate -> validate -> retry
    loop as a reusable object, built once at startup and reused across
    every request."""

    def __init__(self):
        self.groq_client = Groq(api_key=settings.groq_api_key)

        chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        self.collection = chroma_client.get_or_create_collection(
            name=settings.collection_name,
            embedding_function=embedding_fn,
        )

        # A cross-encoder scores a (query, chunk) pair directly, jointly -
        # this is more accurate than comparing two separately-computed
        # embedding vectors (what the initial retrieval step does), but
        # too slow to run over an entire large collection. So the pattern
        # is: cheap bi-encoder vector search narrows thousands of chunks
        # down to a small candidate pool, then the slower-but-smarter
        # cross-encoder reranks just that pool.
        self.reranker = CrossEncoder(settings.rerank_model)

        self.graph = self._build_graph()

    # ---- Reusable core methods (shared by the graph nodes below AND
    # the streaming endpoint in main.py, so the logic exists in exactly
    # one place instead of being duplicated for the streaming path) ----

    def retrieve_candidates(self, query: str, n_results: int) -> List[Chunk]:
        candidate_count = n_results * settings.retrieval_candidates_multiplier
        results = self.collection.query(query_texts=[query], n_results=candidate_count)
        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
        return [{"text": doc, "metadata": meta or {}} for doc, meta in zip(docs, metas)]

    def rerank(self, query: str, candidates: List[Chunk], n_results: int) -> List[Chunk]:
        if not candidates:
            return []
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _score in ranked[:n_results]]

    def retrieve_and_rerank(self, query: str, n_results: int) -> List[Chunk]:
        candidates = self.retrieve_candidates(query, n_results)
        return self.rerank(query, candidates, n_results)

    def build_system_prompt(self, chunks: List[Chunk]) -> str:
        context = "\n\n".join(c["text"] for c in chunks)
        return (
            "You are a helpful assistant. Answer using ONLY the context below. "
            "If the answer isn't in the context, say "
            "'I don't have enough information to answer that.'\n\n"
            f"Context:\n{context}"
        )

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        response = self.groq_client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": self.build_system_prompt(chunks)},
                {"role": "user", "content": query},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content

    def generate_stream(self, query: str, chunks: List[Chunk]):
        """Yields text deltas as they arrive from Groq, instead of
        waiting for the full completion. Used by the /query/stream
        endpoint for a token-by-token chat-like experience."""
        stream = self.groq_client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": self.build_system_prompt(chunks)},
                {"role": "user", "content": query},
            ],
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def validate(self, query: str, answer: str, chunks: List[Chunk]) -> bool:
        context = "\n\n".join(c["text"] for c in chunks)
        prompt = (
            "You are a strict fact-checker. Given the CONTEXT and an ANSWER, "
            "determine if the answer is fully supported by the context.\n\n"
            f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
            "Respond with exactly one word: SUPPORTED or UNSUPPORTED."
        )
        response = self.groq_client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        result = response.choices[0].message.content
        return result.strip().upper().startswith("SUPPORTED")

    # ---- Graph nodes (thin wrappers around the reusable methods above) ----

    def _retrieve_node(self, state: AgentState) -> dict:
        logger.info("Retrieving candidates (attempt=%s)", state["attempt"])
        return {"candidate_chunks": self.retrieve_candidates(state["query"], state["n_results"])}

    def _rerank_node(self, state: AgentState) -> dict:
        top_chunks = self.rerank(state["query"], state["candidate_chunks"], state["n_results"])
        logger.info(
            "Reranked %d candidates -> top %d selected",
            len(state["candidate_chunks"]),
            len(top_chunks),
        )
        return {"chunks": top_chunks}

    def _generate_node(self, state: AgentState) -> dict:
        return {"answer": self.generate(state["query"], state["chunks"])}

    def _validate_node(self, state: AgentState) -> dict:
        is_valid = self.validate(state["query"], state["answer"], state["chunks"])
        logger.info("Validation: %s", "PASSED" if is_valid else "FAILED")
        return {"is_valid": is_valid, "attempt": state["attempt"] + 1}

    def _widen_node(self, state: AgentState) -> dict:
        return {"n_results": state["n_results"] + 2}

    # ---- Routing ----

    def _route_after_validation(self, state: AgentState) -> str:
        if state["is_valid"] or state["attempt"] > state["max_retries"]:
            return "end"
        return "retry"

    # ---- Graph assembly ----

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("rerank", self._rerank_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("validate", self._validate_node)
        graph.add_node("widen", self._widen_node)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "generate")
        graph.add_edge("generate", "validate")
        graph.add_conditional_edges(
            "validate",
            self._route_after_validation,
            {"end": END, "retry": "widen"},
        )
        graph.add_edge("widen", "retrieve")

        return graph.compile()

    def run(self, query: str, n_results: int | None = None) -> dict:
        initial_state: AgentState = {
            "query": query,
            "n_results": n_results or settings.default_n_results,
            "candidate_chunks": [],
            "chunks": [],
            "answer": "",
            "is_valid": False,
            "attempt": 1,
            "max_retries": settings.max_retries,
        }
        return self.graph.invoke(initial_state)