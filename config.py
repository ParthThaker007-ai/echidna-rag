# config.py
#
# Central, typed configuration. Never scatter os.environ.get() calls
# throughout the codebase - everything reads from this one place.

import os

# Must be set BEFORE sentence_transformers / huggingface_hub is imported anywhere,
# so we set it here at the very top of the first module that gets imported.
# This skips the ~15+ network HEAD requests HF does to re-validate a cached
# model on every startup, once the model has been downloaded at least once.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Required - startup fails loudly if missing from .env
    groq_api_key: str

    redis_host: str = ""
    redis_port: int = 6379
    redis_password: str = ""
    redis_ssl: bool = True  # Upstash and most managed Redis providers require TLS
    cache_ttl_seconds: int = 3600

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_audit_topic: str = "audit.log"
    kafka_validation_failed_topic: str = "validation.failed"

    # Optional, with sensible defaults - override via .env if needed
    groq_model: str = "llama-3.1-8b-instant"
    embedding_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_path: str = "./chroma_data"
    collection_name: str = "my_documents"
    max_retries: int = 2
    default_n_results: int = 2

    # how many candidates to pull from the vector DB before reranking
    # down to n_results - wider net first, then the cross-encoder
    # picks the truly best matches from that pool
    retrieval_candidates_multiplier: int = 4

    # Full-access keys: can query AND upload/delete documents. Only
    # you should ever hold one of these - never bake one into the
    # frontend or hand it to anyone viewing a demo.
    api_keys: str = ""  # comma-separated keys, loaded from .env

    # Read-only / demo keys: can query and view the documents list,
    # but the endpoints that add or remove documents reject these.
    # Safe to bake into a public demo build - worst case someone
    # burns your query rate limit, they can't touch your data.
    demo_api_keys: str = ""  # comma-separated keys, loaded from .env

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def valid_api_keys(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def valid_demo_keys(self) -> set[str]:
        return {k.strip() for k in self.demo_api_keys.split(",") if k.strip()}


settings = Settings()