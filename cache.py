# cache.py
#
# Implements the cache-aside pattern: before doing expensive work
# (retrieval + rerank + generation + validation), check if we've
# already answered this exact query recently. If yes, return the
# cached result instantly and skip the LLM calls entirely. If no,
# do the work, then store the result for next time.

import hashlib
import json
import logging

import redis

from config import settings

logger = logging.getLogger(__name__)


class QueryCache:
    def __init__(self):
        if not settings.redis_host:
            logger.warning("REDIS_HOST not set - caching disabled")
            self.client: redis.Redis | None = None
            return

        self.client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            ssl=settings.redis_ssl,
            decode_responses=True,  # get str back instead of bytes
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        try:
            self.client.ping()
            logger.info("Connected to Redis at %s:%s", settings.redis_host, settings.redis_port)
        except redis.RedisError:
            logger.exception("Could not connect to Redis - caching disabled for this run")
            self.client = None

    @staticmethod
    def _make_key(query: str, n_results: int) -> str:
        # Hash the query instead of using it raw as the key:
        # - keys stay a fixed, short length regardless of query length
        # - avoids issues with special characters/whitespace in raw text
        # - n_results is included because the same query with a
        #   different n_results can legitimately produce a different answer
        raw = f"{query.strip().lower()}::{n_results}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"query_cache:{digest}"

    def get(self, query: str, n_results: int) -> dict | None:
        if self.client is None:
            return None
        key = self._make_key(query, n_results)
        try:
            cached = self.client.get(key)
        except redis.RedisError:
            logger.exception("Redis GET failed - treating as cache miss")
            return None
        if cached is None:
            return None
        logger.info("Cache HIT for key %s", key)
        return json.loads(cached)

    def set(self, query: str, n_results: int, value: dict) -> None:
        if self.client is None:
            return
        key = self._make_key(query, n_results)
        try:
            self.client.setex(key, settings.cache_ttl_seconds, json.dumps(value))
        except redis.RedisError:
            logger.exception("Redis SET failed - continuing without caching this result")


query_cache = QueryCache()