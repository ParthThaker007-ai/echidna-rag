# tests/test_cache.py

from cache import QueryCache


def test_same_query_and_n_results_produce_same_key():
    key1 = QueryCache._make_key("What is Akash?", 2)
    key2 = QueryCache._make_key("What is Akash?", 2)
    assert key1 == key2


def test_different_n_results_produce_different_keys():
    key1 = QueryCache._make_key("What is Akash?", 2)
    key2 = QueryCache._make_key("What is Akash?", 4)
    assert key1 != key2


def test_case_and_whitespace_insensitive():
    key1 = QueryCache._make_key("What is Akash?", 2)
    key2 = QueryCache._make_key("  WHAT IS AKASH?  ", 2)
    assert key1 == key2


def test_key_has_expected_prefix():
    key = QueryCache._make_key("test", 2)
    assert key.startswith("query_cache:")


def test_disabled_when_no_redis_host_configured():
    # In CI, REDIS_HOST is unset, so the cache should disable itself
    # rather than fail - get()/set() become safe no-ops.
    cache = QueryCache()
    assert cache.client is None
    assert cache.get("anything", 2) is None
    cache.set("anything", 2, {"answer": "x"})  # should not raise
