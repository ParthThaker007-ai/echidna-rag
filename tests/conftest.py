# tests/conftest.py
#
# Settings() requires GROQ_API_KEY at minimum (see config.py) - without
# this, importing config (which every module does) fails immediately
# in CI. Setting dummy values here, before any app module is imported,
# lets tests exercise real logic without needing real credentials.

import os

os.environ.setdefault("GROQ_API_KEY", "test-key-not-real")
os.environ.setdefault("API_KEYS", "test-api-key")
