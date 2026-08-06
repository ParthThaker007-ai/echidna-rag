# auth.py
#
# Real API-key authentication as FastAPI dependencies.
# Uses secrets.compare_digest to avoid timing attacks: normal string
# comparison (==) can leak how many leading characters matched based
# on how long the comparison takes, which an attacker can exploit
# over many attempts. compare_digest always takes the same time
# regardless of where the mismatch is.

import secrets

from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader

from config import settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _matches_any(api_key: str, valid_keys: set[str]) -> bool:
    return any(secrets.compare_digest(api_key, valid_key) for valid_key in valid_keys)


def verify_admin_key(api_key: str = Security(api_key_header)) -> str:
    """Full access - required for anything that changes data: uploading
    or deleting documents. Only keys from API_KEYS pass this check -
    demo keys are deliberately rejected here."""
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Include it in the X-API-Key header.",
        )

    if not _matches_any(api_key, settings.valid_api_keys):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key, or this action needs a full-access key (a demo key won't work here).",
        )

    return api_key


def verify_any_key(api_key: str = Security(api_key_header)) -> str:
    """Read/query access - accepts EITHER a full-access key OR a demo
    key. Used for endpoints that are safe to expose in a public demo
    (asking questions, viewing the document list) but never for
    upload/delete."""
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Include it in the X-API-Key header.",
        )

    if not (_matches_any(api_key, settings.valid_api_keys) or _matches_any(api_key, settings.valid_demo_keys)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return api_key