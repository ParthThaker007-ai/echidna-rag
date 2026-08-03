# auth.py
#
# Real API-key authentication as a FastAPI dependency.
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


def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Include it in the X-API-Key header.",
        )

    is_valid = any(
        secrets.compare_digest(api_key, valid_key)
        for valid_key in settings.valid_api_keys
    )

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return api_key