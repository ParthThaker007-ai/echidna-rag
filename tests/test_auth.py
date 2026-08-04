# tests/test_auth.py

import pytest
from fastapi import HTTPException

from auth import verify_api_key


def test_valid_key_passes():
    # conftest.py sets API_KEYS=test-api-key
    result = verify_api_key(api_key="test-api-key")
    assert result == "test-api-key"


def test_missing_key_raises_401():
    with pytest.raises(HTTPException) as exc_info:
        verify_api_key(api_key=None)
    assert exc_info.value.status_code == 401


def test_wrong_key_raises_401():
    with pytest.raises(HTTPException) as exc_info:
        verify_api_key(api_key="totally-wrong-key")
    assert exc_info.value.status_code == 401
