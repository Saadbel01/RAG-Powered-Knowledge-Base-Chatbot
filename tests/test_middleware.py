from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from rag_chatbot.api import middleware


def test_check_rate_limit_uses_wall_clock_time(monkeypatch):
    script = MagicMock(return_value=1)
    redis_client = MagicMock()
    redis_client.register_script.return_value = script

    monkeypatch.setattr(middleware, "_get_redis", lambda: redis_client)
    monkeypatch.setattr(middleware, "time", lambda: 1700000000.5)

    middleware.check_rate_limit("alice", capacity=5, refill_rate=2.0)

    script.assert_called_once_with(
        keys=["ratelimit:alice"],
        args=[5, 2.0, 1700000000.5],
    )


def test_check_rate_limit_raises_429_when_denied(monkeypatch):
    script = MagicMock(return_value=0)
    redis_client = MagicMock()
    redis_client.register_script.return_value = script

    monkeypatch.setattr(middleware, "_get_redis", lambda: redis_client)

    with pytest.raises(HTTPException) as exc_info:
        middleware.check_rate_limit("bob")

    assert exc_info.value.status_code == 429
    assert "bob" in exc_info.value.detail
