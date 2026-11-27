from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_chatbot.api import main as api_main
from rag_chatbot.api.main import app


@pytest.fixture
def client(monkeypatch):
    """
    Create a TestClient with mocked application state and lifespan.

    The no-op lifespan avoids Pinecone startup calls in API unit tests.

    The chain mock returns a fixed answer string so tests are deterministic.
    """
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "The voltage limit is 48V."
    monkeypatch.setattr(api_main, "check_rate_limit", lambda user_id: None)
    monkeypatch.setattr(api_main._cache, "get", lambda question: None)
    monkeypatch.setattr(api_main._cache, "set", lambda question, answer: None)

    @asynccontextmanager
    async def mock_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", mock_lifespan)

    with TestClient(app) as c:
        app.state.chain = mock_chain
        app.state.retriever = MagicMock()

        yield c


def test_health_endpoint_returns_ok(client):
    """GET /health must return HTTP 200 with status 'ok'."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_returns_expected_shape(client):
    """
    POST /ask must return HTTP 200 with answer,
    latency_ms, and request_id.
    """
    response = client.post(
        "/ask",
        json={
            "question": "What is the voltage limit?",
            "user_id": "test",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "answer" in data
    assert "latency_ms" in data
    assert "request_id" in data
    assert isinstance(data["latency_ms"], int)


def test_ask_rejects_short_question(client):
    """Questions shorter than 5 characters must return HTTP 422."""
    response = client.post(
        "/ask",
        json={
            "question": "Hi",
            "user_id": "test",
        },
    )

    # Pydantic's min_length=5 triggers 422 Unprocessable Entity
    assert response.status_code == 422


def test_metrics_endpoint_returns_counters(client):
    """GET /metrics must return HTTP 200 with total_requests field."""
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "total_requests" in response.json()


def test_async_ask_enqueues_job(client, monkeypatch):
    task = SimpleNamespace(id="job-123")
    delay = MagicMock(return_value=task)
    monkeypatch.setattr(api_main.run_rag_task, "delay", delay)

    response = client.post(
        "/ask",
        json={
            "question": "What is the voltage limit?",
            "user_id": "test",
            "async_run": True,
        },
    )

    assert response.status_code == 202
    assert response.json() == {
        "job_id": "job-123",
        "status": "queued",
        "poll_url": "/result/job-123",
    }
    delay.assert_called_once_with("What is the voltage limit?", "test")


def test_async_ask_returns_cached_answer_without_enqueuing(client, monkeypatch):
    monkeypatch.setattr(api_main._cache, "get", lambda question: "Cached answer.")
    delay = MagicMock()
    monkeypatch.setattr(api_main.run_rag_task, "delay", delay)

    response = client.post(
        "/ask",
        json={
            "question": "What is the voltage limit?",
            "user_id": "test",
            "async_run": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Cached answer."
    delay.assert_not_called()


@pytest.mark.parametrize(
    ("state", "result", "expected"),
    [
        ("PENDING", None, {"status": "queued"}),
        ("STARTED", None, {"status": "started"}),
        ("SUCCESS", {"answer": "It is 48V."}, {
            "status": "success",
            "answer": "It is 48V.",
        }),
        ("FAILURE", RuntimeError("Worker failed"), {
            "status": "failure",
            "error": "Worker failed",
        }),
    ],
)
def test_result_endpoint_reports_task_state(
    client,
    monkeypatch,
    state,
    result,
    expected,
):
    monkeypatch.setattr(
        api_main.celery_app,
        "AsyncResult",
        lambda job_id: SimpleNamespace(state=state, result=result),
    )

    response = client.get("/result/job-123")

    assert response.status_code == 200
    assert response.json() == {"job_id": "job-123", **expected}
