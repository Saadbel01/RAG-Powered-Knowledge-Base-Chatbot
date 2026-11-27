import uuid
from collections import defaultdict
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from rag_chatbot.api.cache import ResponseCache
from rag_chatbot.api.middleware import check_rate_limit
from rag_chatbot.api.models import (
    AskRequest,
    AskResponse,
    HealthResponse,
    JobResponse,
    MetricsResponse,
    ResultResponse,
)
from rag_chatbot.api.tasks import celery_app, run_rag_task
from rag_chatbot.generation.chain import ask_with_retry, create_rag_chain
from rag_chatbot.ingestion.embedder import fetch_all_chunks_from_pinecone
from rag_chatbot.retrieval.retriever import HybridRetriever

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(colors=True),
    ]
)

log = structlog.get_logger(__name__)

_metrics: dict[str, int | float] = defaultdict(int)
_cache = ResponseCache(ttl_seconds=86400)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("startup.begin")

    # 1. Fetch all chunks from Pinecone
    log.info("startup.corpus_load")
    all_chunks = fetch_all_chunks_from_pinecone()

    # 2. Pass all_chunks to enable BM25
    retriever = HybridRetriever(all_chunks=all_chunks)

    app.state.retriever = retriever
    app.state.chain = create_rag_chain(retriever)
    log.info("startup.done", chunks=len(all_chunks))

    yield

    log.info("shutdown.complete")


app = FastAPI(
    title="RAG Chatbot API",
    version="0.1.0",
    description="Answers questions about your documents using RAG.",
    lifespan=lifespan

)


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    if hasattr(request.app.state, "chain"):
        return HealthResponse(status="ok", pinecone=True, groq=True)
    else:
        return HealthResponse(status="degraded", pinecone=False, groq=False)


@app.post(
    "/ask",
    response_model=AskResponse | JobResponse,
    tags=["rag"],
)
async def ask(
    ask_request: AskRequest,
    request: Request,
    response: Response,
) -> AskResponse | JobResponse:
    request_id = str(uuid.uuid4())
    log.info("ask.received", request_id=request_id,
             user=ask_request.user_id,
             question_preview=ask_request.question[:60])

    await run_in_threadpool(check_rate_limit, ask_request.user_id)

    cached = await run_in_threadpool(_cache.get, ask_request.question)

    if cached:
        _metrics["cache_hits"] += 1
        _metrics["total_requests"] += 1
        log.info("ask.cache_hit", request_id=request_id)
        return AskResponse(answer=cached, latency_ms=0, request_id=request_id)

    if ask_request.async_run:
        try:
            task = await run_in_threadpool(
                run_rag_task.delay,
                ask_request.question,
                ask_request.user_id,
            )
        except Exception as exc:
            log.error(
                "ask.enqueue_failed",
                request_id=request_id,
                error=str(exc),
            )
            raise HTTPException(
                status_code=503,
                detail="Task queue temporarily unavailable.",
            ) from exc

        _metrics["total_requests"] += 1
        response.status_code = 202
        return JobResponse(
            job_id=task.id,
            status="queued",
            poll_url=f"/result/{task.id}",
        )

    try:
        response = await run_in_threadpool(
            ask_with_retry,
            request.app.state.chain,
            ask_request.question,
        )
    except Exception as exc:
        log.error("ask.failed", request_id=request_id, error=str(exc))
        raise HTTPException(status_code=503,
                            detail="LLM temporarily unavailable.") from exc

    await run_in_threadpool(
        _cache.set,
        ask_request.question,
        response["answer"],
    )

    _metrics["total_requests"] += 1
    _metrics["groq_calls"] += 1
    _metrics["total_latency"] += response["latency_ms"]

    return AskResponse(
        answer=response["answer"],
        latency_ms=response["latency_ms"],
        request_id=request_id
    )


def _read_task_result(job_id: str) -> tuple[str, object | None]:
    task = celery_app.AsyncResult(job_id)
    state = task.state
    if state in {"SUCCESS", "FAILURE", "REVOKED"}:
        return state, task.result
    return state, None


@app.get(
    "/result/{job_id}",
    response_model=ResultResponse,
    response_model_exclude_unset=True,
    tags=["rag"],
)
async def get_result(job_id: str) -> ResultResponse:
    state, result = await run_in_threadpool(_read_task_result, job_id)

    if state == "PENDING":
        return ResultResponse(job_id=job_id, status="queued")
    if state in {"STARTED", "RETRY"}:
        return ResultResponse(job_id=job_id, status="started")
    if state == "SUCCESS":
        if not isinstance(result, dict) or not isinstance(
            result.get("answer"), str
        ):
            log.error("result.invalid_task_result", job_id=job_id)
            return ResultResponse(
                job_id=job_id,
                status="failure",
                error="Task returned an invalid result.",
            )
        return ResultResponse(
            job_id=job_id,
            status="success",
            answer=result["answer"],
        )

    return ResultResponse(
        job_id=job_id,
        status="failure",
        error=str(result) if result else "Task failed.",
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["ops"])
def metrics() -> MetricsResponse:
    """Exposes simple request counters for monitoring dashboards."""
    total = _metrics["total_requests"]
    hits = _metrics["cache_hits"]
    groq = _metrics["groq_calls"]
    lat = _metrics["total_latency"]

    return MetricsResponse(
        total_requests=total,
        cache_hits=hits,
        cache_hit_rate=round(hits / total, 3) if total else 0.0,
        avg_latency_ms=round(lat / groq, 1) if groq else 0.0,
        groq_calls=groq
    )


def start() -> None:
    import uvicorn

    uvicorn.run(
        "rag_chatbot.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )


if __name__ == "__main__":
    start()
