"""
Celery task queue for async RAG pipeline execution.
"""
from celery import Celery
import structlog

from rag_chatbot.config import get_settings

log = structlog.get_logger(__name__)
cfg = get_settings()

celery_app = Celery(
    "rag_chatbot",
    broker=cfg.redis_url,
    backend=cfg.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_expires=600,  # Results kept in Redis for 10 minutes
)


@celery_app.task(bind=True, max_retries=1)
def run_rag_task(self, question: str, user_id: str) -> dict:
    """Run full RAG pipeline in a background worker process."""
    from rag_chatbot.generation.chain import ask_with_retry, create_rag_chain
    from rag_chatbot.retrieval.retriever import HybridRetriever
    from rag_chatbot.ingestion.embedder import fetch_all_chunks_from_pinecone

    log.info("worker.start", task_id=self.request.id,
             user=user_id, question_preview=question[:60])

    # Initialized once per worker lifetime

    if not hasattr(run_rag_task, "_chain"):
        chunks = fetch_all_chunks_from_pinecone()
        run_rag_task._retriever = HybridRetriever(all_chunks=chunks)
        run_rag_task._chain = create_rag_chain(run_rag_task._retriever)

    try:
        result = ask_with_retry(run_rag_task._chain, question)
        log.info("worker.done", task_id=self.request.id,
                 latency_ms=result.get("latency_ms", 0))
        return result
    except Exception as exc:
        log.error("worker.error", task_id=self.request.id, error=str(exc))
        raise self.retry(exc=exc, countdown=5)


def start_worker() -> None:
    """Entry point for: uv run worker"""
    celery_app.worker_main(
        ["worker", "--loglevel=info", "--pool=solo"]
    )
