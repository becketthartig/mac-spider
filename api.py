import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import threading
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field
from mac_spider.handlers.registry import INTENT_LABELS
from mac_spider.routers.classifier import get_router
from mac_spider.routers.train_router import FEEDBACK_FILE, train_router

_retrain_lock = threading.Lock()
_training_status: dict[str, str | float | int | None] = {
    "state": "idle",  # idle | running | error
    "last_macro_f1": None,
    "feedback_count": 0,
    "error": None,
}


def _count_feedback_lines(path: Path = FEEDBACK_FILE) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and not line.lstrip().startswith("#"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload ModernBERT weights onto MPS/CPU at startup so the first query is instant
    await asyncio.to_thread(get_router)
    _training_status["feedback_count"] = _count_feedback_lines()
    yield


app = FastAPI(title="mac-spider API", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)


class AskResponse(BaseModel):
    query: str
    intent: str
    tier: int
    confidence: float
    latency_ms: float
    status: str
    response_text: str
    data: dict | None = None
    all_scores: dict[str, float]


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    correct_intent: str
    retrain_now: bool = True


def _run_retrain_and_reload() -> None:
    if not _retrain_lock.acquire(blocking=False):
        return  # Another retrain pass is already running; it will pick up the appended TSV line
    try:
        _training_status["state"] = "running"
        _training_status["error"] = None
        stats = train_router(retrain_with_feedback=True)
        get_router().reload()
        _training_status["last_macro_f1"] = stats["test_macro_f1"]
        _training_status["feedback_count"] = _count_feedback_lines()
        _training_status["state"] = "idle"
    except Exception as exc:
        _training_status["state"] = "error"
        _training_status["error"] = str(exc)
    finally:
        _retrain_lock.release()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "training": _training_status}


@app.get("/intents")
def list_intents() -> dict[str, list[str]]:
    return {"intents": INTENT_LABELS}


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest) -> AskResponse:
    router = get_router()
    route_res = await asyncio.to_thread(router.route, payload.query.strip())

    if route_res.tier == 1 and route_res.handler_result is not None:
        return AskResponse(
            query=route_res.query,
            intent=route_res.intent,
            tier=1,
            confidence=route_res.confidence,
            latency_ms=route_res.latency_ms,
            status=route_res.handler_result.status,
            response_text=route_res.handler_result.summary,
            data=route_res.handler_result.data,
            all_scores=route_res.all_scores,
        )

    return AskResponse(
        query=route_res.query,
        intent=route_res.intent,
        tier=2,
        confidence=route_res.confidence,
        latency_ms=route_res.latency_ms,
        status="pending_tier2",
        response_text=(
            f"[Tier-2 Stub -> {route_res.intent} (p={route_res.confidence:.2f})] "
            "Local RAG and MLX generation are not connected yet."
        ),
        data=None,
        all_scores=route_res.all_scores,
    )


@app.post("/feedback")
async def submit_feedback(payload: FeedbackRequest, background_tasks: BackgroundTasks) -> dict:
    if payload.correct_intent not in INTENT_LABELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid intent '{payload.correct_intent}'. Must be one of {INTENT_LABELS}.",
        )

    clean_query = payload.query.replace("\t", " ").replace("\n", " ").strip()
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(f"{payload.correct_intent}\t{clean_query}\n")

    total = _count_feedback_lines()
    _training_status["feedback_count"] = total

    if payload.retrain_now:
        background_tasks.add_task(_run_retrain_and_reload)

    return {
        "logged": True,
        "correct_intent": payload.correct_intent,
        "total_feedback_examples": total,
        "retraining_queued": payload.retrain_now,
    }
