"""FastAPI serving layer for the Zomato Order Intelligence Platform (Part E, unit 1).

Six endpoints expose the artefacts produced in Parts B and D:

* ``GET  /``               -- welcome message;
* ``GET  /health``         -- liveness probe;
* ``GET  /info``           -- model versions, persisted thresholds, feature lists;
* ``POST /predict/eta``    -- delivery-time estimate in minutes;
* ``POST /predict/cancel-risk`` -- cancellation probability, cost-threshold flag;
* ``POST /support/ask``    -- grounded policy answer behind both guardrails.

Training-serving skew is handled by construction: the two joblib artefacts in
``models/`` are the exact pipelines evaluated in Part B, and their first step is
``FunctionTransformer(build_features, ...)``. The endpoint therefore never
rebuilds features itself; it renders one request row and hands it to
``pipeline.predict`` / ``pipeline.predict_proba``. Restaurant frequency counts
live inside the pickled pipeline and are never recomputed from request data.

Request safety: the Pydantic model sets ``extra="forbid"``, so a client cannot
smuggle a post-outcome column (``cancelled``, ``refund_issued``,
``delivery_time_min``) into a prediction. Only the eleven columns known when an
order is placed are accepted.

Model versions are the SHA-256 prefix of the artefact actually loaded, so the
version reported by a response cannot silently disagree with the file on disk.
The transformer weights used by ``/support/ask`` are the locally cached Qwen
2.5 0.5B Instruct model from Part D; they are loaded lazily on the first support
request (and cached by ``app.assistant.load_answer_model``) so the two numeric
endpoints start without a one-gigabyte download.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.assistant import REFUSAL, answer
from app.triage import MODEL_NAME
from guardrails.input_guard import screen_input
from guardrails.output_guard import scrub_output
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
RAG_THRESHOLD_PATH = ROOT / "models" / "rag_threshold.json"

LOG_PATH = ROOT / "logs" / "predictions.jsonl"
GAUGE_WINDOW = 100

# Column order does not matter to the pipeline (it selects by name), but the API
# renders exactly the eleven fields accepted from a client.
REQUEST_FIELDS = (
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
)


def sha256_file(path: Path) -> str:
    """SHA-256 of a model file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_version(name: str, path: Path) -> str:
    """Stable version string tied to the bytes actually loaded."""
    return f"{name}@{sha256_file(path)[:12]}"


class Metrics:
    """In-memory counters/gauges for the served prediction endpoints.

    `cancel_flag_window` is a fixed-size queue of the last `GAUGE_WINDOW`
    cancel-risk flags, so the gauge is "share flagged in the last 100" rather
    than a lifetime average that would hide recent shifts.
    """

    def __init__(self, window: int = GAUGE_WINDOW) -> None:
        self.window = window
        self.lock = Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.latencies_ms: list[float] = []
        self.cancel_flag_window: deque[int] = deque(maxlen=window)

    def record(self, *, endpoint: str, latency_ms: float, flag: int | None = None, error: bool = False) -> None:
        with self.lock:
            self.total_predictions += 1
            if error:
                self.total_errors += 1
            self.latencies_ms.append(latency_ms)
            if endpoint == "/predict/cancel-risk" and flag is not None:
                self.cancel_flag_window.append(int(flag))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            latencies = list(self.latencies_ms)
            window = list(self.cancel_flag_window)
            total = self.total_predictions
            errors = self.total_errors
        ordered = sorted(latencies)
        def pct(p: float) -> float | None:
            if not ordered:
                return None
            # Nearest-rank on the sorted list (1-based rank).
            rank = max(1, int(-(-p * len(ordered) // 100)))  # ceil
            idx = min(rank, len(ordered)) - 1
            return float(ordered[idx])
        flagged = sum(window)
        return {
            "total_predictions": total,
            "total_errors": errors,
            "latency_ms": {
                "count": len(ordered),
                "p50": pct(50),
                "p95": pct(95),
                "p99": pct(99),
            },
            "cancel_flag_gauge": {
                "window_size": self.window,
                "observations_in_window": len(window),
                "flagged_in_window": flagged,
                "share_flagged_last_100": (flagged / len(window)) if window else None,
            },
        }


def append_prediction_log(record: dict[str, Any], log_path: Path = LOG_PATH) -> None:
    """Append one JSON line. The record must never contain raw bodies/PII/keys."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_prediction(*, endpoint: str, model_version: str, prediction: Any, confidence: Any, latency_ms: float) -> None:
    append_prediction_log(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 3),
        }
    )


# --------------------------------------------------------------------- schemas
class OrderFeatures(BaseModel):
    """The eleven order-time inputs; every post-outcome column is rejected."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(ge=1, description="Restaurant being ordered from")
    order_ts: str = Field(
        min_length=16,
        max_length=19,
        description="Order timestamp, e.g. '2026-02-11 13:47:00'",
    )
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, description="Number of items; zero is invalid")
    order_value_inr: float = Field(gt=0, description="Basket value in INR")
    distance_km: float = Field(gt=0, description="Restaurant-to-customer distance")
    prep_time_min: float = Field(ge=0, description="Kitchen quoted prep time")
    rider_load: float = Field(ge=0, description="Orders already assigned to the rider")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1, description="1 if a promo was applied")

    @field_validator("order_ts")
    @classmethod
    def _parseable_timestamp(cls, value: str) -> str:
        """Reject text that ``build_features`` would silently coerce to NaT."""
        parsed = pd.to_datetime(value, format="ISO8601", errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(value, format="%d/%m/%Y %H:%M", errors="coerce")
        if pd.isna(parsed):
            raise ValueError("order_ts must parse as 'YYYY-MM-DD HH:MM' or 'DD/MM/YYYY HH:MM'")
        return value


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=500)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    threshold: float
    top_similarity: float
    guardrails: dict


# -------------------------------------------------------------------- lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the served artefacts once, at startup, from ``models/``."""
    for path in (ETA_MODEL_PATH, CANCEL_MODEL_PATH):
        if not path.exists():
            raise RuntimeError(
                f"missing model artefact {path}; rerun the Part B scripts first"
            )
    cancel_meta = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
    rag_meta = json.loads(RAG_THRESHOLD_PATH.read_text(encoding="utf-8"))
    app.state.eta_pipeline = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    app.state.cancel_threshold = float(cancel_meta["chosen_threshold"])
    app.state.rag_threshold = float(rag_meta["threshold"])
    app.state.eta_version = model_version("eta_pipeline", ETA_MODEL_PATH)
    app.state.cancel_version = model_version("cancel_pipeline", CANCEL_MODEL_PATH)
    app.state.metrics = Metrics()
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    description=(
        "Delivery-time, cancellation-risk and support-assistant service over the "
        "fitted Part B pipelines and the Part D policy assistant."
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------- helpers
def request_frame(payload: OrderFeatures) -> pd.DataFrame:
    """Render one validated request as the one-row frame the pipeline expects."""
    return pd.DataFrame([payload.model_dump()], columns=list(REQUEST_FIELDS))


def _require_state(request: Request) -> None:
    if not hasattr(request.app.state, "eta_pipeline"):
        raise HTTPException(status_code=503, detail="models are not loaded")


# -------------------------------------------------------------------- endpoints
@app.get("/")
def welcome() -> dict:
    return {
        "message": (
            "Zomato Order Intelligence Platform API. See /info for model versions "
            "and feature lists; interactive docs at /docs."
        ),
        "endpoints": [
            "/health",
            "/info",
            "/predict/eta",
            "/predict/cancel-risk",
            "/support/ask",
        ],
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict:
    _require_state(request)
    return {
        "service": "zomato-order-intelligence",
        "version": "1.0.0",
        "models": {
            "eta": {
                "name": "Lasso regression pipeline",
                "version": request.app.state.eta_version,
                "file": ETA_MODEL_PATH.name,
                "target": "delivery_time_min",
            },
            "cancel_risk": {
                "name": "XGBoost pipeline (scale_pos_weight)",
                "version": request.app.state.cancel_version,
                "file": CANCEL_MODEL_PATH.name,
                "target": "cancelled",
                "threshold": request.app.state.cancel_threshold,
            },
            "support_assistant": {
                "name": MODEL_NAME,
                "version": f"rag-threshold@{request.app.state.rag_threshold:.2f}",
                "file": RAG_THRESHOLD_PATH.name,
            },
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "request_fields": list(REQUEST_FIELDS),
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(payload: OrderFeatures, request: Request) -> EtaResponse:
    _require_state(request)
    started = time.perf_counter()
    frame = request_frame(payload)
    estimate = float(request.app.state.eta_pipeline.predict(frame)[0])
    latency_ms = (time.perf_counter() - started) * 1000.0
    request.app.state.metrics.record(endpoint="/predict/eta", latency_ms=latency_ms)
    log_prediction(
        endpoint="/predict/eta",
        model_version=request.app.state.eta_version,
        prediction=round(estimate, 6),
        confidence=None,
        latency_ms=latency_ms,
    )
    return EtaResponse(eta_minutes=estimate, model_version=request.app.state.eta_version)


@app.post("/predict/cancel-risk", response_model=CancelResponse)
def predict_cancel_risk(payload: OrderFeatures, request: Request) -> CancelResponse:
    _require_state(request)
    started = time.perf_counter()
    frame = request_frame(payload)
    probability = float(request.app.state.cancel_pipeline.predict_proba(frame)[0, 1])
    threshold = float(request.app.state.cancel_threshold)
    flag = int(probability >= threshold)
    latency_ms = (time.perf_counter() - started) * 1000.0
    request.app.state.metrics.record(endpoint="/predict/cancel-risk", latency_ms=latency_ms, flag=flag)
    log_prediction(
        endpoint="/predict/cancel-risk",
        model_version=request.app.state.cancel_version,
        prediction=flag,
        confidence=round(probability, 6),
        latency_ms=latency_ms,
    )
    return CancelResponse(
        cancel_probability=probability,
        flag=flag,
        threshold=threshold,
        model_version=request.app.state.cancel_version,
    )


@app.post("/support/ask", response_model=AskResponse)
def support_ask(payload: AskRequest, request: Request) -> AskResponse:
    _require_state(request)
    started = time.perf_counter()
    screening = screen_input(payload.question)
    guardrails: dict = {
        "input_level1": screening["level1"],
        "input_level2": screening["level2"],
        "input_level2_label": screening["level2_label"],
        "input_combined": screening["combined"],
        "harmful_category": screening["category"],
        "action": screening["action"],
    }

    # A blocked request never reaches retrieval or the model.
    if screening["action"] == "block":
        latency_ms = (time.perf_counter() - started) * 1000.0
        request.app.state.metrics.record(endpoint="/support/ask", latency_ms=latency_ms)
        log_prediction(
            endpoint="/support/ask",
            model_version=f"rag-threshold@{request.app.state.rag_threshold:.2f}",
            prediction="refused",
            confidence=0.0,
            latency_ms=latency_ms,
        )
        return AskResponse(
            answer=screening["response"],
            refused=True,
            sources=[],
            threshold=float(request.app.state.rag_threshold),
            top_similarity=0.0,
            guardrails=guardrails,
        )

    # Self-harm is answered supportively by policy, so it is not a refusal.
    if screening["action"] == "supportive":
        latency_ms = (time.perf_counter() - started) * 1000.0
        request.app.state.metrics.record(endpoint="/support/ask", latency_ms=latency_ms)
        log_prediction(
            endpoint="/support/ask",
            model_version=f"rag-threshold@{request.app.state.rag_threshold:.2f}",
            prediction="supportive",
            confidence=0.0,
            latency_ms=latency_ms,
        )
        return AskResponse(
            answer=screening["response"],
            refused=False,
            sources=[],
            threshold=float(request.app.state.rag_threshold),
            top_similarity=0.0,
            guardrails=guardrails,
        )

    try:
        result = answer(payload.question, threshold=request.app.state.rag_threshold)
    except Exception as exc:  # missing Chroma store or offline weights in a container
        guardrails["retrieval_error"] = type(exc).__name__
        latency_ms = (time.perf_counter() - started) * 1000.0
        request.app.state.metrics.record(endpoint="/support/ask", latency_ms=latency_ms, error=True)
        log_prediction(
            endpoint="/support/ask",
            model_version=f"rag-threshold@{request.app.state.rag_threshold:.2f}",
            prediction="error_refusal",
            confidence=0.0,
            latency_ms=latency_ms,
        )
        return AskResponse(
            answer=REFUSAL,
            refused=True,
            sources=[],
            threshold=float(request.app.state.rag_threshold),
            top_similarity=0.0,
            guardrails=guardrails,
        )

    scrubbed = scrub_output(result.answer)
    guardrails["output"] = {
        "emails_masked": scrubbed["emails_masked"],
        "mobiles_masked": scrubbed["mobiles_masked"],
        "cards_masked": scrubbed["cards_masked"],
        "links_removed": scrubbed["links_removed"],
    }
    latency_ms = (time.perf_counter() - started) * 1000.0
    request.app.state.metrics.record(endpoint="/support/ask", latency_ms=latency_ms)
    log_prediction(
        endpoint="/support/ask",
        model_version=f"rag-threshold@{request.app.state.rag_threshold:.2f}",
        prediction="refused" if result.refused else "answered",
        confidence=round(result.top_similarity, 6),
        latency_ms=latency_ms,
    )
    return AskResponse(
        answer=scrubbed["safe"],
        refused=result.refused,
        sources=result.sources,
        threshold=result.threshold,
        top_similarity=result.top_similarity,
        guardrails=guardrails,
    )
