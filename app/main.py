"""
Sentiment Prediction API.

Endpoints:
    GET  /health          — service health status
    POST /predict         — single headline sentiment
    POST /predict/batch   — batch headline sentiment
    GET  /metrics         — Prometheus metrics
"""

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel
from utils import load_classifier

# Plain "%(message)s" format: each message is already a complete JSON object
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("finbert-api")


def log(level: str, message: str, **kwargs: Any) -> None:
    """
    Emit one structured log entry as a single-line JSON object.

    Builds a JSON object with a UTC timestamp, the log level and the message,
    merges in any extra fields, and writes it through the module logger so
    each line of output can be parsed by log aggregation tools.

    Parameters
    ----------
    level : str
        Log level name, such as ``"INFO"``, ``"WARNING"`` or ``"ERROR"``.
        Case-insensitive; unknown names are logged at INFO.
    message : str
        Human-readable description of the event.
    **kwargs : Any
        Extra JSON-serializable fields to include in the entry, such as
        ``sentiment`` or ``latency_ms``.
    """
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level.upper(),
        "message": message,
        **kwargs,
    }
    logger.log(getattr(logging, level.upper(), logging.INFO), json.dumps(entry))


# Prometheus metrics, exposed on GET /metrics
PREDICTION_REQUESTS = Counter(
    "prediction_requests",  # exposed as prediction_requests_total
    "Total number of predictions, by predicted sentiment",
    ["sentiment"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_ms",
    "Prediction latency in milliseconds",
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
PREDICTION_ERRORS = Counter(
    "prediction_errors",  # exposed as prediction_errors_total
    "Total number of failed prediction requests",
)

load_dotenv()

classifiers = {}

# Texts longer than this get a warning: the model truncates them silently
MAX_TEXT_CHARS = 2000


class PredictRequest(BaseModel):
    text: str


class PredictBatchRequest(BaseModel):
    texts: list[str]


class PredictionResult(BaseModel):
    text: str
    sentiment: str
    confidence: float
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Load the sentiment model at startup and release it at shutdown.

    FastAPI runs the code before ``yield`` once, before the API accepts
    requests, so the model is loaded a single time and shared by every
    request. The code after ``yield`` runs when the server stops.

    Parameters
    ----------
    app : FastAPI
        The application instance (required by FastAPI's lifespan protocol).

    Yields
    ------
    None
        Control returns to FastAPI while the application is running.
    """
    log("INFO", "Loading model...")
    classifiers["sentiment"] = load_classifier()
    log("INFO", "Model loaded successfully")
    yield
    classifiers.clear()
    log("INFO", "Model unloaded")


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


def run_predictions(texts: list[str]) -> list[PredictionResult]:
    """
    Classify the sentiment of a batch of texts and record monitoring data.

    Runs one batched inference call on the loaded classifier, truncating inputs
    longer than 512 tokens. Each prediction updates the Prometheus request
    counter and latency histogram and is written as a structured log entry.
    Texts longer than ``MAX_TEXT_CHARS`` characters are logged as warnings.

    Parameters
    ----------
    texts : list[str]
        Headlines or posts to classify.

    Returns
    -------
    list[PredictionResult]
        One result per input text, in the same order. ``latency_ms`` is the
        duration of the whole batch inference call.

    Raises
    ------
    Exception
        Any error raised during inference is counted in the Prometheus error
        counter, logged, and re-raised.
    """
    try:
        # Warn about texts the model will silently truncate
        for i, text in enumerate(texts):
            if len(text) > MAX_TEXT_CHARS:
                log(
                    "WARNING",
                    "Input text exceeds max length and will be truncated",
                    index=i,
                    length=len(text),
                    max_length=MAX_TEXT_CHARS,
                )

        # Run batch inference and time it.
        # truncation is passed per call: the loaded pipeline doesn't enforce it,
        # and inputs over 512 tokens would otherwise crash the model.
        start = time.perf_counter()
        outputs = classifiers["sentiment"](texts, truncation=True, max_length=512)
        latency_ms = (time.perf_counter() - start) * 1000

        # Build one result per input text
        results = [
            PredictionResult(
                text=text,
                sentiment=output["label"],
                confidence=output["score"],
                latency_ms=latency_ms,
            )
            for text, output in zip(texts, outputs)
        ]

        # Update the metrics and log each prediction
        for result in results:
            PREDICTION_LATENCY.observe(result.latency_ms)
            PREDICTION_REQUESTS.labels(sentiment=result.sentiment).inc()
            log(
                "INFO",
                "Prediction",
                sentiment=result.sentiment,
                confidence=round(result.confidence, 4),
                latency_ms=round(result.latency_ms, 2),
            )

        return results
    except Exception as e:
        PREDICTION_ERRORS.inc()
        log(
            "ERROR",
            "Prediction failed",
            error=str(e),
            error_type=type(e).__name__,
            n_texts=len(texts),
        )
        raise


@app.get("/metrics")
def metrics() -> Response:
    """
    Expose the Prometheus metrics in the text exposition format.

    Returns
    -------
    Response
        Plain-text response with all registered metrics, served with
        Prometheus's ``CONTENT_TYPE_LATEST`` media type.
    """
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def require_model() -> None:
    """
    Check that the sentiment model is loaded.

    Raises
    ------
    HTTPException
        With status 503 (Service Unavailable) if the model is not loaded.
    """
    if "sentiment" not in classifiers:
        raise HTTPException(status_code=503, detail="Model not loaded")


@app.get("/health")
def health() -> dict[str, str]:
    """
    Report whether the service is ready to serve predictions.

    Returns
    -------
    dict[str, str]
        ``{"status": "ok"}`` when the model is loaded.

    Raises
    ------
    HTTPException
        With status 503 if the model is not loaded.
    """
    require_model()
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict(request: PredictRequest) -> PredictionResult:
    """
    Classify the sentiment of a single headline.

    Parameters
    ----------
    request : PredictRequest
        Request body containing the ``text`` to classify.

    Returns
    -------
    PredictionResult
        The text, its predicted sentiment, the confidence score and the
        inference latency in milliseconds.

    Raises
    ------
    HTTPException
        With status 503 if the model is not loaded, or 422 if the text is
        empty or contains only whitespace.
    """
    require_model()
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty")
    return run_predictions([request.text])[0]


@app.post("/predict/batch", response_model=list[PredictionResult])
def predict_batch(request: PredictBatchRequest) -> list[PredictionResult]:
    """
    Classify the sentiment of several headlines in one request.

    Parameters
    ----------
    request : PredictBatchRequest
        Request body containing the list of ``texts`` to classify.

    Returns
    -------
    list[PredictionResult]
        One result per input text, in the same order.

    Raises
    ------
    HTTPException
        With status 503 if the model is not loaded, or 422 if the list is
        empty or any text is empty or contains only whitespace.
    """
    require_model()
    if not request.texts:
        raise HTTPException(status_code=422, detail="Texts list must not be empty")
    if any(not text.strip() for text in request.texts):
        raise HTTPException(status_code=422, detail="Texts must not be empty")
    return run_predictions(request.texts)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )
