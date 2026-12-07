"""
Production monitoring stream for FinBERT sentiment API.

Reads headlines from data/stream.csv, sends them to the /predict endpoint,
and logs aggregated metrics to MLflow every WINDOW_SIZE predictions.

Each observation window logs:
    - Sentiment distribution (% positive, % negative, % neutral)
    - Average confidence score
    - Average latency (ms)

Run from the project root:
    python monitoring/stream.py
"""

import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = f"http://{os.getenv('API_HOST', 'localhost')}:{os.getenv('API_PORT', '8000')}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "finbert-evaluation")
WINDOW_SIZE = 50  # number of predictions per observation window
SLEEP_MS = 100    # delay between requests to simulate real traffic (ms)


def predict(text: str) -> dict[str, Any]:
    """
    Send one headline to the API's ``/predict`` endpoint.

    Parameters
    ----------
    text : str
        Headline or post to classify.

    Returns
    -------
    dict[str, Any]
        The API's JSON response with ``text``, ``sentiment``, ``confidence``
        and ``latency_ms``.

    Raises
    ------
    requests.HTTPError
        If the API returns an error status code.
    requests.RequestException
        If the request fails or times out after 10 seconds.
    """
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def log_window(window: list[dict[str, Any]], window_idx: int) -> None:
    """
    Log aggregated metrics for one observation window to MLflow.

    Computes the sentiment distribution, average confidence and average
    latency of the window's predictions, logs them to the active MLflow run
    with the window index as the step, and prints a one-line summary.

    Parameters
    ----------
    window : list[dict[str, Any]]
        API responses for the window, each with ``sentiment``, ``confidence``
        and ``latency_ms`` keys. Must not be empty.
    window_idx : int
        Zero-based index of the window, used as the MLflow metric step.

    Notes
    -----
    Logged metrics: ``pct_positive``, ``pct_negative``, ``pct_neutral``
    (percentages of the window), ``avg_confidence``, ``avg_latency_ms`` and
    ``window_size``.
    """
    n = len(window)
    sentiments = [r["sentiment"] for r in window]
    metrics = {
        # Sentiment distribution, as a percentage of the window
        "pct_positive": 100 * sentiments.count("positive") / n,
        "pct_negative": 100 * sentiments.count("negative") / n,
        "pct_neutral": 100 * sentiments.count("neutral") / n,
        "avg_confidence": sum(r["confidence"] for r in window) / n,
        "avg_latency_ms": sum(r["latency_ms"] for r in window) / n,
        "window_size": n,
    }
    # step=window_idx turns each metric into a time series in the MLflow UI
    mlflow.log_metrics(metrics, step=window_idx)

    print(
        f"Window {window_idx}: {n} predictions | "
        f"positive {metrics['pct_positive']:.0f}% "
        f"negative {metrics['pct_negative']:.0f}% "
        f"neutral {metrics['pct_neutral']:.0f}% | "
        f"confidence {metrics['avg_confidence']:.3f} | "
        f"latency {metrics['avg_latency_ms']:.1f} ms"
    )


def main() -> None:
    """
    Stream headlines to the API and log monitoring metrics to MLflow.

    Reads the cleaned posts from ``data/stream.csv``, starts an MLflow run,
    sends each post to ``/predict`` with a short pause to simulate real
    traffic, and calls ``log_window`` every ``WINDOW_SIZE`` predictions (plus
    once for the final partial window). Failed requests are counted and
    logged as ``n_errors`` instead of stopping the stream.
    """
    headlines = pd.read_csv("data/stream.csv")["text"].dropna().astype(str).tolist()
    print(f"Loaded {len(headlines)} headlines from data/stream.csv")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="monitoring-stream"):
        mlflow.set_tag("type", "monitoring")
        mlflow.log_params(
            {
                "api_url": API_URL,
                "window_size": WINDOW_SIZE,
                "sleep_ms": SLEEP_MS,
                "n_headlines": len(headlines),
            }
        )

        window: list[dict] = []
        window_idx = 0
        n_errors = 0

        for text in headlines:
            try:
                window.append(predict(text))
            except requests.RequestException as e:
                # Keep streaming: one failed request shouldn't stop the monitor
                n_errors += 1
                print(f"Request failed: {e}")

            if len(window) == WINDOW_SIZE:
                log_window(window, window_idx)
                window = []
                window_idx += 1

            time.sleep(SLEEP_MS / 1000)  # simulate the pace of real traffic

        # Log the last, partially filled window
        if window:
            log_window(window, window_idx)
            window_idx += 1

        mlflow.log_metric("n_errors", n_errors)
        print(f"Done: {window_idx} windows logged to MLflow, {n_errors} failed requests")

if __name__ == "__main__":
    main()
