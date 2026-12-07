"""
Integration tests for the Sentiment Analysis API.
"""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from transformers import PretrainedConfig

from app.utils import _normalize_numeric_sentiment_labels

VALID_SENTIMENTS = {"positive", "negative", "neutral"}
RESULT_FIELDS = {"text", "sentiment", "confidence", "latency_ms"}


def test_numeric_model_labels_are_normalized() -> None:
    config = PretrainedConfig(num_labels=3)
    config.id2label = {0: 0.0, 1: 1.0, 2: 2.0}

    _normalize_numeric_sentiment_labels(config)

    assert config.id2label == {0: "negative", 1: "neutral", 2: "positive"}
    assert config.label2id == {"negative": 0, "neutral": 1, "positive": 2}


def assert_valid_result(result: dict[str, Any], text: str) -> None:
    """
    Check one prediction result from the API.

    Checks that the result has exactly the expected fields, echoes the input
    text, has a valid sentiment label, a confidence between 0 and 1 and a
    non-negative latency.

    Parameters
    ----------
    result : dict[str, Any]
        One prediction result from the API's JSON response.
    text : str
        The text that was sent for this result.

    Raises
    ------
    AssertionError
        If any check fails.
    """
    assert set(result) == RESULT_FIELDS
    assert result["text"] == text
    assert result["sentiment"] in VALID_SENTIMENTS
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0.0


def test_health_returns_ok(client: TestClient) -> None:
    """
    Check that ``GET /health`` returns 200 with ``{"status": "ok"}``.

    Parameters
    ----------
    client : TestClient
        Shared test client with the model loaded.
    """
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "text",
    [
        "The company reported record profits and raised its dividend.",
        "The firm filed for bankruptcy after massive losses.",
        "Stocks closed flat on Friday amid low trading volume.",
    ],
)
def test_predict_returns_valid_response(client: TestClient, text: str) -> None:
    """
    Check that ``POST /predict`` returns a valid result for each headline.

    Verifies the response schema (text, sentiment, confidence, latency_ms)
    and that the sentiment is a valid label.

    Parameters
    ----------
    client : TestClient
        Shared test client with the model loaded.
    text : str
        Headline to classify (one test per parametrized value).
    """
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert_valid_result(response.json(), text)


def test_predict_empty_text_returns_422(client: TestClient) -> None:
    """
    Check that ``POST /predict`` rejects whitespace-only text with HTTP 422.

    Parameters
    ----------
    client : TestClient
        Shared test client with the model loaded.
    """
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_batch(client: TestClient) -> None:
    """
    Check that ``POST /predict/batch`` returns one valid result per text.

    The number of results must match the number of input texts, the results
    must come back in input order, and each must have the correct schema.

    Parameters
    ----------
    client : TestClient
        Shared test client with the model loaded.
    """
    texts = [
        "Quarterly earnings beat analyst expectations by wide margin.",
        "Tech giant announces major layoffs amid revenue decline.",
        "Federal Reserve signals interest rate cuts later this year.",
        "Oil prices surge on supply concerns from the Middle East.",
    ]
    response = client.post("/predict/batch", json={"texts": texts})
    assert response.status_code == 200

    results = response.json()
    assert isinstance(results, list)
    assert len(results) == len(texts)
    # Results come back in the same order as the inputs
    for result, text in zip(results, texts):
        assert_valid_result(result, text)


def test_predict_batch_empty_list_returns_422(client: TestClient) -> None:
    """
    Check that ``POST /predict/batch`` rejects an empty list with HTTP 422.

    Parameters
    ----------
    client : TestClient
        Shared test client with the model loaded.
    """
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422
