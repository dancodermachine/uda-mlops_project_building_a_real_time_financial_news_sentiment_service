"""
Load test for the Sentiment Analysis API.

Run: locust -f locustfile.py --host http://localhost:8000

Then open http://localhost:8089 to configure and start the test.
"""

import random

from locust import HttpUser, between, task

SAMPLE_HEADLINES = [
    "The company reported record profits and raised its dividend.",
    "The firm filed for bankruptcy after massive losses.",
    "Stocks closed flat on Friday amid low trading volume.",
    "Federal Reserve signals interest rate cuts later this year.",
    "Tech giant announces major layoffs amid revenue decline.",
    "Merger talks between the two firms collapsed overnight.",
    "Quarterly earnings beat analyst expectations by wide margin.",
    "Oil prices surge on supply concerns from the Middle East.",
]


class SentimentAPIUser(HttpUser):
    """Simulated API client that sends predictions and health checks."""

    # Each simulated user pauses 1-3 seconds between requests, like a real client
    wait_time = between(1, 3)

    # Weight 3: three times as frequent as each of the other tasks
    @task(3)
    def predict_single(self) -> None:
        """
        Send one random sample headline to ``POST /predict``.

        Weight 3: picked three times as often as each of the other tasks,
        since single predictions are the most common request.
        """
        self.client.post("/predict", json={"text": random.choice(SAMPLE_HEADLINES)})

    @task(1)
    def predict_batch(self) -> None:
        """
        Send 4 random sample headlines to ``POST /predict/batch``.

        Weight 1: batch requests are less frequent than single predictions.
        """
        self.client.post(
            "/predict/batch",
            json={"texts": random.sample(SAMPLE_HEADLINES, 4)},
        )

    @task(1)
    def health_check(self) -> None:
        """
        Call ``GET /health``, as a load balancer or monitor would.

        Weight 1.
        """
        self.client.get("/health")
