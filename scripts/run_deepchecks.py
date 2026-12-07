"""
Model quality check (drift) using deepchecks

Run:
    poetry run python scripts/run_deepchecks.py
"""

import os
import sys
from typing import Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import yaml
from deepchecks.nlp import TextData
from deepchecks.nlp.checks import PredictionDrift, PropertyDrift
from dotenv import load_dotenv
from transformers import Pipeline

from app.utils import load_classifier

load_dotenv()


def patch_fasttext_for_numpy2() -> None:
    """
    Make fasttext 0.9.3 work with NumPy 2.

    deepchecks uses fasttext to detect each text's language. fasttext 0.9.3
    calls ``np.array(x, copy=False)``, which NumPy 2 rejects with a
    ``ValueError``. This replaces the ``np`` module seen by fasttext with a
    wrapper that routes those calls to ``np.asarray()``, which keeps the
    NumPy 1 behaviour (copy only if needed). Every other attribute is passed
    through to NumPy unchanged.
    """
    import fasttext.FastText as fasttext_module
    import numpy as np

    class _NumpyCompat:
        """NumPy stand-in that accepts ``np.array(..., copy=False)``."""

        def __getattr__(self, name: str) -> Any:
            """
            Forward any attribute lookup to the real NumPy module.

            Parameters
            ----------
            name : str
                Attribute name, such as ``"float32"`` or ``"zeros"``.

            Returns
            -------
            Any
                The NumPy attribute with that name.
            """
            return getattr(np, name)

        @staticmethod
        def array(obj: Any, *args: Any, copy: bool | None = True, **kwargs: Any) -> np.ndarray:
            """
            Create an array like ``np.array``, treating ``copy=False`` as in NumPy 1.

            Parameters
            ----------
            obj : Any
                Object to convert to an array.
            *args : Any
                Positional arguments passed on to NumPy.
            copy : bool or None, default True
                ``False`` means "avoid a copy if possible" (NumPy 1 meaning)
                and is routed to ``np.asarray``; other values go to
                ``np.array`` unchanged.
            **kwargs : Any
                Keyword arguments passed on to NumPy.

            Returns
            -------
            np.ndarray
                The resulting array.
            """
            if copy is False:
                return np.asarray(obj, *args, **kwargs)
            return np.array(obj, *args, copy=copy, **kwargs)

    fasttext_module.np = _NumpyCompat()


def load_params() -> dict[str, Any]:
    """
    Read the ``deepchecks`` section of ``params.yaml``.

    Returns
    -------
    dict[str, Any]
        The drift thresholds ``property_drift_threshold`` and
        ``prediction_drift_threshold``.

    Raises
    ------
    FileNotFoundError
        If ``params.yaml`` is not in the current working directory.
    KeyError
        If ``params.yaml`` has no ``deepchecks`` section.
    """
    with open("params.yaml") as f:
        return yaml.safe_load(f)["deepchecks"]


def run_predictions(classifier: Pipeline, texts: list[str]) -> list[str]:
    """
    Predict the sentiment label of every text, in batches of 32.

    Inputs longer than 512 tokens are truncated.

    Parameters
    ----------
    classifier : Pipeline
        Text-classification pipeline returned by ``load_classifier``.
    texts : list[str]
        Texts to classify.

    Returns
    -------
    list[str]
        One predicted label per text, in the same order.
    """
    results = classifier(texts, batch_size=32, truncation=True, max_length=512)
    return [r["label"] for r in results]


def main() -> None:
    """
    Run the model quality gate: property drift and prediction drift.

    Uses ``data/test.csv`` as the reference dataset and ``data/stream.csv`` as
    the current dataset. Computes the drift of the NLP "Sentiment" property
    and the drift of the model's predictions, compares each score with its
    threshold from ``params.yaml``, and prints PASS or FAIL for each check.

    Raises
    ------
    SystemExit
        With exit code 1 if either drift score exceeds its threshold, which
        fails the CI job and stops the build and deploy.
    FileNotFoundError
        If the data files are missing (run ``dvc repro`` first).
    """
    patch_fasttext_for_numpy2()

    params = load_params()
    property_drift_threshold = params["property_drift_threshold"]
    prediction_drift_threshold = params["prediction_drift_threshold"]

    print("Loading production model...")

    classifier = load_classifier()

    stream_df = pd.read_csv("data/stream.csv")
    test_df = pd.read_csv("data/test.csv")

    stream_texts = stream_df["text"].tolist()
    test_texts = test_df["text"].tolist()

    # NLP datasets: test set is the reference, the social media stream is the current data
    test_dataset = TextData(raw_text=test_texts, task_type="text_classification", name="test")
    stream_dataset = TextData(
        raw_text=stream_texts, task_type="text_classification", name="stream"
    )

    print("Calculating NLP properties...")
    test_dataset.calculate_builtin_properties()
    stream_dataset.calculate_builtin_properties()

    failed = False

    # 1. Property drift: has the "Sentiment" property of the texts shifted?
    print("Running NLP Property Drift...")
    property_result = PropertyDrift().run(test_dataset, stream_dataset)
    sentiment_drift = property_result.value["Sentiment"]["Drift score"]
    if sentiment_drift > property_drift_threshold:
        print(
            f"  [FAIL] Sentiment property drift {sentiment_drift:.3f} "
            f"exceeds threshold {property_drift_threshold}"
        )
        failed = True
    else:
        print(
            f"  [PASS] Sentiment property drift {sentiment_drift:.3f} "
            f"<= threshold {property_drift_threshold}"
        )

    # 2. Prediction drift: has the distribution of the model's predictions shifted?
    print("Running predictions...")
    test_predictions = run_predictions(classifier, test_texts)
    stream_predictions = run_predictions(classifier, stream_texts)

    print("Running Prediction Drift...")
    # Label order as defined by the model (e.g. negative, neutral, positive)
    config = classifier.model.config
    model_classes = [config.id2label[i] for i in sorted(config.id2label)]
    prediction_check = PredictionDrift().add_condition_drift_score_less_than(
        max_allowed_drift_score=prediction_drift_threshold
    )
    prediction_result = prediction_check.run(
        test_dataset,
        stream_dataset,
        train_predictions=test_predictions,
        test_predictions=stream_predictions,
        model_classes=model_classes,
    )
    prediction_drift = prediction_result.value["Drift score"]
    if not prediction_result.passed_conditions():
        print(
            f"  [FAIL] Prediction drift {prediction_drift:.3f} "
            f"exceeds threshold {prediction_drift_threshold}"
        )
        failed = True
    else:
        print(
            f"  [PASS] Prediction drift {prediction_drift:.3f} "
            f"< threshold {prediction_drift_threshold}"
        )

    # Non-zero exit code fails the CI job, which stops the build and deploy
    if failed:
        print("\nModel quality checks FAILED.")
        sys.exit(1)
    print("\nAll model quality checks passed.")

if __name__ == "__main__":
    main()
