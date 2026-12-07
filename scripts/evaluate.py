"""
Evaluate sentiment model on the test set and register it
in the MLflow Model Registry.

Run:
    python scripts/evaluate.py
"""

import os

import mlflow
import mlflow.transformers
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import Pipeline, pipeline

load_dotenv()


def load_test_data(test_path: str) -> tuple[list[str], list[str]]:
    """
    Load the test split produced by the DVC ``prepare`` stage.

    Parameters
    ----------
    test_path : str
        Path to the CSV file with ``text`` and ``label`` columns.

    Returns
    -------
    tuple[list[str], list[str]]
        The headlines and their true labels (positive, neutral or negative).

    Raises
    ------
    FileNotFoundError
        If the file does not exist (run ``dvc repro`` first).
    """
    df = pd.read_csv(test_path)
    return df["text"].tolist(), df["label"].tolist()


def build_classifier(model_id: str) -> Pipeline:
    """
    Load a HuggingFace text-classification pipeline.

    Inputs longer than 512 tokens are truncated.

    Parameters
    ----------
    model_id : str
        Model name on the HuggingFace Hub, such as
        ``"baptle/FinBERT_market_based"``.

    Returns
    -------
    Pipeline
        A ``text-classification`` pipeline for the model.

    Raises
    ------
    OSError
        If the model cannot be downloaded or loaded.
    """
    print(f"Loading {model_id}...")
    return pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        truncation=True,
        max_length=512,
    )


def run_inference(classifier: Pipeline, texts: list[str]) -> list[str]:
    """
    Predict the sentiment label of every text, in batches of 32.

    Parameters
    ----------
    classifier : Pipeline
        Text-classification pipeline returned by ``build_classifier``.
    texts : list[str]
        Headlines to classify.

    Returns
    -------
    list[str]
        One predicted label per text, in the same order.
    """
    print(f"Running inference on {len(texts)} samples...")
    results = classifier(texts, batch_size=32)
    return [r["label"] for r in results]


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """
    Compute classification metrics for the predictions.

    Parameters
    ----------
    y_true : list[str]
        True labels.
    y_pred : list[str]
        Predicted labels, in the same order as ``y_true``.

    Returns
    -------
    dict[str, float]
        ``accuracy`` and the weighted averages ``f1_weighted``,
        ``precision_weighted`` and ``recall_weighted``.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
    }


def main() -> None:
    """
    Evaluate FinBERT on the test set and register it in MLflow.

    Runs the model on ``data/test.csv``, prints the metrics and a
    classification report, then, in an MLflow run, logs the parameters and
    metrics and logs the pipeline as a model registered under ``MODEL_NAME``.

    Raises
    ------
    KeyError
        If ``MLFLOW_TRACKING_URI``, ``MLFLOW_EXPERIMENT_NAME`` or
        ``MODEL_NAME`` is not set.
    mlflow.exceptions.MlflowException
        If the MLflow server is unreachable.
    """
    model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
    test_path = os.path.join("data", "test.csv")

    texts, y_true = load_test_data(test_path)
    classifier = build_classifier(model_id)
    y_pred = run_inference(classifier, texts)
    metrics = compute_metrics(y_true, y_pred)

    print("\nEvaluation Results:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    # Track the evaluation run in MLflow and register the pipeline
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    model_name = os.environ["MODEL_NAME"]

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model_id": model_id,
                "task": "text-classification",
                "max_length": 512,
                "batch_size": 32,
                "test_path": test_path,
                "n_test_samples": len(texts),
            }
        )
        mlflow.log_metrics(metrics)

        model_info = mlflow.transformers.log_model(
            transformers_model=classifier,
            name="model",
            task="text-classification",
            input_example=texts[:3],
            registered_model_name=model_name,
        )

    print(f"\nMLflow run: {run.info.run_id}")
    print(
        f"Registered '{model_name}' version "
        f"{model_info.registered_model_version} from {model_info.model_uri}"
    )

if __name__ == "__main__":
    main()
