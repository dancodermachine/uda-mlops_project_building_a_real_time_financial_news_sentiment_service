"""
Model loading utilities.
"""

import os

from transformers import Pipeline, PretrainedConfig, pipeline


def _normalize_numeric_sentiment_labels(config: PretrainedConfig) -> None:
    """Replace the model's numeric id-to-label values with sentiment names."""
    if any(not isinstance(label, str) for label in config.id2label.values()):
        config.id2label = {0: "negative", 1: "neutral", 2: "positive"}
        config.label2id = {"negative": 0, "neutral": 1, "positive": 2}


def load_classifier() -> Pipeline:
    """
    Load the FinBERT sentiment classifier.

    The source is controlled by the ``MODEL_SOURCE`` environment variable:

    - ``"mlflow"`` (default): loads ``models:/<MODEL_NAME>@<MODEL_STAGE>`` from
      the MLflow Model Registry at ``MLFLOW_TRACKING_URI``.
    - ``"huggingface"``: downloads ``HF_MODEL_ID`` directly from the
      HuggingFace Hub and runs it on CPU (used in CI and production).

    Returns
    -------
    Pipeline
        A HuggingFace ``text-classification`` pipeline that returns a
        ``label`` (positive, negative or neutral) and a ``score`` per text.

    Raises
    ------
    mlflow.exceptions.MlflowException
        If the MLflow server is unreachable or the model alias does not exist.
    OSError
        If the HuggingFace model cannot be downloaded or loaded.
    """
    model_source = os.getenv("MODEL_SOURCE", "mlflow")

    if model_source == "huggingface":
        hf_model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
        print(f"Loading model from HuggingFace: {hf_model_id}")
        classifier = pipeline(
            "text-classification",
            model=hf_model_id,
            tokenizer=hf_model_id,
            device="cpu",
        )
    else:
        import mlflow
        import mlflow.transformers

        model_name = os.getenv("MODEL_NAME", "finbert")
        model_alias = os.getenv("MODEL_STAGE", "production")
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        print(f"Loading model from MLflow: models:/{model_name}@{model_alias}")
        mlflow.set_tracking_uri(tracking_uri)
        classifier = mlflow.transformers.load_model(
            f"models:/{model_name}@{model_alias}"
        )

    _normalize_numeric_sentiment_labels(classifier.model.config)
    return classifier
