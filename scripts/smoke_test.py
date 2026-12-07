"""
Smoke test to confirm the model loads correctly
and runs a basic inference.

Also patches the model's config.json in the HuggingFace cache to fix a known
issue where id2label values are stored as floats instead of strings.

Run:
    python smoke_test.py
"""

import json
import os
import sys


def download_and_patch_model(model_id: str) -> None:
    """
    Download the model's config and fix its label mapping.

    The model was saved with float values (0.0, 1.0, 2.0) instead of string
    labels in ``id2label``, which newer versions of transformers reject. This
    rewrites ``id2label`` and ``label2id`` in the cached ``config.json`` with
    the correct negative, neutral and positive labels.

    Parameters
    ----------
    model_id : str
        Model name on the HuggingFace Hub.

    Raises
    ------
    huggingface_hub.errors.HfHubHTTPError
        If the config cannot be downloaded.
    """
    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(repo_id=model_id, filename="config.json")
    print(config_path)
    with open(config_path) as f:
        config = json.load(f)

    config["id2label"] = {"0": "negative", "1": "neutral", "2": "positive"}
    config["label2id"] = {"negative": "0", "neutral": "1", "positive": "2"}

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Patched config.json for {model_id}")


def check_model() -> bool:
    """
    Check that the model loads and classifies a sample headline.

    Patches the model config, loads a ``text-classification`` pipeline for
    ``HF_MODEL_ID`` and checks that a sample headline gets a valid label.
    Any error is caught and reported instead of raised.

    Returns
    -------
    bool
        True if the model loaded and returned a valid label, False otherwise.
    """
    model_id = os.getenv("HF_MODEL_ID", "baptle/FinBERT_market_based")
    print(f"Loading {model_id} model...")
    try:
        download_and_patch_model(model_id)

        from transformers import pipeline

        classifier = pipeline(
            "text-classification",
            model=model_id,
            tokenizer=model_id,
        )
        result = classifier("The company reported record profits this quarter.")
        assert result and result[0]["label"] in {"positive", "negative", "neutral"}
        print(f"Model loaded and inference OK  -->  {result[0]}")
        return True
    except Exception as e:  # noqa: BLE001 - any failure means the smoke test failed
        print(f"[FAIL] Model check failed: {e}")
        return False


def main() -> None:
    """
    Run the smoke test and exit with its result.

    Raises
    ------
    SystemExit
        With exit code 0 if the model check passed, 1 otherwise.
    """
    from dotenv import load_dotenv

    load_dotenv()

    print("=" * 50)
    print("  FinBERT Market Smoke Test")
    print("=" * 50)

    passed = check_model()

    print("=" * 50)
    if passed:
        print("  All checks passed.")
        sys.exit(0)
    else:
        print("  Smoke test FAILED. Fix the errors above before continuing.")
        sys.exit(1)


if __name__ == "__main__":
    main()
