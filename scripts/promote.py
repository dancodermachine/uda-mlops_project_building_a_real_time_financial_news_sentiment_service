"""
Promote the latest version of the registered model to Production
if the weighted F1 score from the most recent evaluation run exceeds
the required threshold.

Run:
    python scripts/promote.py
"""
# TODO: Write a script that :
# 1- reads the F1 threshold from params.yaml,
# 2- fetches the weighted F1 score from the most recent MLflow evaluation run,
# 3- promotes the latest model version to a "production" alias if the score
# meets the threshold.
# 4- Print a clear message when the model does not qualify.
# Documentation: https://mlflow.org/docs/latest/model-registry.html

import os
from typing import Any

import yaml
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

load_dotenv()


def load_params() -> dict[str, Any]:
    """
    Read the ``promote`` section of ``params.yaml``.

    Returns
    -------
    dict[str, Any]
        Parameters for promotion, including ``f1_threshold``.

    Raises
    ------
    FileNotFoundError
        If ``params.yaml`` is not in the current working directory.
    KeyError
        If ``params.yaml`` has no ``promote`` section.
    """
    with open("params.yaml") as f:
        return yaml.safe_load(f)["promote"]


def get_latest_f1(client: MlflowClient, experiment_name: str) -> tuple[str, float]:
    """
    Get the weighted F1 score of the most recent evaluation run.

    Only runs that logged an ``f1_weighted`` metric are considered, so
    monitoring runs in the same experiment are skipped.

    Parameters
    ----------
    client : MlflowClient
        Client connected to the MLflow tracking server.
    experiment_name : str
        Name of the experiment that holds the evaluation runs.

    Returns
    -------
    tuple[str, float]
        The run ID and its ``f1_weighted`` value.

    Raises
    ------
    ValueError
        If the experiment does not exist or has no run with ``f1_weighted``.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(
            f"Experiment '{experiment_name}' not found. Run scripts/evaluate.py first."
        )

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.f1_weighted > -1",  # only runs that logged F1
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No evaluation runs with f1_weighted in '{experiment_name}'.")

    run = runs[0]
    return run.info.run_id, run.data.metrics["f1_weighted"]


def promote(client: MlflowClient, model_name: str, alias: str = "production") -> None:
    """
    Assign an alias to the latest registered version of a model.

    The latest version is the one with the highest version number. If the
    alias already points to another version, it is moved.

    Parameters
    ----------
    client : MlflowClient
        Client connected to the MLflow tracking server.
    model_name : str
        Name of the registered model.
    alias : str, default "production"
        Alias to assign.

    Raises
    ------
    ValueError
        If the model has no registered versions.
    """
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No registered versions found for model '{model_name}'.")

    # get the latest version of the model
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(model_name, alias, latest.version)
    print(f"Promoted '{model_name}' version {latest.version} to alias '{alias}'.")


def main() -> None:
    """
    Promote the latest model version if its F1 score meets the threshold.

    Loads ``f1_threshold`` from ``params.yaml``, reads ``f1_weighted`` from the
    most recent evaluation run, and gives the latest registered version of
    ``MODEL_NAME`` the ``production`` alias only if the score is greater than
    or equal to the threshold. Otherwise prints why the model was not
    promoted and leaves the alias unchanged.

    Raises
    ------
    KeyError
        If ``MLFLOW_TRACKING_URI``, ``MLFLOW_EXPERIMENT_NAME`` or
        ``MODEL_NAME`` is not set.
    """
    threshold = load_params()["f1_threshold"]
    mlflow_client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])

    run_id, f1 = get_latest_f1(mlflow_client, os.environ["MLFLOW_EXPERIMENT_NAME"])
    print(f"Latest evaluation run {run_id}: f1_weighted={f1:.4f} (threshold {threshold})")

    if f1 >= threshold:
        promote(mlflow_client, os.environ["MODEL_NAME"])
    else:
        print(
            f"Model NOT promoted: f1_weighted {f1:.4f} is below the threshold "
            f"{threshold}. The 'production' alias is unchanged."
        )

if __name__ == "__main__":
    main()
