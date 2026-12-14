"""MLflow experiment tracking."""

from pathlib import Path

import mlflow
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

from salary_prediction.commons.constants import LABELS
from salary_prediction.commons.utils import get_tracking_uri
from salary_prediction.jobs.training import CvResult

# skops refuses the tree internals by default. We trained these models ourselves,
# so they are trusted here. Do not extend this list for a file of unknown origin.
SKOPS_TRUSTED_TYPES = {
    "logistic_regression": None,
    "random_forest": ["sklearn.tree._tree.Tree"],
    "hist_gradient_boosting": ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
}


def configure_mlflow(experiment_name: str, tracking_uri: str | None = None) -> str:
    """Point MLflow to the tracking server and select the experiment.

    Args:
        experiment_name (str): Experiment to log into (created if needed).
        tracking_uri (str | None): Server URI. Read from ``MLFLOW_TRACKING_URI`` when None.

    Returns:
        str: Tracking URI in use.
    """
    uri = tracking_uri or get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def confusion_figure(confusion: list[list[int]], title: str) -> Figure:
    """Confusion matrix plot, built without pyplot so it works headless.

    Args:
        confusion (list[list[int]]): 2x2 matrix in ``LABELS`` order.
        title (str): Plot title.

    Returns:
        Figure: Matplotlib figure.
    """
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ConfusionMatrixDisplay(pd.DataFrame(confusion).to_numpy(), display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def log_candidate(
    name: str,
    pipeline: Pipeline,
    cv_result: CvResult,
    params: dict[str, object],
    tags: dict[str, str],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    source: Path,
) -> tuple[str, str]:
    """Log one fitted candidate: tags, params, CV metrics, dataset, plot and pipeline.

    Args:
        name (str): Model name, used as run name.
        pipeline (Pipeline): Pipeline fitted on the full training set.
        cv_result (CvResult): Cross-validation outcome.
        params (dict[str, object]): Parameters shared by every run.
        tags (dict[str, str]): Tags shared by every run.
        x_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.
        source (Path): Raw data file, recorded as dataset source.

    Returns:
        tuple[str, str]: Run id and URI of the logged model.
    """
    model_params = {f"model__{k}": str(v) for k, v in pipeline.named_steps["model"].get_params().items()}
    train_df = pd.concat([x_train, y_train], axis=1)
    dataset = mlflow.data.from_pandas(
        train_df, source=str(source), targets=str(y_train.name), name=tags["dataset_name"]
    )

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({**tags, "model_name": name})
        mlflow.log_params({**params, **model_params})
        mlflow.log_metrics(cv_result.metrics)
        mlflow.log_input(dataset, context="training")
        mlflow.log_figure(confusion_figure(cv_result.confusion, f"{name} | CV"), "confusion_matrix_cv.png")
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=mlflow.models.infer_signature(x_train, pipeline.predict(x_train)),
            input_example=x_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES.get(name),
        )
    return run.info.run_id, model_info.model_uri


def log_test_results(run_id: str, metrics: dict[str, float], confusion: list[list[int]], report: str) -> None:
    """Add the final test results and the comparison report to the winning run.

    Args:
        run_id (str): Winning run.
        metrics (dict[str, float]): Test metrics.
        confusion (list[list[int]]): Test confusion matrix.
        report (str): Markdown comparison of all candidates.
    """
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_figure(confusion_figure(confusion, "test set"), "confusion_matrix_test.png")
        mlflow.log_text(report, "model_comparison.md")
        mlflow.set_tag("winner", "True")
