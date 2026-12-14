"""End-to-end training job: data, training, tracking and registry."""

from pathlib import Path

from loguru import logger

from salary_prediction.commons.constants import DEFAULT_DATASET
from salary_prediction.commons.utils import file_sha256, git_info, resolve_path
from salary_prediction.io.config_loader import get_dataset_config, load_dataset_catalog
from salary_prediction.io.data_loader import load_raw_data, save_delta, save_parquet
from salary_prediction.jobs.evaluation import comparison_table, compute_confusion, compute_metrics
from salary_prediction.jobs.preprocessing import clean_census, validate_census
from salary_prediction.jobs.registry import promote_to_champion, register_model, run_staging_checks
from salary_prediction.jobs.splitting import split_dataset
from salary_prediction.jobs.tracking import configure_mlflow, log_candidate, log_test_results
from salary_prediction.jobs.training import build_pipeline, candidate_models, cross_validate_pipeline, select_best


def run_training(catalog_path: str | Path | None = None, dataset: str = DEFAULT_DATASET) -> dict[str, object]:
    """Run the whole training workflow described in the catalog.

    Args:
        catalog_path (str | Path | None): Catalog file. Default catalog when None.
        dataset (str): Dataset entry of the catalog.

    Returns:
        dict[str, object]: Summary (winner, metrics, run ids, registered version).
    """
    catalog = load_dataset_catalog(catalog_path)
    ds = get_dataset_config(catalog, dataset)
    cfg = catalog.training
    target, seed = ds.target_column, int(ds.random_seed)
    numeric, categorical = list(cfg.numeric_features), list(cfg.categorical_features)

    raw_path = resolve_path(ds.raw_path)
    raw = load_raw_data(raw_path)
    cleaned = validate_census(clean_census(raw, target), target)
    logger.info(f"Data: {len(raw)} raw rows, {len(cleaned)} after cleaning and validation")

    save_parquet(cleaned, ds.processed_path)
    delta_version = save_delta(cleaned, ds.delta_path)
    split = split_dataset(cleaned, target, float(ds.test_size), seed)

    tracking_uri = configure_mlflow(catalog.mlflow.experiment_name)
    logger.info(f"MLflow: {tracking_uri}")
    tags = {
        "dataset_name": str(ds.name),
        "dataset_version": file_sha256(raw_path),
        "delta_version": str(delta_version),
        "stage": "training_job",
        **git_info(),
    }
    params: dict[str, object] = {
        "random_seed": seed,
        "test_size": float(ds.test_size),
        "train_rows": len(split.x_train),
        "test_rows": len(split.x_test),
        "cv_folds": int(cfg.cv_folds),
        "selection_metric": str(cfg.selection_metric),
        "cleaning": "strip + lowercase, '?' -> NaN then dropna, drop_duplicates",
        "preprocessing": "StandardScaler(num) + OneHotEncoder(cat, handle_unknown=ignore)",
        "numeric_features": ",".join(numeric),
        "categorical_features": ",".join(categorical),
        "dropped_features": ",".join(cfg.dropped_features),
    }

    results = {}
    for name, model in candidate_models(seed).items():
        results[name] = cross_validate_pipeline(
            build_pipeline(model, numeric, categorical), split.x_train, split.y_train, int(cfg.cv_folds), seed
        )
        logger.info(f"{name:<24} CV f1 = {results[name].metrics['f1']:.4f}")
    winner = select_best(results, str(cfg.selection_metric))
    report = comparison_table({n: r.metrics for n, r in results.items()}).round(4).to_markdown()

    runs, model_uris = {}, {}
    for name, model in candidate_models(seed).items():
        pipeline = build_pipeline(model, numeric, categorical).fit(split.x_train, split.y_train)
        runs[name], model_uris[name] = log_candidate(
            name, pipeline, results[name], params, tags, split.x_train, split.y_train, raw_path
        )
        if name == winner:
            winner_pred = pipeline.predict(split.x_test)
            test_metrics = compute_metrics(split.y_test, winner_pred)
            log_test_results(runs[name], test_metrics, compute_confusion(split.y_test, winner_pred), report)
    logger.info(f"Winner: {winner} | test f1 = {test_metrics['f1']:.4f}")

    model_name = str(catalog.mlflow.registered_model_name)
    version = register_model(model_uris[winner], model_name, {**tags, "run_id": runs[winner], "model_name": winner})
    staging_metrics = run_staging_checks(
        model_name, split.x_test, split.y_test, winner_pred, float(catalog.mlflow.min_f1_for_promotion)
    )
    promote_to_champion(model_name, version)
    logger.info(f"Registered {model_name} v{version}: staging checks passed, alias 'champion' set")

    return {
        "winner": winner,
        "cv_metrics": {n: r.metrics for n, r in results.items()},
        "test_metrics": test_metrics,
        "staging_metrics": staging_metrics,
        "run_ids": runs,
        "model_name": model_name,
        "model_version": version,
        "report": report,
    }
