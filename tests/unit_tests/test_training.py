from sklearn.linear_model import LogisticRegression

from salary_prediction.jobs.training import CvResult, build_pipeline, cross_validate_pipeline, select_best

from ..conftest import CATEGORICAL, FEATURES, NUMERIC


def test_pipeline_fits_and_handles_unseen_categories(clean_sample):
    pipeline = build_pipeline(LogisticRegression(max_iter=500), NUMERIC, CATEGORICAL)
    pipeline.fit(clean_sample[FEATURES], clean_sample["salary"])

    unseen = clean_sample[FEATURES].head(2).assign(**{"native-country": "atlantis"})
    assert set(pipeline.predict(unseen)) <= {"<=50k", ">50k"}


def test_cross_validation_returns_all_metrics(clean_sample):
    pipeline = build_pipeline(LogisticRegression(max_iter=500), NUMERIC, CATEGORICAL)

    result = cross_validate_pipeline(pipeline, clean_sample[FEATURES], clean_sample["salary"], folds=3, seed=42)

    assert set(result.metrics) == {
        "accuracy", "precision", "recall", "f1",
        "accuracy_std", "precision_std", "recall_std", "f1_std",
    }  # fmt: skip
    assert sum(map(sum, result.confusion)) == len(clean_sample)


def test_select_best_uses_the_metric():
    results = {
        "a": CvResult(metrics={"f1": 0.60, "accuracy": 0.90}, confusion=[]),
        "b": CvResult(metrics={"f1": 0.70, "accuracy": 0.80}, confusion=[]),
    }

    assert select_best(results, "f1") == "b"
    assert select_best(results, "accuracy") == "a"
