from salary_prediction.jobs.splitting import split_dataset


def test_split_is_reproducible(clean_sample):
    first = split_dataset(clean_sample, "salary", test_size=0.2, seed=42)
    second = split_dataset(clean_sample, "salary", test_size=0.2, seed=42)
    other = split_dataset(clean_sample, "salary", test_size=0.2, seed=7)

    assert first.x_test.index.equals(second.x_test.index)
    assert not first.x_test.index.equals(other.x_test.index)


def test_split_sizes_and_stratification(clean_sample):
    split = split_dataset(clean_sample, "salary", test_size=0.2, seed=42)

    assert len(split.x_train) == 320
    assert len(split.x_test) == 80
    assert "salary" not in split.x_train.columns
    overall = (clean_sample["salary"] == ">50k").mean()
    assert abs((split.y_test == ">50k").mean() - overall) < 0.02
    assert abs((split.y_train == ">50k").mean() - overall) < 0.02
