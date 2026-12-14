"""Reproducible train / test split."""

from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetSplit(NamedTuple):
    """Features and target for train and test.

    Attributes:
        x_train (pd.DataFrame): Training features.
        x_test (pd.DataFrame): Test features.
        y_train (pd.Series): Training target.
        y_test (pd.Series): Test target.
    """

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_dataset(df: pd.DataFrame, target: str, test_size: float, seed: int, stratify: bool = True) -> DatasetSplit:
    """Split a cleaned dataset, stratified on the target by default.

    Args:
        df (pd.DataFrame): Cleaned and validated data.
        target (str): Target column name.
        test_size (float): Share of rows kept for the test set.
        seed (int): Random seed.
        stratify (bool): Keep class proportions in both sets.

    Returns:
        DatasetSplit: Train and test features and target.
    """
    x = df.drop(columns=target)
    y = df[target]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y if stratify else None
    )
    return DatasetSplit(x_train, x_test, y_train, y_test)
