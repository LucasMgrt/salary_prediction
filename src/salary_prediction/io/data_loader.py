"""Read and write datasets."""

from pathlib import Path

import pandas as pd
from deltalake import DeltaTable, write_deltalake

from salary_prediction.commons.utils import resolve_path

DATA_URL = "https://drive.google.com/file/d/1oi94gnQaAK7EM-hO4CC5GP7DV-S5UEoZ/view?usp=sharing"


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Read the raw census CSV without any correction.

    Args:
        path (str | Path): CSV path, absolute or relative to the project root.

    Returns:
        pd.DataFrame: Raw data.

    Raises:
        FileNotFoundError: If the file has not been downloaded yet.
    """
    csv_path = resolve_path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"{csv_path} not found. Download the dataset from {DATA_URL}")
    return pd.read_csv(csv_path)


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to Parquet, creating the parent folder.

    Args:
        df (pd.DataFrame): Data to save.
        path (str | Path): Target file.

    Returns:
        Path: Absolute path of the written file.
    """
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    return target


def save_delta(df: pd.DataFrame, path: str | Path) -> int:
    """Overwrite a Delta table and return its new version.

    Args:
        df (pd.DataFrame): Data to save.
        path (str | Path): Delta table folder.

    Returns:
        int: Delta version created by this write.
    """
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_deltalake(str(target), df, mode="overwrite")
    return DeltaTable(str(target)).version()


def load_delta(path: str | Path, version: int | None = None) -> pd.DataFrame:
    """Read a Delta table, optionally at a past version (time travel).

    Args:
        path (str | Path): Delta table folder.
        version (int | None): Version to read. Latest when None.

    Returns:
        pd.DataFrame: Table content.
    """
    table = DeltaTable(str(resolve_path(path)), version=version)
    return table.to_pandas(engine="datafusion")
