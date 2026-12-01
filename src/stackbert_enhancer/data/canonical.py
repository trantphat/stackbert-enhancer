"""Canonical sequence table loading and validation."""

from pathlib import Path

import pandas as pd

SEQUENCE_COLUMNS = ("sequence", "label")


def read_sequence_table(path: str | Path) -> pd.DataFrame:
    """Read a tab-separated sequence table with binary labels."""
    table_path = Path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {table_path}")
    try:
        frame = pd.read_csv(
            table_path,
            sep="\t",
            header=None,
            names=list(SEQUENCE_COLUMNS),
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Dataset could not be parsed: {table_path}") from error
    if frame.empty:
        raise ValueError(f"Dataset is empty: {table_path}")
    if frame.isna().any().any():
        raise ValueError(f"Dataset contains missing values: {table_path}")
    if frame["sequence"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Dataset contains blank sequences: {table_path}")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"Labels must be binary in {table_path}")
    return frame
