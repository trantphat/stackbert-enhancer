"""Fixed split manifest loading."""

from pathlib import Path

import pandas as pd

SPLIT_COLUMNS = ("sequence", "label", "split")


def load_split_manifest(path: str | Path) -> pd.DataFrame:
    """Load a fixed-split CSV manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    try:
        frame = pd.read_csv(manifest_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Split manifest could not be parsed: {manifest_path}") from error
    if frame.empty:
        raise ValueError(f"Split manifest is empty: {manifest_path}")
    missing = [column for column in SPLIT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Split manifest is missing columns: {missing}")
    if frame["split"].isna().any() or frame["split"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Split manifest has rows without a split: {manifest_path}")
    if frame.isna().any().any():
        raise ValueError(f"Split manifest contains missing values: {manifest_path}")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"Labels must be binary in {manifest_path}")
    return frame
