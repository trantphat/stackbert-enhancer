"""Load TOML configs."""

import tomllib
from pathlib import Path


def load_config(path: str | Path) -> dict:
    """Load a TOML config and flatten its top-level tables."""
    config_path = Path(path)
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    flat: dict = {}
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"config section {section!r} must be a table")
        duplicate = set(flat) & set(values)
        if duplicate:
            raise ValueError(f"duplicate config keys: {sorted(duplicate)}")
        flat.update(values)
    return flat
