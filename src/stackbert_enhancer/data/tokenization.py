"""Tokenization, sequence datasets, and the tensor cache."""

import hashlib
import os
import pickle
import tempfile
from collections.abc import Iterable
from pathlib import Path

import torch
import transformers
from torch.utils.data import Dataset
from transformers import BertTokenizer

from stackbert_enhancer.data.canonical import read_sequence_table

_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
if (_PACKAGE_ROOT / "requirements.lock").is_file() or (
    _PACKAGE_ROOT / "pyproject.toml"
).is_file():
    _DEFAULT_CACHE_ROOT = _PACKAGE_ROOT / ".cache" / "tokenized"
else:
    _DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "stackbert" / "tokenized"
DEFAULT_CACHE_DIR = Path(
    os.environ.get("STACKBERT_CACHE_DIR", _DEFAULT_CACHE_ROOT)
).expanduser()


def get_tokenizer(
    model_path: str | Path,
    revision: str | None = None,
) -> BertTokenizer:
    """Load a tokenizer from a local directory or a Hub model ID."""
    return BertTokenizer.from_pretrained(str(model_path), revision=revision)


class TokenizedSequenceDataset(Dataset):
    """Dataset of pre-tokenized DNA sequences and binary labels."""

    def __init__(self, encodings, labels: Iterable[float]) -> None:
        self.encodings = {
            key: torch.as_tensor(value, dtype=torch.long) for key, value in encodings.items()
        }
        if len(labels) > 0 and isinstance(labels[0], str):
            self.labels = list(labels)
        else:
            self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __getitem__(self, index: int):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item

    def __len__(self) -> int:
        return len(self.labels)


def smooth_binary_labels(labels: Iterable[float], epsilon: float) -> list[float]:
    """Apply symmetric binary label smoothing without mutating the input."""
    if not 0.0 <= epsilon < 0.5:
        raise ValueError(f"epsilon must be in [0, 0.5), got {epsilon}")
    values = list(labels)
    if any(label not in (0, 1) for label in values):
        raise ValueError("labels must be exactly 0 or 1")
    return [epsilon if label == 0 else 1.0 - epsilon for label in values]


def _fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def _cache_key(
    data_path: Path,
    model_path: Path,
    max_length: int,
    training: bool,
    epsilon: float,
    revision: str | None = None,
) -> str:
    parts = [
        _fingerprint(data_path),
        str(model_path.resolve()),
        str(revision),
        transformers.__version__,
        BertTokenizer.__name__,
        str(max_length),
        str(training),
        str(epsilon),
    ]
    for name in (
        "vocab.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        tokenizer_file = model_path / name
        if tokenizer_file.is_file():
            parts.append(_fingerprint(tokenizer_file))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def load_tokenized_dataset(
    data_path: str,
    model_path: str,
    max_length: int,
    training: bool = False,
    epsilon: float = 0.0,
    use_cache: bool = True,
    cache_dir: str | None = None,
    revision: str | None = None,
) -> TokenizedSequenceDataset:
    """Load a tab-separated sequence file and return tokenized tensors."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    tokenizer_path = Path(model_path)
    cache_path = None
    if use_cache:
        root = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        key = _cache_key(
            path,
            tokenizer_path,
            max_length,
            training,
            epsilon,
            revision,
        )
        cache_path = root / f"{key}.pt"
        if cache_path.is_file():
            try:
                payload = torch.load(cache_path, map_location="cpu", weights_only=True)
                if not isinstance(payload, dict):
                    raise ValueError("cache payload is not a mapping")
                encodings = {
                    name: value for name, value in payload.items() if name != "labels"
                }
                return TokenizedSequenceDataset(encodings, payload["labels"])
            except (
                OSError,
                RuntimeError,
                KeyError,
                ValueError,
                TypeError,
                EOFError,
                pickle.UnpicklingError,
                AttributeError,
            ):
                cache_path.unlink(missing_ok=True)

    frame = read_sequence_table(path)
    labels = frame["label"].astype(float).tolist()
    if training and epsilon > 0:
        labels = smooth_binary_labels(labels, epsilon)

    tokenizer = get_tokenizer(str(tokenizer_path), revision=revision)
    encodings = tokenizer(
        frame["sequence"].tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    dataset = TokenizedSequenceDataset(encodings, labels)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(dataset.encodings)
        payload["labels"] = dataset.labels
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=cache_path.parent,
            prefix=cache_path.name + ".",
            suffix=".tmp",
        )
        try:
            with os.fdopen(file_descriptor, "wb") as handle:
                torch.save(payload, handle)
            os.replace(temporary_name, cache_path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    return dataset
