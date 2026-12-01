"""Evaluation protocol for saved prediction files."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np

from stackbert_enhancer.evaluation.metrics import compute_binary_metrics

DEFAULT_BOOTSTRAP = 10000
DEFAULT_SEED = 20261027

PREDICTION_KEYS = ("test_labels", "test_probabilities")


def _one_dimensional(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    array = np.squeeze(array)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {np.shape(values)}")
    return array


def _prepare_vectors(labels, probabilities) -> tuple[np.ndarray, np.ndarray]:
    label_array = np.asarray(labels, dtype=np.float64).reshape(-1)
    probability_array = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if label_array.shape != probability_array.shape:
        raise ValueError(
            f"Shape mismatch: labels {label_array.shape} and probabilities "
            f"{probability_array.shape}"
        )
    if label_array.size == 0:
        raise ValueError("Labels and probabilities must contain at least one row")
    if not np.isfinite(label_array).all():
        raise ValueError("Labels contain a non-finite value")
    if not np.isfinite(probability_array).all():
        raise ValueError("Probabilities contain a non-finite value")
    if np.any(probability_array < 0.0) or np.any(probability_array > 1.0):
        raise ValueError("Probabilities must lie between 0 and 1")
    return label_array, probability_array


def _validate_threshold(threshold) -> float:
    value = float(threshold)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(
            f"threshold must be a finite value strictly between 0 and 1, got {threshold!r}"
        )
    return value


def _class_counts(labels: np.ndarray) -> tuple[np.ndarray, int, int]:
    positive = labels >= 0.5
    n_positive = int(positive.sum())
    n_negative = int(positive.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        raise ValueError(
            "labels must contain both classes, "
            f"got n_positive={n_positive} and n_negative={n_negative}"
        )
    return positive, n_positive, n_negative


def _roc_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Return the Mann-Whitney AUC with average ranks for tied scores."""
    n_positive = int(labels.sum())
    n_negative = int(labels.size - n_positive)
    order = np.argsort(probabilities)
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order].astype(np.int64)
    boundaries = np.flatnonzero(np.diff(sorted_probabilities)) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, sorted_probabilities.size]
    positive_counts = np.add.reduceat(sorted_labels, starts)
    average_ranks = (starts + 1 + ends) / 2.0
    positive_rank_sum = float(np.dot(positive_counts, average_ranks))
    return (positive_rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)


def load_predictions(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load labels and probabilities from an .npz file."""
    prediction_path = Path(path)
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {prediction_path}")

    payload = np.load(prediction_path, allow_pickle=False)
    if isinstance(payload, np.ndarray):
        raise ValueError(f"{prediction_path}: expected an .npz archive with named arrays")
    with payload:
        missing = [key for key in PREDICTION_KEYS if key not in payload.files]
        if missing:
            raise ValueError(f"{prediction_path}: missing arrays {missing}")
        labels = _one_dimensional(payload["test_labels"], "test_labels")
        raw_probabilities = np.asarray(payload["test_probabilities"], dtype=np.float64)

    if raw_probabilities.ndim == 1:
        probabilities = raw_probabilities
    elif raw_probabilities.ndim == 2 and raw_probabilities.shape == (labels.shape[0], 1):
        probabilities = raw_probabilities[:, 0]
    elif raw_probabilities.ndim == 2:
        folds, rows = raw_probabilities.shape
        if folds < 1 or rows < 1:
            raise ValueError(
                f"{prediction_path}: test_probabilities has an empty shape "
                f"{raw_probabilities.shape}"
            )
        if folds == labels.shape[0] and rows == 2:
            raise ValueError(
                f"{prediction_path}: ambiguous (n, 2) probability matrix. "
                "Store a one-dimensional positive-class vector or an explicit "
                "(folds, n) matrix."
            )
        if rows != labels.shape[0]:
            raise ValueError(
                f"{prediction_path}: (folds, n) matrix has n={rows}, "
                f"but labels have {labels.shape[0]} rows"
            )
        warnings.warn(
            f"{prediction_path}: test_probabilities has shape "
            f"({folds}, {rows}). Averaging over the fold axis. New fixed-split "
            "runs must store a one-dimensional probability vector.",
            UserWarning,
            stacklevel=2,
        )
        probabilities = raw_probabilities.mean(axis=0)
    else:
        raise ValueError(
            f"{prediction_path}: test_probabilities must be one-dimensional or a "
            f"(folds, n) matrix, got shape {raw_probabilities.shape}"
        )

    if labels.shape != probabilities.shape:
        raise ValueError(
            f"{prediction_path}: shape mismatch, test_labels {labels.shape} and "
            f"test_probabilities {probabilities.shape}"
        )
    if labels.size == 0:
        raise ValueError(f"{prediction_path}: predictions are empty")
    if not np.isfinite(labels).all():
        raise ValueError(f"{prediction_path}: test_labels contain a non-finite value")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{prediction_path}: test_probabilities contain a non-finite value")
    return labels, probabilities


def evaluate_predictions(labels, probabilities, threshold: float = 0.5) -> dict:
    """Evaluate one probability vector at a fixed threshold."""
    label_array, probability_array = _prepare_vectors(labels, probabilities)
    threshold = _validate_threshold(threshold)
    _, n_positive, n_negative = _class_counts(label_array)
    result = compute_binary_metrics(probability_array, label_array, threshold).as_dict()
    result["n_positive"] = n_positive
    result["n_negative"] = n_negative
    return result


def paired_bootstrap(
    labels,
    probabilities_a,
    probabilities_b,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Return the paired bootstrap AUC difference and interval."""
    label_array, probability_a = _prepare_vectors(labels, probabilities_a)
    _, probability_b = _prepare_vectors(labels, probabilities_b)
    positive, _, _ = _class_counts(label_array)
    boot_count = int(n_boot)
    if boot_count < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot!r}")

    binary_labels = positive.astype(np.int8)
    observed_delta = float(
        _roc_auc(binary_labels, probability_a) - _roc_auc(binary_labels, probability_b)
    )
    rng = np.random.default_rng(seed)
    rows = label_array.size
    deltas = np.empty(boot_count, dtype=np.float64)
    valid = 0
    for _ in range(boot_count):
        index = rng.integers(0, rows, rows)
        sample_labels = binary_labels[index]
        if sample_labels.min() == sample_labels.max():
            continue
        deltas[valid] = _roc_auc(sample_labels, probability_a[index]) - _roc_auc(
            sample_labels, probability_b[index]
        )
        valid += 1
    if valid == 0:
        raise ValueError("no bootstrap sample contained both classes")

    deltas = deltas[:valid]
    return {
        "delta": observed_delta,
        "ci95": [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ],
        "fraction_le_0": float(np.mean(deltas <= 0.0)),
        "n_boot": int(valid),
    }


def bootstrap_auc_interval(
    labels,
    probabilities,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Return a bootstrap AUC interval for one prediction vector."""
    label_array, probability_array = _prepare_vectors(labels, probabilities)
    positive, _, _ = _class_counts(label_array)
    boot_count = int(n_boot)
    if boot_count < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot!r}")

    binary_labels = positive.astype(np.int8)
    observed_auc = float(_roc_auc(binary_labels, probability_array))
    rng = np.random.default_rng(seed)
    rows = label_array.size
    values = np.empty(boot_count, dtype=np.float64)
    valid = 0
    for _ in range(boot_count):
        index = rng.integers(0, rows, rows)
        sample_labels = binary_labels[index]
        if sample_labels.min() == sample_labels.max():
            continue
        values[valid] = _roc_auc(sample_labels, probability_array[index])
        valid += 1
    if valid == 0:
        raise ValueError("no bootstrap sample contained both classes")

    values = values[:valid]
    return {
        "auc": observed_auc,
        "ci95": [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ],
        "n_boot": int(valid),
    }


def subset_report(
    labels,
    probabilities,
    positive_mask,
    negative_mask,
    threshold: float = 0.5,
) -> dict:
    """Return metrics for selected positive and negative rows."""
    label_array, probability_array = _prepare_vectors(labels, probabilities)
    positive = np.asarray(positive_mask, dtype=bool).reshape(-1)
    negative = np.asarray(negative_mask, dtype=bool).reshape(-1)
    if positive.shape != label_array.shape or negative.shape != label_array.shape:
        raise ValueError(
            "positive_mask and negative_mask must match the label shape, got "
            f"{positive.shape}, {negative.shape}, and {label_array.shape}"
        )
    positive = positive & (label_array >= 0.5)
    negative = negative & (label_array < 0.5)
    if not positive.any():
        raise ValueError("positive_mask selects no positive row")
    if not negative.any():
        raise ValueError("negative_mask selects no negative row")
    selected = positive | negative
    return evaluate_predictions(label_array[selected], probability_array[selected], threshold)


def write_report(path: str | Path, report: dict) -> None:
    """Write a JSON report atomically."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
    )
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


__all__ = [
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_SEED",
    "bootstrap_auc_interval",
    "evaluate_predictions",
    "load_predictions",
    "paired_bootstrap",
    "subset_report",
    "write_report",
]
