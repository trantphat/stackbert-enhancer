"""Binary classification metrics and operating-threshold selection."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, roc_auc_score


@dataclass(frozen=True)
class BinaryMetrics:
    """Container for binary classification metrics."""

    accuracy: float
    sensitivity: float
    specificity: float
    mcc: float
    auc: float
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int

    def as_dict(self) -> dict:
        return {
            "acc": self.accuracy,
            "sn": self.sensitivity,
            "sp": self.specificity,
            "mcc": self.mcc,
            "auc": self.auc,
            "tp": self.true_positive,
            "tn": self.true_negative,
            "fp": self.false_positive,
            "fn": self.false_negative,
        }


def _flatten(values) -> np.ndarray:
    return np.asarray(values).reshape(-1)


def compute_binary_metrics(
    probabilities,
    labels,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute accuracy, sensitivity, specificity, MCC, and AUC."""
    probabilities = _flatten(probabilities).astype(float)
    raw_labels = _flatten(labels).astype(float)
    if probabilities.size == 0 or raw_labels.size == 0:
        raise ValueError("probabilities and labels must be non-empty")
    if probabilities.shape != raw_labels.shape:
        raise ValueError(
            f"Shape mismatch: probabilities {probabilities.shape} and labels {raw_labels.shape}"
        )
    if not np.isfinite(probabilities).all() or not np.isfinite(raw_labels).all():
        raise ValueError("probabilities and labels must contain only finite values")
    labels = (raw_labels >= 0.5).astype(int)

    predictions = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    accuracy = float(accuracy_score(labels, predictions))
    sensitivity = (
        float(true_positive / (true_positive + false_negative))
        if true_positive + false_negative > 0
        else 0.0
    )
    specificity = (
        float(true_negative / (true_negative + false_positive))
        if true_negative + false_positive > 0
        else 0.0
    )
    mcc = float(matthews_corrcoef(labels, predictions)) if len(np.unique(predictions)) > 1 else 0.0
    auc = float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) > 1 else 0.0

    return BinaryMetrics(
        accuracy=accuracy,
        sensitivity=sensitivity,
        specificity=specificity,
        mcc=mcc,
        auc=auc,
        true_positive=int(true_positive),
        true_negative=int(true_negative),
        false_positive=int(false_positive),
        false_negative=int(false_negative),
    )


def evaluate_metrics(probabilities, labels, threshold: float = 0.5):
    """Return metrics as a tuple."""
    result = compute_binary_metrics(probabilities, labels, threshold)
    return (
        result.accuracy,
        result.sensitivity,
        result.specificity,
        result.mcc,
        result.auc,
    )


def select_operating_threshold(
    labels,
    probabilities,
) -> tuple[float, float]:
    """Return the accuracy-maximizing threshold in the open interval (0, 1)."""
    raw_labels = _flatten(labels).astype(float)
    probabilities = _flatten(probabilities).astype(float)
    if probabilities.size == 0 or raw_labels.size == 0:
        raise ValueError("labels and probabilities must be non-empty")
    if probabilities.shape != raw_labels.shape:
        raise ValueError(
            f"Shape mismatch: probabilities {probabilities.shape} and labels {raw_labels.shape}"
        )
    if not np.isfinite(probabilities).all() or not np.isfinite(raw_labels).all():
        raise ValueError("labels and probabilities must contain only finite values")

    labels = (raw_labels >= 0.5).astype(int)
    candidates = np.unique(probabilities)
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]
    upper = float(np.nextafter(probabilities.max(), np.inf))
    if upper < 1.0:
        candidates = np.append(candidates, upper)
    if candidates.size == 0:
        raise ValueError("no threshold candidates in the open interval (0, 1)")
    best_accuracy = -1.0
    best_threshold = 0.5

    for threshold in candidates:
        accuracy = accuracy_score(labels, (probabilities >= threshold).astype(int))
        if accuracy > best_accuracy + 1e-12:
            best_accuracy = float(accuracy)
            best_threshold = float(threshold)
        elif abs(accuracy - best_accuracy) <= 1e-12 and threshold > best_threshold:
            best_threshold = float(threshold)

    return best_threshold, best_accuracy
