#!/usr/bin/env python3
"""Evaluate a saved prediction file and write a JSON report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from stackbert_enhancer.evaluation.protocol import (
    DEFAULT_BOOTSTRAP,
    DEFAULT_SEED,
    bootstrap_auc_interval,
    evaluate_predictions,
    load_predictions,
    paired_bootstrap,
    subset_report,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction .npz with test_labels and test_probabilities arrays",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Optional labels .npz, .npy, or table that overrides test_labels",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Pre-registered decision threshold strictly between 0 and 1",
    )
    parser.add_argument(
        "--bootstrap",
        default=None,
        help=(
            "Positive resample count for a one-sample AUC interval, or a second "
            "prediction .npz for a paired AUC comparison"
        ),
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        default=None,
        help="Training table used to mark leaked test rows",
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=None,
        help="Test table aligned with the prediction rows",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON report",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed for bootstrap resampling",
    )
    return parser


def load_label_file(path: Path) -> np.ndarray:
    """Load a label vector from an ``.npz``, ``.npy``, or text table."""
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            if "test_labels" not in payload.files:
                raise ValueError(f"{path}: missing test_labels array")
            values = np.asarray(payload["test_labels"], dtype=np.float64)
    elif path.suffix == ".npy":
        values = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    else:
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            values = np.asarray(
                [float(line.rsplit("\t", 1)[-1].rsplit(",", 1)[-1]) for line in rows],
                dtype=np.float64,
            )
        except ValueError as error:
            raise ValueError(
                f"{path}: labels must be the last tab-separated or comma-separated field"
            ) from error
    values = np.squeeze(values)
    if values.ndim != 1:
        raise ValueError(f"{path}: labels must be one-dimensional, got {values.shape}")
    if values.size == 0:
        raise ValueError(f"{path}: labels are empty")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: labels contain a non-finite value")
    return values


def read_tokens(path: Path) -> list[str]:
    """Read the first tab-separated field of every non-empty row."""
    if not path.is_file():
        raise FileNotFoundError(f"Sequence table not found: {path}")
    rows = path.read_text(encoding="utf-8").splitlines()
    return [line.split("\t", 1)[0] for line in rows if line.strip()]


def parse_bootstrap(value: str | None) -> tuple[int | None, Path | None]:
    """Interpret ``--bootstrap`` as a resample count or a baseline path."""
    if value is None:
        return None, None
    candidate = Path(value)
    if candidate.is_file():
        return None, candidate
    try:
        n_boot = int(value)
    except ValueError:
        return None, candidate
    if n_boot < 1:
        raise ValueError("--bootstrap must be a positive resample count or a baseline file")
    return n_boot, None


def build_report(args: argparse.Namespace) -> dict:
    labels, probabilities = load_predictions(args.predictions)
    labels_source = str(args.predictions)
    if args.labels is not None:
        labels = load_label_file(args.labels)
        if labels.shape != probabilities.shape:
            raise ValueError(
                f"{args.labels}: shape mismatch, labels {labels.shape} and "
                f"probabilities {probabilities.shape}"
            )
        labels_source = str(args.labels)

    overall = evaluate_predictions(labels, probabilities, args.threshold)
    report = {
        "predictions": str(args.predictions),
        "labels_source": labels_source,
        "n": int(labels.size),
        "threshold": float(args.threshold),
        "seed": int(args.seed),
        "overall": overall,
        "subsets": None,
        "bootstrap": None,
    }

    if (args.train_data is None) != (args.test_data is None):
        raise ValueError("--train-data and --test-data must be provided together")
    if args.train_data is not None:
        test_tokens = read_tokens(args.test_data)
        if len(test_tokens) != labels.size:
            raise ValueError(
                f"{args.test_data}: {len(test_tokens)} rows do not match "
                f"{labels.size} prediction rows"
            )
        train_tokens = set(read_tokens(args.train_data))
        leaked = np.asarray([token in train_tokens for token in test_tokens], dtype=bool)
        positive = labels >= 0.5
        negative = ~positive
        subsets = {}
        for name, positive_mask in (
            ("leaked_positive", leaked),
            ("unseen_positive", ~leaked),
        ):
            if int((positive_mask & positive).sum()) == 0:
                subsets[name] = None
            else:
                subsets[name] = subset_report(
                    labels,
                    probabilities,
                    positive_mask,
                    negative,
                    args.threshold,
                )
        report["subsets"] = subsets
        report["leak_counts"] = {
            "leaked_positive": int((leaked & positive).sum()),
            "unseen_positive": int((~leaked & positive).sum()),
            "leaked_negative": int((leaked & negative).sum()),
            "negative": int(negative.sum()),
        }

    n_boot, baseline_path = parse_bootstrap(args.bootstrap)
    if n_boot is not None:
        report["bootstrap"] = bootstrap_auc_interval(
            labels,
            probabilities,
            n_boot=n_boot,
            seed=args.seed,
        )
    elif baseline_path is not None:
        baseline_labels, baseline_probabilities = load_predictions(baseline_path)
        if baseline_labels.shape != labels.shape or not np.array_equal(
            baseline_labels >= 0.5, labels >= 0.5
        ):
            raise ValueError(f"{baseline_path}: labels do not match the evaluated labels")
        report["baseline"] = str(baseline_path)
        report["bootstrap"] = paired_bootstrap(
            labels,
            probabilities,
            baseline_probabilities,
            n_boot=DEFAULT_BOOTSTRAP,
            seed=args.seed,
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = build_report(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    write_report(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"saved={args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
