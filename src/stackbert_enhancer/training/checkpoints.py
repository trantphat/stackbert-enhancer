"""Strict checkpoint loading for the k-mer classifier ablations."""

from collections.abc import Iterable
from pathlib import Path

import torch

from stackbert_enhancer.models import (
    KmerBertAttentionClassifier,
    KmerBertClassifier,
    KmerBertCnnClassifier,
    StackBertPreTrainedModel,
)

POOLING_SPECS: dict[
    str,
    tuple[type[StackBertPreTrainedModel], frozenset[str]],
] = {
    "mean": (
        KmerBertClassifier,
        frozenset(
            {
                "hidden_layer.weight",
                "hidden_layer.bias",
                "output_layer.weight",
                "output_layer.bias",
            }
        ),
    ),
    "cnn": (
        KmerBertCnnClassifier,
        frozenset(
            {
                "conv1d.weight",
                "conv1d.bias",
                "hidden_layer.weight",
                "hidden_layer.bias",
                "output_layer.weight",
                "output_layer.bias",
            }
        ),
    ),
    "attention": (
        KmerBertAttentionClassifier,
        frozenset(
            {
                "attention_layer.weight",
                "attention_layer.bias",
                "hidden_layer.weight",
                "hidden_layer.bias",
                "output_layer.weight",
                "output_layer.bias",
            }
        ),
    ),
}


def pooling_spec(
    pooling: str,
) -> tuple[type[StackBertPreTrainedModel], frozenset[str]]:
    """Return the classifier class and fresh-head keys for a pooling."""
    try:
        return POOLING_SPECS[pooling]
    except KeyError:
        raise ValueError(
            f"unknown pooling {pooling!r}, expected one of "
            f"{sorted(POOLING_SPECS)}"
        ) from None


def load_kmer_checkpoint(
    path: str | Path,
    device: torch.device,
    allowed_missing: Iterable[str],
    allowed_unexpected: Iterable[str],
    model_class: type[StackBertPreTrainedModel] = KmerBertClassifier,
    revision: str | None = None,
) -> StackBertPreTrainedModel:
    """Load a classifier checkpoint and reject unreviewed key changes."""
    allowed_missing = set(allowed_missing)
    allowed_unexpected = set(allowed_unexpected)
    model, loading_info = model_class.from_pretrained(
        path,
        num_labels=1,
        output_loading_info=True,
        ignore_mismatched_sizes=True,
        revision=revision,
    )
    missing_keys = set(loading_info["missing_keys"])
    unexpected_keys = set(loading_info["unexpected_keys"])
    mismatched_keys = set(loading_info.get("mismatched_keys", []))
    unexpected_extra = {
        key
        for key in unexpected_keys
        if key not in allowed_unexpected and not key.startswith("cls.predictions.")
    }
    if mismatched_keys or missing_keys - allowed_missing or unexpected_extra:
        raise ValueError(
            f"checkpoint does not match {model_class.__name__}: "
            f"missing={sorted(missing_keys)}, "
            f"unexpected={sorted(unexpected_extra)}, "
            f"mismatched={sorted(mismatched_keys)}"
        )
    return model.to(device)
