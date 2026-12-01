"""StackBERT-Enhancer core package."""

__version__ = "0.1.0"

__all__ = [
    "KmerAttentionExtractor",
    "KmerBertAttentionClassifier",
    "KmerBertClassifier",
    "KmerBertCnnClassifier",
    "KmerLogitsExtractor",
    "masked_attention_pool",
    "masked_mean_pool",
]


def __getattr__(name):
    """Load model symbols lazily so evaluation and data imports stay light."""
    if name in __all__:
        from stackbert_enhancer.models import kmer_bert

        return getattr(kmer_bert, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
