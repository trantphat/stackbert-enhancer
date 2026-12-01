"""DNABERT classifiers and feature extractors."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


def _classifier_dropout(config) -> float:
    """Return the classifier dropout rate."""
    value = getattr(config, "classifier_dropout", None)
    return 0.30 if value is None else float(value)


def _ensure_attention_mask(
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Treat an input without a mask as an unpadded batch."""
    if attention_mask is None and input_ids is not None:
        return torch.ones_like(input_ids)
    return attention_mask


def dna_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return a mask that keeps DNA tokens and drops CLS, SEP, and padding."""
    mask = attention_mask.to(dtype=torch.bool).clone()
    mask[:, 0] = False
    lengths = attention_mask.sum(dim=1).to(dtype=torch.long)
    valid = lengths > 0
    row_index = torch.arange(mask.size(0), device=mask.device)[valid]
    mask[row_index, lengths[valid] - 1] = False
    return mask


def masked_mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Mean-pool DNA tokens while excluding CLS, SEP, and padding."""
    if attention_mask is None:
        return hidden_states[:, 1:-1, :].mean(dim=1)

    token_mask = dna_token_mask(attention_mask).unsqueeze(-1)
    token_count = token_mask.sum(dim=1).clamp_min(1.0)
    return (hidden_states * token_mask).sum(dim=1) / token_count


def masked_attention_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scores: torch.Tensor,
) -> torch.Tensor:
    """Attention-pool DNA tokens with a masked softmax."""
    if attention_mask is None:
        token_mask = torch.ones_like(scores, dtype=torch.bool)
        token_mask[:, 0] = False
        token_mask[:, -1] = False
    else:
        token_mask = dna_token_mask(attention_mask)

    masked_scores = scores.masked_fill(
        ~token_mask,
        torch.finfo(scores.dtype).min,
    )
    weights = torch.softmax(masked_scores, dim=1)
    pooled = (hidden_states * weights.unsqueeze(-1)).sum(dim=1)
    empty = ~token_mask.any(dim=1)
    if bool(empty.any()):
        pooled = pooled.masked_fill(empty.unsqueeze(-1), 0.0)
    return pooled


class StackBertPreTrainedModel(BertPreTrainedModel):
    """Base model with tied-weights compatibility."""

    @property
    def all_tied_weights_keys(self):
        tied = getattr(self, "_all_tied_weights_keys", None)
        if tied is not None:
            return tied
        tied = getattr(self, "_tied_weights_keys", None)
        if isinstance(tied, dict):
            return tied
        if isinstance(tied, (list, tuple, set)):
            return {key: None for key in tied}
        return {}

    @all_tied_weights_keys.setter
    def all_tied_weights_keys(self, value):
        self._all_tied_weights_keys = value


class KmerBertClassifier(StackBertPreTrainedModel):
    """Mean-pooled DNABERT binary classifier."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        dropout = _classifier_dropout(config)
        self.dropout = nn.Dropout(dropout)
        self.hidden_layer = nn.Linear(config.hidden_size, 32)
        self.tanh_activation = nn.Tanh()
        self.output_layer = nn.Linear(32, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        kmer: int = 3,
        return_dict: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor] | SequenceClassifierOutput:
        # kmer is already encoded by the tokenizer.
        del kmer
        attention_mask = _ensure_attention_mask(input_ids, attention_mask)
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = masked_mean_pool(bert_output.last_hidden_state, attention_mask)
        hidden = self.tanh_activation(self.hidden_layer(self.dropout(pooled)))
        raw_logits = self.output_layer(hidden)

        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(
                raw_logits.view(-1),
                labels.to(dtype=torch.float32).view(-1),
            )

        if not return_dict:
            output = (raw_logits,)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=raw_logits,
            hidden_states=bert_output.hidden_states,
            attentions=bert_output.attentions,
        )

    @torch.inference_mode()
    def predict_proba(self, input_ids, attention_mask=None, token_type_ids=None):
        """Return positive-class probabilities."""
        self.eval()
        output = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return torch.sigmoid(output.logits)


class KmerBertCnnClassifier(StackBertPreTrainedModel):
    """CNN-pooled classifier."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        dropout = _classifier_dropout(config)
        self.conv1d = nn.Conv1d(config.hidden_size, 64, kernel_size=3)
        self.relu_activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.hidden_layer = nn.Linear(64, 32)
        self.tanh_activation = nn.Tanh()
        self.output_layer = nn.Linear(32, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        kmer: int = 3,
        return_dict: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor] | SequenceClassifierOutput:
        del kmer
        attention_mask = _ensure_attention_mask(input_ids, attention_mask)
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        token_states = bert_output.last_hidden_state
        if attention_mask is None:
            attention_mask = torch.ones(
                token_states.size(0),
                token_states.size(1),
                dtype=torch.long,
                device=token_states.device,
            )
        lengths = attention_mask.sum(dim=1).to(dtype=torch.long)
        max_length = int(lengths.max().item())
        if max_length < 3:
            raise ValueError(
                f"CNN pooling needs at least 3 tokens, got max_length={max_length}"
            )
        token_states = token_states[:, :max_length, :]
        token_mask = dna_token_mask(attention_mask[:, :max_length])
        token_states = token_states * token_mask.unsqueeze(-1).to(token_states.dtype)
        window_mask = token_mask.unfold(1, 3, 1).all(dim=2)

        conv_output = self.relu_activation(self.conv1d(token_states.permute(0, 2, 1)))
        conv_output = conv_output.masked_fill(
            ~window_mask.unsqueeze(1),
            torch.finfo(conv_output.dtype).min,
        )
        pooled = torch.max(conv_output, dim=2).values
        no_window = ~window_mask.any(dim=1)
        if bool(no_window.any()):
            pooled = pooled.masked_fill(no_window.unsqueeze(-1), 0.0)
        hidden = self.tanh_activation(self.hidden_layer(self.dropout(pooled)))
        raw_logits = self.output_layer(hidden)

        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(
                raw_logits.view(-1),
                labels.to(dtype=torch.float32).view(-1),
            )

        if not return_dict:
            output = (raw_logits,)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=raw_logits,
            hidden_states=bert_output.hidden_states,
            attentions=bert_output.attentions,
        )

    @torch.inference_mode()
    def predict_proba(self, input_ids, attention_mask=None, token_type_ids=None):
        """Return positive-class probabilities."""
        self.eval()
        output = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return torch.sigmoid(output.logits)


class KmerBertAttentionClassifier(StackBertPreTrainedModel):
    """Attention-pooled classifier."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        dropout = _classifier_dropout(config)
        self.attention_layer = nn.Linear(config.hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        self.hidden_layer = nn.Linear(config.hidden_size, 32)
        self.tanh_activation = nn.Tanh()
        self.output_layer = nn.Linear(32, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        kmer: int = 3,
        return_dict: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor] | SequenceClassifierOutput:
        del kmer
        attention_mask = _ensure_attention_mask(input_ids, attention_mask)
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        token_states = bert_output.last_hidden_state
        scores = self.attention_layer(token_states).squeeze(-1)
        pooled = masked_attention_pool(token_states, attention_mask, scores)
        hidden = self.tanh_activation(self.hidden_layer(self.dropout(pooled)))
        raw_logits = self.output_layer(hidden)

        loss = None
        if labels is not None:
            loss = F.binary_cross_entropy_with_logits(
                raw_logits.view(-1),
                labels.to(dtype=torch.float32).view(-1),
            )

        if not return_dict:
            output = (raw_logits,)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=raw_logits,
            hidden_states=bert_output.hidden_states,
            attentions=bert_output.attentions,
        )

    @torch.inference_mode()
    def predict_proba(self, input_ids, attention_mask=None, token_type_ids=None):
        """Return positive-class probabilities."""
        self.eval()
        output = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return torch.sigmoid(output.logits)


class KmerAttentionExtractor(StackBertPreTrainedModel):
    """Return the last-layer multi-head attention tensor."""

    def __init__(self, config) -> None:
        super().__init__(config)
        config._attn_implementation = "eager"
        self.bert = BertModel(config, add_pooling_layer=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_attentions=True,
            return_dict=True,
        )
        if bert_output.attentions is None:
            raise RuntimeError("BERT did not return attention tensors.")
        return bert_output.attentions[-1]


class KmerLogitsExtractor(StackBertPreTrainedModel):
    """Return raw logits."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        dropout = _classifier_dropout(config)
        self.dropout = nn.Dropout(dropout)
        self.hidden_layer = nn.Linear(config.hidden_size, 32)
        self.tanh_activation = nn.Tanh()
        self.output_layer = nn.Linear(32, 1)
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kmer: int = 3,
        return_dict: bool | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor] | SequenceClassifierOutput:
        del kmer
        attention_mask = _ensure_attention_mask(input_ids, attention_mask)
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = masked_mean_pool(bert_output.last_hidden_state, attention_mask)
        hidden = self.tanh_activation(self.hidden_layer(self.dropout(pooled)))
        raw_logits = self.output_layer(hidden)

        if not return_dict:
            return (raw_logits,)

        return SequenceClassifierOutput(
            loss=None,
            logits=raw_logits,
            hidden_states=bert_output.hidden_states,
            attentions=bert_output.attentions,
        )
