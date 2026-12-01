"""Shared encoder and tokenizer factories for the four paper backbones."""

from transformers import (
    AutoModel,
    AutoTokenizer,
    BertModel,
    BertTokenizerFast,
    DebertaV2Model,
    DebertaV2TokenizerFast,
    RobertaModel,
    RobertaTokenizerFast,
)


def build_tokenizer(model_type: str, model_name_or_path: str | None = None):
    model_type = model_type.lower()
    if model_name_or_path:
        return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if model_type == "bert":
        return BertTokenizerFast.from_pretrained("bert-base-uncased")
    if model_type == "roberta":
        return RobertaTokenizerFast.from_pretrained("roberta-base")
    if model_type == "deberta-v3":
        return DebertaV2TokenizerFast.from_pretrained("microsoft/deberta-v3-base")
    if model_type == "modernbert":
        return AutoTokenizer.from_pretrained(
            "answerdotai/ModernBERT-base", use_fast=True
        )
    raise ValueError(f"Unknown model type: {model_type}")


def build_backbone_model(
    model_type: str,
    *,
    model_name_or_path: str | None = None,
):
    model_type = model_type.lower()
    if model_name_or_path:
        return AutoModel.from_pretrained(model_name_or_path)

    if model_type == "bert":
        return BertModel.from_pretrained("bert-base-uncased")
    if model_type == "roberta":
        return RobertaModel.from_pretrained("roberta-base")
    if model_type == "deberta-v3":
        return DebertaV2Model.from_pretrained("microsoft/deberta-v3-base")
    if model_type == "modernbert":
        return AutoModel.from_pretrained("answerdotai/ModernBERT-base")
    raise ValueError(f"Unknown model type: {model_type}")
