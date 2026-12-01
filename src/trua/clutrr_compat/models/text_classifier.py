"""Encoder classifier used by the matched CREST-style comparison."""

import torch
from torch import nn

from trua.clutrr_compat.models.backbones import build_backbone_model, is_decoder_only_model


class BaselineModel(nn.Module):
    def __init__(
        self,
        model_type,
        num_labels,
        *,
        model_name_or_path=None,
        use_qlora=False,
        load_in_4bit=False,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        pooling=None,
    ):
        super().__init__()
        model_type = model_type.lower()
        self.decoder_only = is_decoder_only_model(model_type)
        self.pooling = pooling or ("last_token" if self.decoder_only else "cls")
        self.encoder = build_backbone_model(
            model_type,
            model_name_or_path=model_name_or_path,
            use_qlora=use_qlora,
            load_in_4bit=load_in_4bit,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(self.hidden_size, num_labels)

    def _pool_sequence(self, output, attention_mask):
        if self.pooling == "cls":
            pooled = output[:, 0, :]
        else:
            token_lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
            batch_indices = torch.arange(output.size(0), device=output.device)
            pooled = output[batch_indices, token_lengths, :]
        return pooled

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            pooled = out.pooler_output
        else:
            pooled = self._pool_sequence(out.last_hidden_state, attention_mask)

        pooled = pooled.to(device=self.classifier.weight.device, dtype=self.classifier.weight.dtype)

        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}
