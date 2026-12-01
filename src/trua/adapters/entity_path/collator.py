import torch

from trua.datasets.clutrr.schema import RELATION_ID_MAP_21_WITH_NOTHING as relation_id_map


class EntityPathCollator:
    def __init__(
        self,
        tokenizer,
        device=None,
        model_type="roberta",
        unit_encoding_mode="joint",
    ):
        self.tokenizer = tokenizer
        self.model_type = model_type
        if unit_encoding_mode not in {"joint", "separate"}:
            raise ValueError(f"Unsupported unit encoding mode: {unit_encoding_mode}")
        self.unit_encoding_mode = unit_encoding_mode

    def _tokenize(self, texts, text_pair=None, *, max_length):
        encoded = self.tokenizer(
            texts,
            text_pair,
            padding=True,
            truncation=False,
            return_tensors="pt",
            add_special_tokens=True,
        )
        if encoded["input_ids"].size(1) > max_length:
            raise ValueError(
                f"Tokenized input length {encoded['input_ids'].size(1)} exceeds "
                f"the supported limit {max_length}; inputs are never truncated"
            )
        return encoded

    def __call__(self, batch):
        if not batch:
            return None

        stories = [b["story"] for b in batch]
        queries = [f"{b['query'][0]} and {b['query'][1]}" for b in batch]
        targets = torch.tensor([b["target_id"] for b in batch], dtype=torch.long)
        hops = torch.tensor([b["hops"] for b in batch], dtype=torch.long)
        query_indices = torch.tensor([b["query_indices"] for b in batch], dtype=torch.long)

        query_enc = None
        if self.unit_encoding_mode == "separate":
            # Preserve the query string used by joint encoding, but keep it out
            # of the sequence from which text-grounded entity units are pooled.
            enc = self._tokenize(stories, max_length=512)
            query_enc = self._tokenize(queries, max_length=64)
        else:
            enc = self._tokenize(stories, queries, max_length=512)

        enc_aug = None
        query_enc_aug = None
        if "aug_story" in batch[0]:
            aug_stories = [b["aug_story"] for b in batch]
            aug_queries = [f"{b['aug_query'][0]} and {b['aug_query'][1]}" for b in batch]
            if self.unit_encoding_mode == "separate":
                enc_aug = self._tokenize(aug_stories, max_length=512)
                query_enc_aug = self._tokenize(aug_queries, max_length=64)
            else:
                enc_aug = self._tokenize(
                    aug_stories,
                    aug_queries,
                    max_length=512,
                )
        max_path_len = max([len(b["path_indices"]) for b in batch])
        path_node_ids = torch.full((len(batch), max_path_len), -1, dtype=torch.long)

        max_rel_len = max([len(b.get("path_rel_labels", [])) for b in batch])
        path_rel_ids = torch.full((len(batch), max_rel_len), -1, dtype=torch.long)

        max_entities = max([b["num_nodes"] for b in batch])
        entity_spans = torch.full((len(batch), max_entities, 2), -1, dtype=torch.long)
        aug_entity_spans = torch.full((len(batch), max_entities, 2), -1, dtype=torch.long)

        for i, b in enumerate(batch):
            p_len = len(b["path_indices"])
            path_node_ids[i, :p_len] = torch.tensor(b["path_indices"], dtype=torch.long)

            rels = b.get("path_rel_labels", [])
            for j, rel in enumerate(rels):
                if j >= max_rel_len:
                    break
                path_rel_ids[i, j] = relation_id_map.get(rel, relation_id_map.get("nothing", 0))

            spans = b["node_spans"]
            for j, span in enumerate(spans):
                if span is not None:
                    entity_spans[i, j, 0] = span[0]
                    entity_spans[i, j, 1] = span[1]
            if "aug_node_spans" in b:
                aug_spans = b["aug_node_spans"]
                for j, span in enumerate(aug_spans):
                    if span is not None:
                        aug_entity_spans[i, j, 0] = span[0]
                        aug_entity_spans[i, j, 1] = span[1]
        return {
            "input_ids": enc.input_ids,
            "attention_mask": enc.attention_mask,
            "query_input_ids": query_enc.input_ids if query_enc else None,
            "query_attention_mask": query_enc.attention_mask if query_enc else None,
            "labels": targets,
            "hops": hops,
            "path_node_ids": path_node_ids,
            "path_rel_ids": path_rel_ids,
            "entity_spans": entity_spans,
            "query_indices": query_indices,
            "raw_batch": batch,
            "aug_input_ids": enc_aug.input_ids if enc_aug else None,
            "aug_attention_mask": enc_aug.attention_mask if enc_aug else None,
            "aug_query_input_ids": query_enc_aug.input_ids if query_enc_aug else None,
            "aug_query_attention_mask": (
                query_enc_aug.attention_mask if query_enc_aug else None
            ),
            "aug_entity_spans": aug_entity_spans if enc_aug else None,
        }
