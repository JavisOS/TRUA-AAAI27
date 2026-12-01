#!/usr/bin/env python3
"""CREST-style counterfactual CLUTRR baseline.

This is an independent, fair-input adaptation for the CREST shortcut-mitigation
idea when official code is not available. It trains a plain encoder classifier
with final-label supervision plus two counterfactual views:

- entity-renamed story/query with the same label;
- reversed query with the inverse kinship label.

It does not use gold traces, paths, entity graphs, or TRUA modules.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from trua.clutrr_compat.config.relation_schema import RELATION_ID_MAP_21_WITH_NOTHING as relation_id_map
from trua.clutrr_compat.models.backbones import build_tokenizer, is_decoder_only_model
from trua.clutrr_compat.utils.parsing import parse_pair_literal


MALE_NAMES = [
    "Aaron",
    "Brian",
    "Caleb",
    "David",
    "Ethan",
    "Frank",
    "George",
    "Henry",
    "Isaac",
    "Jack",
    "Kevin",
    "Liam",
]
FEMALE_NAMES = [
    "Alice",
    "Beth",
    "Clara",
    "Diana",
    "Eva",
    "Fiona",
    "Grace",
    "Helen",
    "Iris",
    "Julia",
    "Karen",
    "Laura",
]

GENDERED_GROUPS = {
    "father": ("male", "parent"),
    "mother": ("female", "parent"),
    "son": ("male", "child"),
    "daughter": ("female", "child"),
    "brother": ("male", "sibling"),
    "sister": ("female", "sibling"),
    "uncle": ("male", "pibling"),
    "aunt": ("female", "pibling"),
    "nephew": ("male", "nibling"),
    "niece": ("female", "nibling"),
    "grandfather": ("male", "grandparent"),
    "grandmother": ("female", "grandparent"),
    "grandson": ("male", "grandchild"),
    "granddaughter": ("female", "grandchild"),
    "husband": ("male", "spouse"),
    "wife": ("female", "spouse"),
    "father-in-law": ("male", "parent_in_law"),
    "mother-in-law": ("female", "parent_in_law"),
    "son-in-law": ("male", "child_in_law"),
    "daughter-in-law": ("female", "child_in_law"),
}

INVERSE_GROUP = {
    "parent": "child",
    "child": "parent",
    "sibling": "sibling",
    "pibling": "nibling",
    "nibling": "pibling",
    "grandparent": "grandchild",
    "grandchild": "grandparent",
    "spouse": "spouse",
    "parent_in_law": "child_in_law",
    "child_in_law": "parent_in_law",
}

RELATION_BY_GROUP_GENDER = {(group, gender): rel for rel, (gender, group) in GENDERED_GROUPS.items()}


def parse_genders(text: str) -> dict[str, str]:
    genders: dict[str, str] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        name, gender = item.split(":", 1)
        gender = gender.strip().lower()
        if gender in {"male", "female"}:
            genders[name.strip()] = gender
    return genders


def inverse_relation_for_reversed_query(relation: str, original_subject_gender: str | None) -> str | None:
    if relation not in GENDERED_GROUPS or original_subject_gender not in {"male", "female"}:
        return None
    _, group = GENDERED_GROUPS[relation]
    inv_group = INVERSE_GROUP[group]
    return RELATION_BY_GROUP_GENDER.get((inv_group, original_subject_gender))


def replace_name(text: str, old: str, new: str) -> str:
    text = text.replace(f"[{old}]", f"[{new}]")
    return re.sub(rf"\b{re.escape(old)}\b", new, text)


def renamed_view(story: str, query: tuple[str, str], genders: dict[str, str], rng: random.Random):
    names = sorted(genders)
    male_pool = MALE_NAMES[:]
    female_pool = FEMALE_NAMES[:]
    rng.shuffle(male_pool)
    rng.shuffle(female_pool)
    mapping: dict[str, str] = {}
    male_idx = 0
    female_idx = 0
    for name in names:
        if genders.get(name) == "male":
            replacement = male_pool[male_idx % len(male_pool)]
            male_idx += 1
        else:
            replacement = female_pool[female_idx % len(female_pool)]
            female_idx += 1
        if replacement == name:
            replacement = f"{replacement}X"
        mapping[name] = replacement

    new_story = story
    for old in sorted(mapping, key=len, reverse=True):
        new_story = replace_name(new_story, old, mapping[old])

    return new_story, (mapping.get(query[0], query[0]), mapping.get(query[1], query[1]))


class CrestCLUTRRDataset(Dataset):
    def __init__(self, root: str, dataset: str, split: str, data_percentage: int = 100, seed: int = 0):
        self.dataset_dir = os.path.join(root, dataset)
        self.seed = seed
        self.data = []

        if os.path.exists(self.dataset_dir):
            file_names = [
                os.path.join(self.dataset_dir, name)
                for name in os.listdir(self.dataset_dir)
                if f"_{split}.csv" in name
            ]
            for file_name in sorted(file_names):
                with open(file_name, "r", newline="") as csv_file:
                    reader = csv.reader(csv_file)
                    next(reader)
                    self.data.extend(list(reader))
        else:
            print(f"Warning: Directory {self.dataset_dir} not found.")

        data_num = math.floor(len(self.data) * data_percentage / 100)
        self.data = self.data[:data_num]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        story = row[2]
        query = parse_pair_literal(row[3])
        if query is None:
            raise ValueError(f"Invalid query tuple format: {row[3]}")
        relation = row[5]
        genders = parse_genders(row[14] if len(row) > 14 else "")

        try:
            hops = int(row[10].split(".")[-1])
        except Exception:
            hops = -1

        rng = random.Random((self.seed + 17) * 1000003 + index)
        renamed_story, renamed_query = renamed_view(story, query, genders, rng)

        reverse_relation = inverse_relation_for_reversed_query(relation, genders.get(query[0]))
        if reverse_relation is None:
            reverse_query = query
            reverse_label = relation_id_map.get(relation, relation_id_map["nothing"])
            reverse_valid = False
        else:
            reverse_query = (query[1], query[0])
            reverse_label = relation_id_map[reverse_relation]
            reverse_valid = True

        return {
            "story": story,
            "query": f"{query[0]} and {query[1]}",
            "label": relation_id_map.get(relation, relation_id_map["nothing"]),
            "renamed_story": renamed_story,
            "renamed_query": f"{renamed_query[0]} and {renamed_query[1]}",
            "reverse_story": story,
            "reverse_query": f"{reverse_query[0]} and {reverse_query[1]}",
            "reverse_label": reverse_label,
            "reverse_valid": reverse_valid,
            "hops": hops,
        }


class CrestCollator:
    def __init__(self, tokenizer, device: torch.device, model_type: str):
        self.tokenizer = tokenizer
        self.device = device
        self.decoder_only = is_decoder_only_model(model_type)

    @staticmethod
    def _decoder_prompt(story: str, query: str) -> str:
        return f"Story: {story}\nQuestion: What is the relation between {query}?"

    def encode(self, stories, queries):
        if self.decoder_only:
            prompts = [self._decoder_prompt(story, query) for story, query in zip(stories, queries)]
            return self.tokenizer(
                text=prompts,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            ).to(self.device)
        return self.tokenizer(
            text=stories,
            text_pair=queries,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        ).to(self.device)

    def __call__(self, batch):
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long, device=self.device)
        reverse_labels = torch.tensor([b["reverse_label"] for b in batch], dtype=torch.long, device=self.device)
        reverse_mask = torch.tensor([b["reverse_valid"] for b in batch], dtype=torch.bool, device=self.device)
        hops = torch.tensor([b["hops"] for b in batch], dtype=torch.long, device=self.device)

        base = self.encode([b["story"] for b in batch], [b["query"] for b in batch])
        renamed = self.encode([b["renamed_story"] for b in batch], [b["renamed_query"] for b in batch])
        reverse = self.encode([b["reverse_story"] for b in batch], [b["reverse_query"] for b in batch])

        return {
            "base_input_ids": base.input_ids,
            "base_attention_mask": base.attention_mask,
            "renamed_input_ids": renamed.input_ids,
            "renamed_attention_mask": renamed.attention_mask,
            "reverse_input_ids": reverse.input_ids,
            "reverse_attention_mask": reverse.attention_mask,
            "labels": labels,
            "reverse_labels": reverse_labels,
            "reverse_mask": reverse_mask,
            "hops": hops,
        }
