"""Align the first textual occurrence of each CLUTRR entity to token spans."""

from __future__ import annotations

import re
from collections.abc import Iterable


def _entity_name(entity: str | dict) -> str:
    if isinstance(entity, str):
        return entity
    return str(entity.get("name", ""))


def _occurrence_spans(text: str, name: str) -> list[tuple[int, int]]:
    """Return exact name spans, including names written inside brackets."""
    escaped = re.escape(name)
    pattern = re.compile(
        rf"\[(?P<bracketed>{escaped})\]|(?<!\w)(?P<plain>{escaped})(?!\w)"
    )
    spans = []
    for match in pattern.finditer(text):
        group = "bracketed" if match.group("bracketed") is not None else "plain"
        spans.append(match.span(group))
    return spans


def _token_span(offsets, char_span: tuple[int, int]) -> tuple[int, int] | None:
    char_start, char_end = char_span
    covered = [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > char_start and token_start < char_end
    ]
    if not covered:
        return None
    return covered[0], covered[-1] + 1


def align_entity_spans_to_tokens(
    text: str,
    entities: Iterable[str | dict],
    tokenizer,
) -> dict[str, dict]:
    """Map each entity to subwords in its first exact textual occurrence.

    The returned spans use the half-open ``[start, end)`` convention expected
    by the entity-path adapter. A fast tokenizer with offset mappings is
    required so the alignment remains independent of tokenizer vocabulary.
    """
    try:
        encoding = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
    except (NotImplementedError, TypeError) as error:
        raise ValueError(
            "Entity alignment requires a fast tokenizer with offset mappings"
        ) from error

    offsets = encoding.get("offset_mapping")
    if offsets is None:
        raise ValueError("Tokenizer output does not contain offset mappings")

    results = {}
    for entity in entities:
        name = _entity_name(entity)
        if not name:
            continue
        occurrences = _occurrence_spans(text, name)
        first = occurrences[0] if occurrences else None
        results[name] = {
            "name": name,
            "char_span": first,
            "token_span": _token_span(offsets, first) if first else None,
            "all_occurrences": occurrences,
            "reason": "first_occurrence" if first else "not_found",
        }
    return results
