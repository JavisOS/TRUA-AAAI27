from trua.datasets.clutrr.alignment import align_entity_spans_to_tokens


class _CharacterTokenizer:
    def __call__(self, text, **kwargs):
        assert kwargs["return_offsets_mapping"] is True
        return {
            "input_ids": list(range(len(text) + 2)),
            "offset_mapping": [(0, 0)]
            + [(index, index + 1) for index in range(len(text))]
            + [(0, 0)],
        }


def test_alignment_uses_the_first_exact_occurrence():
    text = "[Ann] knows Anna. Later Ann meets Bob."

    aligned = align_entity_spans_to_tokens(
        text,
        ["Ann", "Anna", "Bob"],
        _CharacterTokenizer(),
    )

    assert aligned["Ann"]["char_span"] == (1, 4)
    assert aligned["Ann"]["token_span"] == (2, 5)
    assert aligned["Ann"]["all_occurrences"] == [(1, 4), (24, 27)]
    assert aligned["Anna"]["char_span"] == (12, 16)
    assert aligned["Bob"]["char_span"] == (34, 37)


def test_missing_entity_has_no_token_span():
    aligned = align_entity_spans_to_tokens(
        "Alice meets Bob.",
        ["Carol"],
        _CharacterTokenizer(),
    )

    assert aligned["Carol"]["token_span"] is None
    assert aligned["Carol"]["reason"] == "not_found"
