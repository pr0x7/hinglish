"""Input assembly: one text budget, target first, segment ids per condition."""

from __future__ import annotations

import pytest

from experiment.features import encode_all, encode_target, max_possible_length
from helpers import make_target


def _tokens(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def test_lengths_follow_the_condition_and_add_nothing_else(tiny_tokenizer):
    target = make_target()
    texts = {
        "current": _tokens(tiny_tokenizer, target.text),
        "same": _tokens(tiny_tokenizer, target.same_text),
        "other": _tokens(tiny_tokenizer, target.other_text),
    }

    current = encode_target(target, "current", tiny_tokenizer)
    same = encode_target(target, "same", tiny_tokenizer)
    other = encode_target(target, "other", tiny_tokenizer)
    both = encode_target(target, "both", tiny_tokenizer)

    assert current.length == len(texts["current"]) + 2
    assert same.length == len(texts["current"]) + len(texts["same"]) + 3
    assert other.length == len(texts["current"]) + len(texts["other"]) + 3
    assert both.length == (
        len(texts["current"]) + len(texts["same"]) + len(texts["other"]) + 4
    )
    assert all(length <= max_possible_length(96, condition) for length, condition in zip(
        (current.length, same.length, other.length, both.length),
        ("current", "same", "other", "both"),
    ))


def test_target_segment_is_zero_and_context_is_one(tiny_tokenizer):
    target = make_target()
    encoded = encode_target(target, "both", tiny_tokenizer)
    target_tokens = len(_tokens(tiny_tokenizer, target.text))

    assert encoded.token_type_ids[0] == 0
    assert set(encoded.token_type_ids[1 : target_tokens + 1]) == {0}
    assert set(encoded.token_type_ids[target_tokens + 2 :]) == {1}
    assert encoded.attention_mask == (1,) * encoded.length


def test_context_order_is_same_then_other_for_both(tiny_tokenizer):
    # same_index 0 < other_index 1, so "both" must place the same-speaker line first.
    target = make_target(same_index=0, other_index=1)
    encoded = encode_target(target, "both", tiny_tokenizer)
    same_first = encode_target(target, "same", tiny_tokenizer)
    assert encoded.input_ids[: same_first.length] == same_first.input_ids

    # Same stays first even when it is more recent.
    flipped = make_target(same_index=0, other_index=1)
    flipped = flipped.__class__(**{**flipped.__dict__, "same_index": 3, "same_lag": 1})
    encoded_flipped = encode_target(flipped, "both", tiny_tokenizer)
    same_first = encode_target(flipped, "same", tiny_tokenizer)
    assert encoded_flipped.input_ids[: same_first.length] == same_first.input_ids


def test_each_text_is_capped_at_the_same_budget(tiny_tokenizer):
    long_text = " ".join(["maya"] * 200)
    target = make_target(text=long_text, same_text=long_text, other_text=long_text)
    encoded = encode_target(target, "both", tiny_tokenizer, max_tokens=96)
    assert encoded.length == 96 * 3 + 4
    assert len(encode_target(target, "current", tiny_tokenizer, max_tokens=96).input_ids) == 98


def test_target_is_truncated_identically_in_every_condition(tiny_tokenizer):
    long_text = " ".join(["kya"] * 200)
    target = make_target(text=long_text)
    current = encode_target(target, "current", tiny_tokenizer).input_ids
    for condition in ("same", "other", "both"):
        longer = encode_target(target, condition, tiny_tokenizer).input_ids
        assert longer[: len(current)] == current


def test_length_overflow_is_an_error(tiny_tokenizer):
    target = make_target(text=" ".join(["maya"] * 200))
    with pytest.raises(ValueError, match="exceeds max_length"):
        encode_target(target, "current", tiny_tokenizer, max_tokens=96, max_length=50)


def test_unknown_condition_is_rejected(tiny_tokenizer):
    with pytest.raises(ValueError, match="unknown condition"):
        encode_target(make_target(), "previous", tiny_tokenizer)


def test_max_possible_length_matches_the_config(tiny_tokenizer):
    assert max_possible_length(96, "current") == 98
    assert max_possible_length(96, "same") == 195
    assert max_possible_length(96, "other") == 195
    assert max_possible_length(96, "both") == 292


def test_encode_all_preserves_order(tiny_tokenizer):
    targets = [make_target(record_index=index, turn_index=2) for index in range(5)]
    encoded = encode_all(targets, "same", tiny_tokenizer)
    assert len(encoded) == len(targets)
    assert [len(item.input_ids) for item in encoded] == [
        len(encode_target(target, "same", tiny_tokenizer).input_ids) for target in targets
    ]
