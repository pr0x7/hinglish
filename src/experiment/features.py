"""Turning targets into model inputs.

One rule for every condition: each text is tokenised on its own and truncated to
``model.max_tokens_per_text`` (96) subword tokens *before* special tokens are
added, so the target is never shortened differently across runs.

Layout (BERT pair semantics, target always first)::

    current:  [CLS] target [SEP]
    same:     [CLS] target [SEP] same   [SEP]
    other:    [CLS] target [SEP] other  [SEP]
    both:     [CLS] target [SEP] same   [SEP] other [SEP]

Segment ids are 0 for the target and 1 for every context token, matching the
tokenizer's own ``create_token_type_ids_from_sequences`` for a sentence pair.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

from .data import Target

CONDITIONS: tuple[str, ...] = ("current", "same", "other", "both")


@dataclasses.dataclass(frozen=True)
class Encoded:
    input_ids: tuple[int, ...]
    token_type_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.input_ids)


def _encode_text(tokenizer: Any, text: str, max_tokens: int) -> list[int]:
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    return ids[:max_tokens]


def encode_target(
    target: Target,
    condition: str,
    tokenizer: Any,
    max_tokens: int = 96,
    max_length: int = 292,
) -> Encoded:
    """Build one model input for ``target`` under ``condition``."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    if cls_id is None or sep_id is None or pad_id is None:
        raise ValueError("tokenizer needs cls_token_id, sep_token_id and pad_token_id")

    target_ids = _encode_text(tokenizer, target.text, max_tokens)
    ids = [cls_id, *target_ids, sep_id]
    token_types = [0] * len(ids)

    for _, _, context_text in target.context(condition):
        context_ids = _encode_text(tokenizer, context_text, max_tokens)
        ids.extend([*context_ids, sep_id])
        token_types.extend([1] * (len(context_ids) + 1))

    if len(ids) > max_length:
        raise ValueError(
            f"{target.turn_id}: encoded length {len(ids)} exceeds max_length {max_length}; "
            "check model.max_tokens_per_text and model.max_length"
        )
    return Encoded(
        input_ids=tuple(ids),
        token_type_ids=tuple(token_types),
        attention_mask=tuple([1] * len(ids)),
    )


def encode_all(
    targets: Sequence[Target],
    condition: str,
    tokenizer: Any,
    max_tokens: int = 96,
    max_length: int = 292,
) -> list[Encoded]:
    return [encode_target(t, condition, tokenizer, max_tokens, max_length) for t in targets]


def max_possible_length(max_tokens: int = 96, condition: str = "both") -> int:
    """Number of ids for the longest input a condition can produce."""
    contexts = {"current": 0, "same": 1, "other": 1, "both": 2}[condition]
    return max_tokens * (1 + contexts) + 2 + contexts
