"""Small, offline fixtures: a character-level BERT tokenizer and a tiny BERT."""

from __future__ import annotations

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from experiment.data import Target

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [
    chr(code) for code in range(ord("a"), ord("z") + 1)
] + [str(digit) for digit in range(10)]


def make_tokenizer(tmp_path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    return BertTokenizer(str(vocab_file), do_lower_case=True)


def make_model(num_labels: int = 8) -> BertForSequenceClassification:
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
        type_vocab_size=2,
        num_labels=num_labels,
    )
    return BertForSequenceClassification(config)


def make_target(
    *,
    split: str = "train",
    record_index: int = 0,
    turn_index: int = 2,
    speaker: str = "maya",
    gold: str = "neutral",
    text: str = "maya kya kar rahi ho",
    same_index: int = 0,
    other_index: int = 1,
    same_text: str = "kya hua maya",
    other_text: str = "kuch nahin hua",
) -> Target:
    prefix = f"{split}/d{record_index:04d}"
    return Target(
        split=split,
        dialogue_id=prefix,
        turn_id=f"{prefix}/t{turn_index:04d}",
        record_index=record_index,
        turn_index=turn_index,
        n_turns=6,
        episode="ep.wmv",
        speaker=speaker,
        text=text,
        gold=gold,
        same_id=f"{prefix}/t{same_index:04d}",
        same_index=same_index,
        same_lag=turn_index - same_index,
        same_speaker=speaker,
        same_text=same_text,
        same_gold="joy",
        other_id=f"{prefix}/t{other_index:04d}",
        other_index=other_index,
        other_lag=turn_index - other_index,
        other_speaker="rosesh",
        other_text=other_text,
        other_gold="anger",
    )


def make_targets() -> list[Target]:
    labels = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    targets: list[Target] = []
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        for index in range(count):
            targets.append(
                make_target(
                    split=split,
                    record_index=index // 2,
                    turn_index=2 + index % 3,
                    gold=labels[index % len(labels)],
                    text=f"line {index} by speaker",
                )
            )
    return targets
