"""The training loop: batching, artefacts, resumability, reload path."""

from __future__ import annotations

import csv
import json
import math
import random

import pytest
import torch

from experiment.config import DEFAULT_CONFIG, load_config
from experiment.train import (
    PREDICTION_COLUMNS,
    bucket_batches,
    build_items,
    collate,
    predict,
    train_condition,
)
from helpers import make_target, make_targets


def base_config(tmp_path, **training):
    config = load_config(DEFAULT_CONFIG)
    config["data"]["processed_dir"] = str(tmp_path / "processed")
    config["training"].update(
        {
            "output_dir": str(tmp_path / "runs"),
            "epochs": 2,
            "batch_size": 4,
            "seeds": [13],
            "save_optimizer": True,
            "keep_last": True,
        }
    )
    config["training"].update(training)
    return config


def test_bucket_batches_covers_every_example_once():
    lengths = [5, 100, 7, 42, 9, 11, 60, 3, 88, 21, 14, 6]
    batches = bucket_batches(lengths, batch_size=4, rng=random.Random(0))
    flat = [index for batch in batches for index in batch]
    assert sorted(flat) == list(range(len(lengths)))
    assert len(set(flat)) == len(flat)
    assert all(len(batch) <= 4 for batch in batches)


def test_bucket_batches_keeps_padding_low_by_sorting_within_a_mega_batch():
    lengths = list(range(100))
    batches = bucket_batches(lengths, batch_size=10, rng=random.Random(1), mega_batches=5)
    spread = [max(lengths[i] for i in batch) - min(lengths[i] for i in batch) for batch in batches]
    assert max(spread) <= 50


def test_collate_pads_to_the_longest_item_in_the_batch(tiny_tokenizer):
    targets = [make_target(record_index=0, text="maya"), make_target(record_index=1, text="maya " * 40)]
    items = build_items(targets, "current", tiny_tokenizer, 96, 292)
    batch = collate(items, tiny_tokenizer.pad_token_id)
    width = max(item.encoded.length for item in items)
    assert batch["input_ids"].shape == (2, width)
    assert batch["attention_mask"][0].sum() == items[0].encoded.length
    assert batch["attention_mask"][0, items[0].encoded.length :].sum() == 0


def test_training_run_writes_predictions_and_metrics(tmp_path, tiny_tokenizer):
    from helpers import make_model

    config = base_config(tmp_path)
    targets = make_targets()
    summary = train_condition(
        config,
        "both",
        13,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=targets,
        verbose=True,
    )

    run_dir = tmp_path / "runs" / "both_s13"
    for name in ("run.json", "best.pt", "last.pt", "predictions.csv"):
        assert (run_dir / name).exists(), name

    stored = json.loads((run_dir / "run.json").read_text())
    assert stored["condition"] == "both"
    assert stored["device"] == "cpu"
    assert stored["epochs"] == 2
    assert len(stored["history"]) == 2
    assert all(loss is not None for loss in (row["train_loss"] for row in stored["history"]))
    assert stored["sizes"]["train"] == 8
    assert 0.0 <= stored["best_val_macro_f1"] <= 1.0

    with open(run_dir / "predictions.csv", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PREDICTION_COLUMNS
        rows = list(reader)
    assert [row["split"] for row in rows] == ["val"] * 4 + ["test"] * 4
    assert [row["turn_id"] for row in rows] == [
        target.turn_id for target in targets if target.split in ("val", "test")
    ]
    assert all(row["condition"] == "both" and row["seed"] == "13" for row in rows)
    assert {row["predicted"] for row in rows} <= {
        "anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"
    }


def test_predictions_are_reproducible_from_the_saved_checkpoint(tmp_path, tiny_tokenizer):
    from helpers import make_model

    config = base_config(tmp_path)
    targets = make_targets()
    train_condition(
        config,
        "same",
        13,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=targets,
        verbose=False,
    )

    run_dir = tmp_path / "runs" / "same_s13"
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = make_model()
    model.load_state_dict(state["model"])

    val_items = build_items(
        [target for target in targets if target.split == "val"], "same", tiny_tokenizer, 96, 292
    )
    first = predict(model, val_items, torch.device("cpu"), pad_token_id=tiny_tokenizer.pad_token_id)
    second = predict(model, val_items, torch.device("cpu"), pad_token_id=tiny_tokenizer.pad_token_id)
    assert first == second


def test_resume_continues_from_the_last_epoch(tmp_path, tiny_tokenizer):
    from helpers import make_model

    targets = make_targets()
    config = base_config(tmp_path, epochs=2)
    from experiment import train
    original = train.atomic_save

    def interrupt(value, path):
        if path.name == "last.pt" and value["epoch"] == 1:
            raise KeyboardInterrupt
        original(value, path)

    from unittest.mock import patch
    with patch.object(train, "atomic_save", interrupt), pytest.raises(KeyboardInterrupt):
        train_condition(config, "current", 13, device="cpu", tokenizer=tiny_tokenizer,
                        model=make_model(), targets=targets)
    first = torch.load(tmp_path / "runs/current_s13/last.pt", weights_only=False)
    resumed = train_condition(
        config,
        "current",
        13,
        resume=True,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=targets,
        verbose=False,
    )
    assert resumed["epochs"] == 2
    assert len(resumed["history"]) == 2
    assert resumed["history"][0] == first["history"][0]
    assert resumed["history"][1]["epoch"] == 1


def test_gradient_accumulation_keeps_the_effective_batch(tmp_path, tiny_tokenizer):
    from helpers import make_model

    config = base_config(tmp_path, batch_size=2, grad_accum=4, epochs=1)
    summary = train_condition(
        config,
        "current",
        13,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=make_targets(),
        verbose=False,
    )
    assert summary["micro_batch_size"] == 2
    assert summary["grad_accum"] == 4
    assert summary["effective_batch_size"] == 8
    assert summary["steps_per_epoch"] == 4  # 8 training items / micro-batch 2
    assert summary["optimizer_steps_per_epoch"] == 1  # 4 micro-batches / accumulation 4
    assert math.isfinite(summary["history"][0]["train_loss"])


def test_early_stopping_honours_patience(tmp_path, tiny_tokenizer, monkeypatch):
    from helpers import make_model
    from experiment import train as train_module

    monkeypatch.setattr(train_module, "macro_f1", lambda gold, predicted, n_labels: 0.5)
    config = base_config(tmp_path, epochs=5, patience=1)
    summary = train_condition(
        config,
        "same",
        13,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=make_targets(),
        verbose=False,
    )
    # epoch 1 sets the best score, epoch 2 does not improve -> stop
    assert len(summary["history"]) == 2
    assert summary["epochs"] == 2


def test_pilot_limits_dialogues_and_steps(tmp_path, tiny_tokenizer):
    from helpers import make_model

    targets = [make_target(split=split, record_index=i // 2, turn_index=2) for split in ("train", "val", "test") for i in range(6)]
    config = base_config(tmp_path, epochs=5, smoke_dialogues=1, smoke_batches=2)
    summary = train_condition(
        config,
        "other",
        13,
        pilot=True,
        device="cpu",
        tokenizer=tiny_tokenizer,
        model=make_model(),
        targets=targets,
        verbose=False,
    )
    assert summary["pilot"] is True
    assert summary["epochs"] == 1
    assert summary["sizes"]["train"] == 2
    assert summary["steps_per_epoch"] == 1


def test_completed_run_validated_before_skip(tmp_path, tiny_tokenizer):
    from helpers import make_model
    cfg = base_config(tmp_path, epochs=1, keep_last=False)
    kwargs = dict(device="cpu", tokenizer=tiny_tokenizer, model=make_model(), targets=make_targets())
    summary = train_condition(cfg, "both", 13, **kwargs)
    assert not (tmp_path / "runs/both_s13/last.pt").exists()
    assert train_condition(cfg, "both", 13, resume=True, **kwargs) == summary
    cfg["training"]["epochs"] = 5
    with pytest.raises(ValueError, match="incompatible completed run"):
        train_condition(cfg, "both", 13, resume=True, **kwargs)
