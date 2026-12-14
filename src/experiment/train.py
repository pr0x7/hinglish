"""Train and evaluate one context condition for each requested seed."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import data_dir, get
from .data import sha256_file, LABEL_TO_ID, LABELS, Target, load_targets_csv
from .features import Encoded, encode_target
from .model import build_model, load_tokenizer, peak_memory_mb, reset_peak_memory, select_device
from .prepare import _versions, run_prepare

PREDICTION_COLUMNS = [
    "split",
    "dialogue_id",
    "turn_id",
    "condition",
    "seed",
    "gold",
    "predicted",
    "same_id",
    "same_lag",
    "other_id",
    "other_lag",
]



@dataclass
class Item:
    encoded: Encoded
    label: int
    meta: dict[str, Any]


class TargetDataset(Dataset):
    def __init__(self, items: Sequence[Item], pad_token_id: int) -> None:
        self.items = list(items)
        self.pad_token_id = pad_token_id

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Item:
        return self.items[index]


def collate(items: Sequence[Item], pad_token_id: int) -> dict[str, torch.Tensor]:
    width = max(item.encoded.length for item in items)
    input_ids = torch.full((len(items), width), pad_token_id, dtype=torch.long)
    token_types = torch.zeros((len(items), width), dtype=torch.long)
    attention = torch.zeros((len(items), width), dtype=torch.long)
    for row, item in enumerate(items):
        length = item.encoded.length
        input_ids[row, :length] = torch.tensor(item.encoded.input_ids, dtype=torch.long)
        token_types[row, :length] = torch.tensor(item.encoded.token_type_ids, dtype=torch.long)
        attention[row, :length] = 1
    return {
        "input_ids": input_ids,
        "token_type_ids": token_types,
        "attention_mask": attention,
        "labels": torch.tensor([item.label for item in items], dtype=torch.long),
    }


def bucket_batches(
    lengths: Sequence[int],
    batch_size: int,
    rng: random.Random,
    mega_batches: int = 20,
) -> list[list[int]]:
    """Shuffle, sort each mega-batch by length, then shuffle batch order."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    chunk_size = max(batch_size, batch_size * mega_batches)
    batches: list[list[int]] = []
    for start in range(0, len(order), chunk_size):
        chunk = sorted(order[start : start + chunk_size], key=lambda index: lengths[index])
        batches.extend(chunk[pos : pos + batch_size] for pos in range(0, len(chunk), batch_size))
    rng.shuffle(batches)
    return batches


def build_items(
    targets: Sequence[Target],
    condition: str,
    tokenizer: Any,
    max_tokens: int,
    max_length: int,
) -> list[Item]:
    items: list[Item] = []
    for target in targets:
        encoded = encode_target(target, condition, tokenizer, max_tokens, max_length)
        items.append(
            Item(
                encoded=encoded,
                label=LABEL_TO_ID[target.gold],
                meta={
                    "split": target.split,
                    "dialogue_id": target.dialogue_id,
                    "turn_id": target.turn_id,
                    "gold": target.gold,
                    "same_id": target.same_id,
                    "same_lag": target.same_lag,
                    "other_id": target.other_id,
                    "other_lag": target.other_lag,
                },
            )
        )
    return items


def subset_whole_dialogues(targets: Sequence[Target], count: int) -> list[Target]:
    keep: list[str] = []
    for target in targets:
        if target.dialogue_id not in keep:
            if len(keep) >= count:
                continue
            keep.append(target.dialogue_id)
    selected = set(keep)
    return [target for target in targets if target.dialogue_id in selected]



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1(gold: Sequence[int], predicted: Sequence[int], n_labels: int) -> float:
    from sklearn.metrics import f1_score

    return float(
        f1_score(gold, predicted, labels=list(range(n_labels)), average="macro", zero_division=0)
    )


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    items: Sequence[Item],
    device: torch.device,
    batch_size: int = 64,
    pad_token_id: int = 0,
) -> list[int]:
    model.eval()
    order = sorted(range(len(items)), key=lambda index: items[index].encoded.length)
    predictions: list[int] = [0] * len(items)
    for start in range(0, len(order), batch_size):
        batch_index = order[start : start + batch_size]
        batch = collate([items[index] for index in batch_index], pad_token_id=pad_token_id)
        logits = model(
            input_ids=batch["input_ids"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        predicted = logits.argmax(dim=-1).tolist()
        for index, value in zip(batch_index, predicted):
            predictions[index] = int(value)
    return predictions


def _load_targets(config: Mapping[str, Any], verbose: bool) -> list[Target]:
    path = data_dir(config, "processed_dir") / "targets.csv"
    if not path.exists():
        if verbose:
            print(f"[data] {path} missing, running prepare")
        run_prepare(config, quiet=not verbose)
    return load_targets_csv(path)


def _run_dir(config: Mapping[str, Any], condition: str, seed: int, pilot: bool = False) -> Path:
    root = Path(str(get(config, "training.output_dir", "results/runs")))
    if not root.is_absolute():
        root = Path(str(get(config, "_root", "."))) / root
    if pilot:
        root = root / "pilot"
    return root / f"{condition}_s{seed}"


def atomic_save(value, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    condition: str,
    seed: int,
    best_f1: float,
    best_epoch: int,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "condition": condition,
        "seed": seed,
        "best_f1": best_f1,
        "best_epoch": best_epoch,
        "history": history,
    }


def train_condition(
    config: Mapping[str, Any],
    condition: str,
    seed: int,
    *,
    pilot: bool = False,
    resume: bool = False,
    device: torch.device | str | None = None,
    tokenizer: Any = None,
    model: torch.nn.Module | None = None,
    targets: Sequence[Target] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    started = time.time()
    labels = list(get(config, "labels", list(LABELS)))
    n_labels = len(labels)
    max_tokens = int(get(config, "model.max_tokens_per_text", 96))
    max_length = int(get(config, "model.max_length", 292))
    epochs = int(get(config, "training.epochs", 5))
    batch_size = int(get(config, "training.batch_size", 16))
    grad_accum = max(1, int(get(config, "training.grad_accum", 1)))
    effective_batch = batch_size * grad_accum
    eval_batch_size = int(get(config, "training.eval_batch_size", 32))
    configured_batch = int(get(config, "training.effective_batch_size", 16))
    if effective_batch != configured_batch and verbose:
        print(
            f"[config] effective batch {effective_batch} != {configured_batch} in the configuration; "
            "results will not be comparable across conditions if this differs",
        )
    lr = float(get(config, "training.learning_rate", 2e-5))
    weight_decay = float(get(config, "training.weight_decay", 0.01))
    warmup_ratio = float(get(config, "training.warmup_ratio", 0.1))
    max_grad_norm = float(get(config, "training.max_grad_norm", 1.0))
    patience = int(get(config, "training.patience", 0))
    log_every = max(1, int(get(config, "training.log_every", 50)))
    save_optimizer = bool(get(config, "training.save_optimizer", True))
    smoke_batches = int(get(config, "training.smoke_batches", 4))
    smoke_dialogues = int(get(config, "training.smoke_dialogues", 3))

    if pilot:
        epochs = 1

    resolved = device if isinstance(device, torch.device) else select_device(str(device or get(config, "training.device", "auto")), verbose=verbose)
    set_seed(seed)

    if targets is None:
        targets = _load_targets(config, verbose)
    train_targets = [t for t in targets if t.split == "train"]
    val_targets = [t for t in targets if t.split == "val"]
    test_targets = [t for t in targets if t.split == "test"]
    if pilot:
        train_targets = subset_whole_dialogues(train_targets, smoke_dialogues)
        val_targets = subset_whole_dialogues(val_targets, max(1, smoke_dialogues // 2))
        test_targets = subset_whole_dialogues(test_targets, max(1, smoke_dialogues // 2))
    if not train_targets:
        raise ValueError("no training targets")

    if labels != list(LABELS):
        raise ValueError("use the fixed eight-class label mapping")
    run_dir = _run_dir(config, condition, seed, pilot=pilot)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    predictions_path = run_dir / "predictions.csv"
    summary_path = run_dir / "run.json"
    settings = dict(config["training"])
    for key in ("output_dir", "device", "seeds", "log_every", "keep_last"):
        settings.pop(key, None)
    data_digest = hashlib.sha256()
    for target in targets:
        data_digest.update(json.dumps(vars(target), sort_keys=True).encode())
    specification = dict(format_version=2, seed=seed, condition=condition, pilot=pilot,
                         model=config["model"], training=settings, labels=labels,
                         targets_sha256=data_digest.hexdigest())
    if resume and summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved.get("specification") != specification:
            raise ValueError(f"{run_dir}: incompatible completed run; use a separate output directory")
        if (best_path.is_file() and predictions_path.is_file()
                and sha256_file(predictions_path) == saved.get("predictions_sha256")):
            if verbose:
                print(f"[skip] verified {condition} seed {seed}")
            return saved
        if not last_path.exists():
            raise ValueError(f"{run_dir}: incomplete artifacts, rerun without --resume")
    if not resume:
        summary_path.unlink(missing_ok=True)

    if tokenizer is None:
        tokenizer = load_tokenizer(config)
    pad_id = tokenizer.pad_token_id
    if model is None:
        model = build_model(config, n_labels, tokenizer)
    model.to(resolved)
    model.config.pad_token_id = pad_id

    train_items = build_items(train_targets, condition, tokenizer, max_tokens, max_length)
    val_items = build_items(val_targets, condition, tokenizer, max_tokens, max_length)
    test_items = build_items(test_targets, condition, tokenizer, max_tokens, max_length)

    lengths = [item.encoded.length for item in train_items]
    # Shared bucketing key preserves minibatch membership across all conditions.
    bucket_lengths = [sum(min(max_tokens, len(text.split())) for text in
                          (t.text, t.same_text, t.other_text)) for t in train_targets]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    steps_per_epoch = len(bucket_batches(bucket_lengths, batch_size, random.Random(seed)))
    if pilot:
        steps_per_epoch = min(steps_per_epoch, smoke_batches)
    optimizer_steps_per_epoch = max(1, math.ceil(steps_per_epoch / grad_accum))
    total_steps = max(1, optimizer_steps_per_epoch * epochs)
    warmup_steps = int(math.ceil(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        span = max(1, total_steps - warmup_steps)
        return max(0.0, (total_steps - step) / span)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = -1
    if resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state.get("specification") != specification:
            raise ValueError(f"{last_path}: incompatible checkpoint; use a separate output directory")
        if state.get("optimizer") is None:
            raise ValueError("checkpoint lacks optimizer state; restart without --resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_f1 = state["best_f1"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        del state
        if verbose:
            print(f"[resume] {condition} seed {seed}: continuing at epoch {start_epoch + 1}")

    train_seconds = 0.0
    examples_seen = 0
    tokens_seen = 0
    reset_peak_memory(resolved)

    for epoch in range(start_epoch, epochs):
        if patience and history and (epoch - 1 - best_epoch) >= patience:
            break
        set_seed(seed * 1000 + epoch)
        rng = random.Random(seed * 1000 + epoch)
        batches = bucket_batches(bucket_lengths, batch_size, rng)
        if pilot:
            batches = batches[:steps_per_epoch]

        model.train()
        epoch_started = time.time()
        running_loss: torch.Tensor | None = None
        micro_steps = 0
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps = 0
        for step, batch_index in enumerate(batches):
            batch_items = [train_items[index] for index in batch_index]
            batch = collate(batch_items, pad_id)
            outputs = model(
                input_ids=batch["input_ids"].to(resolved),
                token_type_ids=batch["token_type_ids"].to(resolved),
                attention_mask=batch["attention_mask"].to(resolved),
                labels=batch["labels"].to(resolved),
            )
            if step % grad_accum == 0:
                group_size = sum(len(indices) for indices in batches[step:step + grad_accum])
            (outputs.loss * (len(batch_items) / group_size)).backward()

            loss_tensor = outputs.loss.detach()
            running_loss = loss_tensor if running_loss is None else running_loss + loss_tensor
            micro_steps += 1
            examples_seen += len(batch_items)
            tokens_seen += int(batch["attention_mask"].sum())

            last_step = step + 1 == len(batches)
            if (step + 1) % grad_accum == 0 or last_step:
                loss_value = float(loss_tensor)
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        f"{condition} seed {seed} epoch {epoch}: non-finite loss {loss_value}"
                    )
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if verbose and optimizer_steps % log_every == 0:
                    print(
                        f"  [{condition} s{seed}] epoch {epoch + 1} "
                        f"step {optimizer_steps}/{optimizer_steps_per_epoch} "
                        f"loss {loss_value:.4f}"
                    )

        epoch_seconds = time.time() - epoch_started
        train_seconds += epoch_seconds
        train_loss = float(running_loss) / max(1, micro_steps) if running_loss is not None else None

        val_predictions = predict(
            model, val_items, resolved, batch_size=eval_batch_size, pad_token_id=pad_id
        )
        val_gold = [item.label for item in val_items]
        val_f1 = macro_f1(val_gold, val_predictions, n_labels)
        val_accuracy = float(np.mean(np.array(val_predictions) == np.array(val_gold)))

        improved = val_f1 > best_f1
        if improved:
            best_f1 = val_f1
            best_epoch = epoch

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_f1,
                "val_accuracy": val_accuracy,
                "seconds": round(epoch_seconds, 2),
                "best": improved,
            }
        )

        state = _checkpoint(
            model,
            optimizer if save_optimizer else None,
            scheduler if save_optimizer else None,
            epoch,
            condition,
            seed,
            best_f1,
            best_epoch,
            history,
        )
        state["specification"] = specification
        if improved:
            atomic_save({"model": state["model"], "epoch": epoch}, best_path)
        atomic_save(state, last_path)
        if verbose:
            print(
                f"[{condition} s{seed}] epoch {epoch + 1}/{epochs} "
                f"loss {train_loss:.4f} val macro-F1 {val_f1:.4f}"
                f"{' *' if improved else ''}"
            )

    # predictions from the reloaded best checkpoint (exercises the reload path)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(resolved)

    rows: list[dict[str, Any]] = []
    for split, items in (("val", val_items), ("test", test_items)):
        predicted = predict(
            model, items, resolved, batch_size=eval_batch_size, pad_token_id=pad_id
        )
        for item, label_id in zip(items, predicted):
            meta = item.meta
            rows.append(
                {
                    "split": split,
                    "dialogue_id": meta["dialogue_id"],
                    "turn_id": meta["turn_id"],
                    "condition": condition,
                    "seed": seed,
                    "gold": meta["gold"],
                    "predicted": labels[label_id],
                    "same_id": meta["same_id"],
                    "same_lag": meta["same_lag"],
                    "other_id": meta["other_id"],
                    "other_lag": meta["other_lag"],
                }
            )

    expected_ids = [item.meta["turn_id"] for item in [*val_items, *test_items]]
    if [row["turn_id"] for row in rows] != expected_ids:
        raise ValueError(f"{condition} seed {seed}: prediction ids do not match the target table")

    predictions_tmp = predictions_path.with_suffix(".tmp")
    with open(predictions_tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    predictions_tmp.replace(predictions_path)

    test_gold = [item.label for item in test_items]
    test_predicted = [LABEL_TO_ID[row["predicted"]] for row in rows if row["split"] == "test"]
    test_f1 = macro_f1(test_gold, test_predicted, n_labels)

    elapsed = time.time() - started
    summary = {
        "condition": condition,
        "seed": seed,
        "pilot": pilot,
        "device": resolved.type,
        "epochs": len(history),
        "specification": specification,
        "predictions_sha256": sha256_file(predictions_path),
        "steps_per_epoch": steps_per_epoch,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "micro_batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": effective_batch,
        "eval_batch_size": eval_batch_size,
        "learning_rate": lr,
        "max_tokens_per_text": max_tokens,
        "max_length": max_length,
        "sizes": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "mean_train_length": round(float(np.mean(lengths)), 1),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_f1, 6),
        "test_macro_f1_at_best_val": round(test_f1, 6),
        "history": history,
        "train_seconds": round(train_seconds, 2),
        "wall_seconds": round(elapsed, 2),
        "examples_per_second": round(examples_seen / train_seconds, 1) if train_seconds else None,
        "tokens_per_second": round(tokens_seen / train_seconds, 0) if train_seconds else None,
        "peak_memory_mb": peak_memory_mb(resolved),
        "paths": {
            "run_dir": str(run_dir),
            "best": str(best_path),
            "last": str(last_path) if get(config, "training.keep_last", False) else None,
            "predictions": str(predictions_path),
        },
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": _versions(),
    }
    with open(summary_path.with_suffix(".tmp"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    summary_path.with_suffix(".tmp").replace(summary_path)
    if not get(config, "training.keep_last", False):
        last_path.unlink(missing_ok=True)
    if verbose:
        print(
            f"[{condition} s{seed}] done: best epoch {best_epoch + 1}, "
            f"val macro-F1 {best_f1:.4f}, test {test_f1:.4f}, {elapsed:.0f}s"
        )
    return summary


def run_training(
    config: Mapping[str, Any],
    conditions: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    *,
    pilot: bool = False,
    resume: bool = False,
    device: str | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    conditions = list(conditions or get(config, "conditions", ["current", "same", "other", "both"]))
    seeds = list(seeds or get(config, "training.seeds", [13, 42, 87]))
    if pilot:
        seeds = seeds[:1]

    targets = _load_targets(config, verbose)
    summaries: list[dict[str, Any]] = []
    for condition in conditions:
        for seed in seeds:
            try:
                summaries.append(
                    train_condition(
                        config,
                        condition,
                        seed,
                        pilot=pilot,
                        resume=resume,
                        device=device,
                        targets=targets,
                        verbose=verbose,
                    )
                )
            except torch.OutOfMemoryError as error:
                raise RuntimeError(
                    f"out of memory on {condition} seed {seed}. "
                    "Retry with a smaller micro-batch, keeping the effective batch at 16: "
                    "--set training.batch_size=4 --set training.grad_accum=4 "
                    "(or 8 and 2 if that fits)."
                ) from error
    return summaries
