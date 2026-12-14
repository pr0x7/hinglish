"""Tune a class-prior adjustment on validation macro-F1 and evaluate it on test."""

from __future__ import annotations

import io
import json
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .config import data_dir, get
from .data import LABELS, Target, load_targets_csv
from .features import encode_target
from .model import load_tokenizer, peak_memory_mb, select_device
from .train import collate, macro_f1, Item

DEFAULT_CHECKPOINTS = {"current": 87, "same": 42, "other": 87}
PREDICTION_COLUMNS = ["turn_id", "dialogue_id", "split", "condition", "seed", "gold", "predicted"]


@dataclass(frozen=True)
class ClassPrior:
    counts: tuple[int, ...]
    prior: tuple[float, ...]


def class_prior(labels: Iterable[str], n_labels: int = 8) -> ClassPrior:
    """Counts and normalised prior over the fixed label order."""
    counts = [0] * n_labels
    index = {label: i for i, label in enumerate(LABELS)}
    for label in labels:
        counts[index[label]] += 1
    total = sum(counts)
    if total == 0:
        raise ValueError("empty label collection")
    return ClassPrior(tuple(counts), tuple(count / total for count in counts))


def adjust(logits: np.ndarray, prior: Sequence[float], tau: float) -> np.ndarray:
    """adjusted_logit[c] = logit[c] - tau * log(prior[c])."""
    prior_array = np.asarray(prior, dtype=float)
    if logits.shape[-1] != len(prior_array):
        raise ValueError(f"logits have {logits.shape[-1]} classes, prior has {len(prior_array)}")
    if np.any(prior_array <= 0):
        raise ValueError("prior entries must be positive")
    offsets = tau * np.log(prior_array)
    return logits - offsets


def mean_scores(rows: Sequence[Mapping[str, Any]]) -> dict[float, float]:
    """Mean validation macro-F1 per tau across checkpoints."""
    by_tau: dict[float, list[float]] = {}
    for row in rows:
        by_tau.setdefault(float(row["tau"]), []).append(float(row["val_macro_f1"]))
    return {tau: float(np.mean(values)) for tau, values in by_tau.items()}


def select_tau(rows: Sequence[Mapping[str, Any]]) -> float:
    """Highest mean validation macro-F1; ties go to the smaller tau."""
    scores = mean_scores(rows)
    best = max(scores.values())
    return min(tau for tau, score in scores.items() if np.isclose(score, best))


def transition_counts(before: Sequence[int], after: Sequence[int], gold: Sequence[int]) -> dict[str, int]:
    before = np.asarray(before)
    after = np.asarray(after)
    gold = np.asarray(gold)
    right_before = before == gold
    right_after = after == gold
    return {
        "correct_before": int(right_before.sum()),
        "correct_after": int(right_after.sum()),
        "corrected": int((~right_before & right_after).sum()),
        "introduced": int((right_before & ~right_after).sum()),
        "still_wrong": int((~right_before & ~right_after).sum()),
    }



def _logits_for(
    model: torch.nn.Module,
    targets: Sequence[Target],
    condition: str,
    tokenizer: Any,
    device: torch.device,
    max_tokens: int,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Forward pass only, same input construction as training."""
    items = []
    for target in targets:
        encoded = encode_target(target, condition, tokenizer, max_tokens, max_length)
        items.append(Item(encoded=encoded, label=0, meta={}))
    order = sorted(range(len(items)), key=lambda i: items[i].encoded.length)
    out = np.zeros((len(items), len(LABELS)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            batch = collate([items[i] for i in index], tokenizer.pad_token_id)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            out[index] = logits.detach().float().cpu().numpy()
    return out


def _load_model(config: Mapping[str, Any], state_path: Path) -> Any:
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"]["checkpoint"],
        revision=config["model"].get("revision") or None,
        num_labels=len(LABELS),
    )
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model


def _archived_predictions(zip_path: Path) -> dict[tuple[str, int, str], dict[str, str]]:
    """turn_id -> predicted label, per (condition, seed, split)."""
    frames: dict[tuple[str, int, str], dict[str, str]] = {}
    with zipfile.ZipFile(zip_path) as handle:
        for name in handle.namelist():
            condition, seed = name.split("/")[0].rsplit("_s", 1)
            frame = pd.read_csv(io.BytesIO(handle.read(name)), keep_default_na=False)
            for split in ("val", "test"):
                part = frame.query("split == @split")
                frames[(condition, int(seed), split)] = dict(zip(part.turn_id, part.predicted))
    return frames


def _metrics(labels: Sequence[int], predicted: np.ndarray, n_labels: int = 8) -> dict[str, Any]:
    from sklearn.metrics import precision_recall_fscore_support

    labels = np.asarray(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=list(range(n_labels)), zero_division=0
    )
    return {
        "macro_f1": 100 * float(f1.mean()),
        "accuracy": 100 * float((predicted == labels).mean()),
        "neutral_predictions": int((predicted == LABELS.index("neutral")).sum()),
        "per_class": [
            {
                "label": LABELS[i],
                "precision": 100 * float(precision[i]),
                "recall": 100 * float(recall[i]),
                "f1": 100 * float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(n_labels)
        ],
    }



def run_adjustment(
    config: Mapping[str, Any],
    models_dir: Path | None = None,
    out_dir: Path | None = None,
    device: str | None = None,
    checkpoints: Mapping[str, int] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    started = time.time()
    root = Path(str(get(config, "_root", ".")))
    use_grid_weights = models_dir is None
    models_dir = models_dir or root / str(get(config, "adjustment.models_dir", "results/models"))
    out_dir = out_dir or root / str(get(config, "adjustment.output_dir", "results/logit_adjustment"))
    checkpoints = dict(checkpoints or get(config, "adjustment.checkpoints", DEFAULT_CHECKPOINTS))
    tau_grid = [float(value) for value in get(config, "adjustment.tau_grid", [0, 0.25, 0.5, 0.75, 1.0])]
    max_tokens = int(get(config, "model.max_tokens_per_text", 96))
    max_length = int(get(config, "model.max_length", 292))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logits").mkdir(exist_ok=True)

    targets = load_targets_csv(data_dir(config, "processed_dir") / "targets.csv")
    train_targets = [t for t in targets if t.split == "train"]
    by_split = {
        split: [t for t in targets if t.split == split] for split in ("val", "test")
    }
    prior = class_prior([t.gold for t in train_targets], len(LABELS))

    resolved = device or get(config, "adjustment.device", "auto")
    device_obj = select_device(str(resolved), verbose=verbose)
    tokenizer = load_tokenizer(config)

    protocol = _protocol_text(config, checkpoints, tau_grid, prior, len(train_targets))
    (out_dir / "protocol.md").write_text(protocol, encoding="utf-8")

    archived = _archived_predictions(root / "hinglish-predictions.zip")
    logits: dict[tuple[str, str], np.ndarray] = {}
    verification: list[dict[str, Any]] = []

    for condition, seed in checkpoints.items():
        state_path = models_dir / f"{condition}_s{seed}.pt"
        if use_grid_weights and not state_path.exists():
            runs = root / str(get(config, "training.output_dir", "results/runs"))
            state_path = runs / f"{condition}_s{seed}" / "best.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"missing checkpoint {state_path}")
        if verbose:
            print(f"[{condition} s{seed}] loading {state_path.name}")
        model = _load_model(config, state_path)
        model.to(device_obj)
        for split, split_targets in by_split.items():
            values = _logits_for(model, split_targets, condition, tokenizer, device_obj, max_tokens, max_length)
            logits[(condition, split)] = values
            gold = np.array([LABELS.index(t.gold) for t in split_targets])
            frame = pd.DataFrame(values, columns=[f"logit_{label}" for label in LABELS])
            frame.insert(0, "gold", [t.gold for t in split_targets])
            frame.insert(0, "seed", seed)
            frame.insert(0, "condition", condition)
            frame.insert(0, "split", split)
            frame.insert(0, "dialogue_id", [t.dialogue_id for t in split_targets])
            frame.insert(0, "turn_id", [t.turn_id for t in split_targets])
            frame.to_csv(out_dir / "logits" / f"{condition}_s{seed}_{split}.csv", index=False)

            predicted = values.argmax(axis=1)
            expected = archived[(condition, seed, split)]
            matches = sum(
                LABELS[predicted[i]] == expected.get(t.turn_id)
                for i, t in enumerate(split_targets)
            )
            verification.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "split": split,
                    "turns": len(split_targets),
                    "matches": matches,
                    "match_rate": matches / len(split_targets),
                    "device": device_obj.type,
                }
            )
            if verbose:
                print(f"  {split}: {matches}/{len(split_targets)} archived predictions reproduced")
            if matches != len(split_targets):
                raise RuntimeError(
                    f"{condition} s{seed} {split}: {len(split_targets) - matches} logits "
                    "disagree with the archived predictions; investigate before adjusting"
                )
        del model
        if device_obj.type == "mps":
            torch.mps.empty_cache()

    pd.DataFrame(verification).to_csv(out_dir / "verification.csv", index=False)

    # ------------------------------------------------------------ sweep (val)
    sweep_rows: list[dict[str, Any]] = []
    for tau in tau_grid:
        for condition, seed in checkpoints.items():
            values = logits[(condition, "val")]
            gold = [LABELS.index(t.gold) for t in by_split["val"]]
            predicted = adjust(values, prior.prior, tau).argmax(axis=1)
            sweep_rows.append(
                {
                    "tau": tau,
                    "condition": condition,
                    "seed": seed,
                    "val_macro_f1": 100 * macro_f1(gold, predicted, len(LABELS)),
                    "val_accuracy": float(np.mean(np.asarray(predicted) == np.asarray(gold))),
                }
            )
    sweep = pd.DataFrame(sweep_rows)
    means = mean_scores(sweep_rows)
    sweep["tau_mean"] = sweep.tau.map(means)
    sweep.to_csv(out_dir / "validation_sweep.csv", index=False)
    selected = select_tau(sweep_rows)

    # ------------------------------------------------------------- test table
    test_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for condition, seed in checkpoints.items():
        values = logits[(condition, "test")]
        gold = [LABELS.index(t.gold) for t in by_split["test"]]
        before = values.argmax(axis=1)
        after = adjust(values, prior.prior, selected).argmax(axis=1)
        for name, predicted in (("unadjusted", before), ("adjusted", after)):
            metrics = _metrics(gold, predicted)
            test_rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "variant": name,
                    "tau": 0.0 if name == "unadjusted" else selected,
                    "macro_f1": round(metrics["macro_f1"], 3),
                    "accuracy": round(metrics["accuracy"], 3),
                    "neutral_predictions": metrics["neutral_predictions"],
                }
            )
            for row in metrics["per_class"]:
                per_class_rows.append(
                    {"condition": condition, "seed": seed, "variant": name, **row}
                )
        counts = transition_counts(before, after, gold)
        transition_rows.append({"condition": condition, "seed": seed, **counts})
        for index, target in enumerate(by_split["test"]):
            prediction_rows.append(
                {
                    "turn_id": target.turn_id,
                    "dialogue_id": target.dialogue_id,
                    "condition": condition,
                    "seed": seed,
                    "gold": target.gold,
                    "before": LABELS[before[index]],
                    "after": LABELS[after[index]],
                    "before_correct": bool(before[index] == gold[index]),
                    "after_correct": bool(after[index] == gold[index]),
                }
            )

    test_summary = pd.DataFrame(test_rows)
    test_summary.to_csv(out_dir / "test_summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out_dir / "test_per_class.csv", index=False)
    pd.DataFrame(transition_rows).to_csv(out_dir / "test_transitions.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(out_dir / "test_predictions.csv", index=False)

    before_means = test_summary[test_summary.variant == "unadjusted"].macro_f1.mean()
    after_means = test_summary[test_summary.variant == "adjusted"].macro_f1.mean()
    rankings = {
        "same_minus_other_unadjusted": float(
            test_summary.query("condition == 'same' and variant == 'unadjusted'").macro_f1.iloc[0]
            - test_summary.query("condition == 'other' and variant == 'unadjusted'").macro_f1.iloc[0]
        ),
        "same_minus_other_adjusted": float(
            test_summary.query("condition == 'same' and variant == 'adjusted'").macro_f1.iloc[0]
            - test_summary.query("condition == 'other' and variant == 'adjusted'").macro_f1.iloc[0]
        ),
    }
    selected_payload = {
        "selected_tau": selected,
        "selection_rule": "highest mean validation macro-F1 across the three checkpoints; ties to smaller tau",
        "validation_mean_macro_f1": {str(tau): round(score, 4) for tau, score in means.items()},
        "test_mean_macro_f1": {
            "unadjusted": round(float(before_means), 3),
            "adjusted": round(float(after_means), 3),
        },
        "checkpoints": checkpoints,
        "class_prior": {label: prior.prior[i] for i, label in enumerate(LABELS)},
        "class_counts": {label: prior.counts[i] for i, label in enumerate(LABELS)},
        "rankings": rankings,
        "device": device_obj.type,
        "elapsed_seconds": round(time.time() - started, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "selected_tau.json").write_text(json.dumps(selected_payload, indent=2) + "\n")

    log_lines = [
        "# Run log",
        "",
        f"- started: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- device: {device_obj.type}",
        f"- checkpoints: {checkpoints}",
        f"- tau grid: {tau_grid}",
        f"- selected tau: {selected}",
        f"- validation mean macro-F1 by tau: {selected_payload['validation_mean_macro_f1']}",
        f"- test mean macro-F1: unadjusted {before_means:.3f}, adjusted {after_means:.3f}",
        f"- elapsed: {selected_payload['elapsed_seconds']} s",
        f"- peak memory: {peak_memory_mb(device_obj)}",
        "",
        "Commands:",
        "```",
        "python -m experiment adjust --device cpu",
        "python -m pytest tests/test_logit_adjustment.py -q",
        "```",
    ]
    (out_dir / "run_log.md").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if verbose:
        print(f"selected tau={selected}; test mean {before_means:.2f} -> {after_means:.2f}")
    return selected_payload


def _protocol_text(config, checkpoints, tau_grid, prior, n_train) -> str:
    lines = [
        "# Protocol: inference-time logit adjustment",
        "",
        "Written before the adjustment sweep was run.",
        "",
        "## Checkpoints",
        "",
        "| Condition | Seed | Selection rule |",
        "|---|---:|---|",
    ]
    lines += [f"| {c} | {s} | highest validation macro-F1 in its condition |"
              for c, s in checkpoints.items()]
    lines += [
        "",
        "## Formula",
        "",
        "adjusted_logit[c] = original_logit[c] - tau * log(training_prior[c])",
        "",
        "Implemented as an adaptation of Menon et al. (2021), ICLR, long-tail learning",
        "via logit adjustment. No parameters are updated.",
        "",
        "## Priors",
        "",
        f"Estimated from the {n_train:,} eligible training targets:",
        "",
        "| Label | Count | Prior |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {label} | {prior.counts[i]:,} | {prior.prior[i]:.5f} |"
        for i, label in enumerate(LABELS)
    ]
    lines += [
        "",
        "## Selection",
        "",
        f"- tau grid: {tau_grid}",
        "- score: mean validation macro-F1 over the three checkpoints",
        "- ties: smaller tau wins",
        "- the chosen tau is frozen before test is touched",
        "",
        "## Reporting",
        "",
        "Before/after macro-F1, accuracy, per-class precision/recall/F1/support,",
        "neutral prediction counts, corrected and newly introduced errors, and the",
        "Same versus Other ordering for these checkpoints. Reported separately from",
        "the primary three-seed comparison.",
        "",
    ]
    return "\n".join(lines)
