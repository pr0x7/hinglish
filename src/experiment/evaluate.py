"""Paired evaluation of held-out dialogue turns from completed grid runs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import data_dir
from .data import LABELS, sha256_file

CONTRASTS = (("same", "other"), ("same", "current"), ("other", "current"),
             ("both", "other"), ("both", "same"))


def class_f1(counts):
    support = counts.sum(axis=-1)
    denominator = support + counts.sum(axis=-2)
    return np.divide(2 * counts.diagonal(axis1=-2, axis2=-1), denominator,
                     out=np.zeros_like(support, dtype=float), where=denominator > 0)


def evaluate(config, pilot=False):
    conditions = config["conditions"]
    seeds = config["training"]["seeds"][:1] if pilot else config["training"]["seeds"]
    root = Path(config["_root"]) / config["training"]["output_dir"]
    if pilot:
        root = root / "pilot"
    targets = pd.read_csv(data_dir(config, "processed_dir") / "targets.csv",
                          keep_default_na=False).query("split == 'test'")
    if pilot:
        count = max(1, config["training"]["smoke_dialogues"] // 2)
        targets = targets[targets.dialogue_id.isin(targets.dialogue_id.unique()[:count])]
    targets = targets.set_index("turn_id")
    if targets.empty or not targets.index.is_unique:
        raise ValueError("expected nonempty test data with unique turn IDs")
    label_ids = {name: i for i, name in enumerate(LABELS)}
    gold = targets.gold.map(label_ids).to_numpy(dtype=int)
    clusters = {"dialogue": "dialogue_id", "episode": "episode"}
    groups, names = pd.factorize(targets[clusters[config["evaluation"]["cluster_by"]]])
    n_labels = len(LABELS)
    table_names = ("scores", "per_class", "emotion_changes", "recency", "contrasts")
    tables = {name: [] for name in table_names}
    correct = {}
    boot_means = {}
    run_spec = None
    samples = int(config["evaluation"]["bootstrap_resamples"])
    rng = np.random.default_rng(config["evaluation"]["bootstrap_seed"])
    # The same cluster draws are paired across conditions and seeds.
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=samples)
    for condition in conditions:
        boot_scores = []
        for seed in seeds:
            folder = root / f"{condition}_s{seed}"
            summary = json.loads((folder / "run.json").read_text())
            spec = dict(summary["specification"])
            if (spec.pop("condition"), spec.pop("seed"), spec["pilot"]) != (condition, seed, pilot):
                raise ValueError(f"{folder}: unexpected run identity")
            if run_spec is not None and spec != run_spec:
                raise ValueError(f"{folder}: inconsistent grid settings or data")
            run_spec = spec
            path = folder / "predictions.csv"
            if sha256_file(path) != summary["predictions_sha256"]:
                raise ValueError(f"{path}: prediction checksum mismatch")
            rows = pd.read_csv(path, keep_default_na=False).query("split == 'test'")
            rows = rows.set_index("turn_id")
            if not rows.index.is_unique:
                raise ValueError(f"{path}: duplicate test targets")
            if set(rows.index) != set(targets.index):
                raise ValueError(f"{path}: missing or extra test targets")
            rows = rows.loc[targets.index]
            shared = ["gold", "dialogue_id", "same_id", "other_id", "same_lag", "other_lag"]
            if (not rows[shared].equals(targets[shared]) or not rows.condition.eq(condition).all()
                    or not rows.seed.eq(seed).all()):
                raise ValueError(f"{path}: prediction metadata mismatch")
            predicted = rows.predicted.map(label_ids).to_numpy(dtype=int)
            counts = np.zeros((len(names), n_labels, n_labels), dtype=int)
            np.add.at(counts, (groups, gold, predicted), 1)
            totals = counts.sum(axis=0)
            f1 = class_f1(totals)
            hit = predicted == gold
            correct[condition, seed] = hit
            tables["scores"].append(dict(condition=condition, seed=seed, macro_f1=f1.mean(),
                                         accuracy=hit.mean(), targets=len(hit)))
            for label, score, support in zip(LABELS, f1, totals.sum(axis=1)):
                tables["per_class"].append(dict(condition=condition, seed=seed, label=label,
                                                f1=score, support=support))
            changed = targets.gold.ne(targets.same_gold).to_numpy()
            for group, mask in (("changed", changed), ("unchanged", ~changed)):
                tables["emotion_changes"].append(dict(condition=condition, seed=seed, group=group,
                    targets=mask.sum(), accuracy=hit[mask].mean() if mask.any() else np.nan))
            resampled = (draws @ counts.reshape(len(names), -1)).reshape(samples, n_labels, n_labels)
            boot_scores.append(class_f1(resampled).mean(axis=-1))
        boot_means[condition] = np.mean(boot_scores, axis=0)

    scores = pd.DataFrame(tables["scores"])
    summary = scores.groupby("condition").macro_f1.agg(["mean", "std", "count"])
    for left, right in CONTRASTS:
        if left in boot_means and right in boot_means:
            delta = 100 * (boot_means[left] - boot_means[right])
            lo, hi = np.quantile(delta, [0.025, 0.975])
            tables["contrasts"].append(dict(left=left, right=right,
                difference_f1_points=100 * (summary.loc[left, "mean"] - summary.loc[right, "mean"]),
                ci_low=lo, ci_high=hi))
    for condition in ("same", "other"):
        if condition in conditions and "current" in conditions:
            for lag, positions in targets.groupby(f"{condition}_lag").indices.items():
                for seed in seeds:
                    acc = correct[condition, seed][positions].mean()
                    baseline = correct["current", seed][positions].mean()
                    tables["recency"].append(dict(condition=condition, lag=lag, seed=seed,
                        targets=len(positions), accuracy=acc, current_accuracy=baseline,
                        gain=acc - baseline))

    out = root / "tables"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "summary.csv")
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    print(f"Wrote {len(tables) + 1} tables to {out}")
    return out
