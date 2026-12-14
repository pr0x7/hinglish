import hashlib
import json

import pandas as pd
import pytest

from experiment.data import LABELS
from experiment.config import DEFAULT_CONFIG, load_config
from experiment.evaluate import evaluate


def test_paired_evaluation_and_invalid_run_detection(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    cfg["training"].update(output_dir=str(tmp_path), seeds=[13, 42])
    cfg["data"]["processed_dir"] = str(tmp_path)
    cfg["evaluation"]["bootstrap_resamples"] = 20
    targets = pd.DataFrame([dict(turn_id=str(i) + "t", gold=label, same_gold="joy",
                           dialogue_id=f"d{i % 2}", split="test", same_id="s", other_id="o",
                           same_lag=2, other_lag=1) for i, label in enumerate(LABELS)])
    targets.to_csv(tmp_path / "targets.csv", index=False)
    for condition in cfg["conditions"]:
        for seed in cfg["training"]["seeds"]:
            folder = tmp_path / f"{condition}_s{seed}"
            folder.mkdir()
            rows = targets.copy()
            rows["condition"] = condition
            rows["seed"] = seed
            rows["predicted"] = rows.gold if condition == "same" else list(LABELS[1:] + LABELS[:1])
            path = folder / "predictions.csv"
            rows.to_csv(path, index=False)
            summary = dict(specification=dict(condition=condition, seed=seed, pilot=False),
                           predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (folder / "run.json").write_text(json.dumps(summary))
    out = evaluate(cfg)
    contrast = pd.read_csv(out / "contrasts.csv").query("left == 'same' and right == 'other'").iloc[0]
    assert contrast.difference_f1_points == 100
    assert 0 < contrast.ci_low <= contrast.ci_high <= 100
    assert len(pd.read_csv(out / "per_class.csv")) == 64
    differences = pd.read_csv(out / "recency.csv").query("condition == 'same'")
    assert (differences.gain == 1).all()
    assert pd.read_csv(out / "emotion_changes.csv").targets.sum() == 64
    rows.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="checksum"):
        evaluate(cfg)
    summary["predictions_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "run.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="missing or extra"):
        evaluate(cfg)
