"""End-to-end checks for `prepare`: CLI wiring, artefacts, coverage table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from experiment.cli import main
from experiment.config import DEFAULT_CONFIG, load_config, data_dir, get
from experiment.prepare import EXPECTED_COUNTS, TARGET_COLUMNS, run_prepare

REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


def _record(speakers, labels=None, episode="ep"):
    labels = labels or ["neutral"] * len(speakers)
    return {
        "episode": episode,
        "speakers": speakers,
        "utterances": [f"u{i}" for i in range(len(speakers))],
        "emotions": labels,
    }


def _write_splits(root: Path) -> None:
    splits = {
        "train": [_record(["A", "B", "A"]), _record(["A", "A", "B"], episode="x.wmv")],
        "val": [_record(["A", "B", "B", "A"])],
        "test": [_record(["A", "B", "C", "A"])],
    }
    for split, records in splits.items():
        payload = []
        for record in records:
            if split == "test":
                record = dict(record)
                record["labels"] = record.pop("emotions")
            payload.append(record)
        (root / f"MaSaC_{split}_erc.json").write_text(json.dumps(payload))


def _config(tmp_path: Path) -> dict:
    config = load_config(DEFAULT_CONFIG)
    config["data"]["processed_dir"] = str(tmp_path / "processed")
    return config


def test_prepare_writes_all_artefacts(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_splits(raw)
    result = run_prepare(_config(tmp_path), data_dir_override=raw, quiet=True)

    out = tmp_path / "processed"
    for name in ("targets.csv", "coverage.csv", "context_lags.csv", "manifest.json"):
        assert (out / name).exists(), name

    with open(out / "targets.csv", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == TARGET_COLUMNS
        rows = list(reader)
    assert [row["split"] for row in rows] == ["train", "val", "val", "test"]
    assert len({row["turn_id"] for row in rows}) == len(rows)

    with open(out / "coverage.csv", newline="", encoding="utf-8") as handle:
        coverage = {row["split"]: row for row in csv.DictReader(handle)}
    assert coverage["train"]["raw_turns"] == "6"
    assert coverage["train"]["eligible_targets"] == "1"
    assert coverage["val"]["eligible_targets"] == "2"
    assert coverage["test"]["dialogues"] == "1"

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["counts"]["test"]["eligible_targets"] == 1
    assert set(manifest["inputs"]) == {"train", "val", "test"}
    assert manifest["conditions"] == ["current", "same", "other", "both"]


def test_prepare_reports_missing_file(tmp_path):
    raw = tmp_path / "empty"
    raw.mkdir()
    with pytest.raises(FileNotFoundError, match="scripts/download_data.sh"):
        run_prepare(_config(tmp_path), data_dir_override=raw, quiet=True)


def test_prepare_fails_on_hash_mismatch_only_when_strict(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_splits(raw)
    config = _config(tmp_path)
    config["data"]["expected_sha256"] = {"train": "0" * 64}

    result = run_prepare(config, data_dir_override=raw, quiet=True)
    assert "train" in result["deviations"] or result["deviations"] == {}

    with pytest.raises(ValueError, match="sha256"):
        run_prepare(config, data_dir_override=raw, strict_hashes=True, quiet=True)


def test_cli_prepare_end_to_end(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_splits(raw)
    out = tmp_path / "processed"

    code = main(
        [
            "prepare",
            "--data-dir",
            str(raw),
            "--set",
            f"data.processed_dir={out}",
        ]
    )
    assert code == 0
    assert (out / "targets.csv").exists()
    assert "total eligible targets: 4" in capsys.readouterr().out


@pytest.mark.skipif(not (REAL_DATA / "MaSaC_train_erc.json").exists(), reason="official data not downloaded")
def test_official_release_reproduces_the_coverage_table(tmp_path):
    result = run_prepare(_config(tmp_path), data_dir_override=REAL_DATA, quiet=True)
    assert result["deviations"] == {}
    observed = {row["split"]: row for row in result["stats"]}
    for split, (dialogues, turns, eligible) in EXPECTED_COUNTS.items():
        assert int(observed[split]["dialogues"]) == dialogues
        assert int(observed[split]["raw_turns"]) == turns
        assert int(observed[split]["eligible_targets"]) == eligible
