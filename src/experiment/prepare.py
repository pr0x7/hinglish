"""`prepare`: read the official splits, validate them, write the target table.

Outputs (all under ``data.processed_dir``):

* ``targets.csv``       one row per eligible target, shared by every condition
* ``coverage.csv``      dialogues / raw turns / eligible targets per split
* ``context_lags.csv``  distribution of same- and other-speaker lags
* ``manifest.json``     input hashes, source revision, versions, counts
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from . import data as datamod
from .config import ROOT, data_dir, get

# Counts of the inspected release (LCS2-IIITD/EDiReF-SemEval2024, Data/Task A).
EXPECTED_COUNTS: dict[str, tuple[int, int, int]] = {
    "train": (343, 8_506, 7_274),
    "val": (46, 1_354, 1_164),
    "test": (57, 1_580, 1_332),
}

TARGET_COLUMNS = [
    "split",
    "dialogue_id",
    "turn_id",
    "record_index",
    "turn_index",
    "n_turns",
    "episode",
    "speaker",
    "gold",
    "same_id",
    "same_index",
    "same_lag",
    "same_speaker",
    "same_gold",
    "other_id",
    "other_index",
    "other_lag",
    "other_speaker",
    "other_gold",
    "text",
    "same_text",
    "other_text",
]

COVERAGE_COLUMNS = [
    "split",
    "dialogues",
    "raw_turns",
    "unknown_speaker_turns",
    "eligible_targets",
    "excluded_no_same",
    "excluded_no_other",
    "excluded_both_missing",
    "eligible_fraction",
]


def _versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "torch", "transformers", "sklearn", "yaml"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover - optional at prepare time
            versions[name] = "missing"
    return versions


def _repo_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # pragma: no cover
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def _write_csv(path: Path, columns: list[str], rows: list[Mapping[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _lag_rows(targets: list[datamod.Target], split: str) -> list[dict[str, Any]]:
    same = Counter(target.same_lag for target in targets)
    other = Counter(target.other_lag for target in targets)
    return [
        {"split": split, "lag": lag, "same_count": same.get(lag, 0), "other_count": other.get(lag, 0)}
        for lag in sorted(set(same) | set(other))
    ]


def run_prepare(
    config: Mapping[str, Any],
    data_dir_override: Path | None = None,
    strict_hashes: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    raw_dir = data_dir_override or data_dir(config, "raw_dir")
    out_dir = data_dir(config, "processed_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    filenames: Mapping[str, str] = get(config, "data.files", {})
    label_fields: Mapping[str, str] = get(config, "data.label_fields", {})
    expected_hashes: Mapping[str, str] = get(config, "data.expected_sha256", {})

    inputs: dict[str, Any] = {}
    targets: list[datamod.Target] = []
    stats_rows: list[dict[str, Any]] = []
    lag_rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}

    for split, filename in filenames.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"missing {split} file: {path}\n"
                f"run scripts/download_data.sh (or pass --data-dir pointing at the official JSONs)"
            )

        digest = datamod.sha256_file(path)
        expected = expected_hashes.get(split)
        hash_ok = expected is None or digest == expected
        if not hash_ok and strict_hashes:
            raise ValueError(f"{path}: sha256 {digest} != expected {expected}")
        inputs[split] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": digest,
            "expected_sha256": expected,
            "hash_ok": hash_ok,
        }

        dialogues = datamod.load_split(
            path,
            split=split,
            expected_labels=get(config, "labels", list(datamod.LABELS)),
            label_field=label_fields.get(split),
        )
        split_targets, stats = datamod.scan_split(dialogues, split=split)
        targets.extend(split_targets)
        stats_rows.append(stats.as_row())
        lag_rows.extend(_lag_rows(split_targets, split))
        counts[split] = {
            "dialogues": stats.dialogues,
            "raw_turns": stats.raw_turns,
            "eligible_targets": stats.eligible_targets,
        }

    # --- invariants -------------------------------------------------------
    ids = [target.turn_id for target in targets]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate target turn ids after scan")
    for target in targets:
        if not (target.same_index < target.turn_index and target.other_index < target.turn_index):
            raise ValueError(f"{target.turn_id}: context does not precede target")
        if target.same_lag < 1 or target.other_lag < 1:
            raise ValueError(f"{target.turn_id}: non-positive lag")
        if target.same_speaker != target.speaker:
            raise ValueError(f"{target.turn_id}: same-speaker context has wrong speaker")
        if target.other_speaker == target.speaker:
            raise ValueError(f"{target.turn_id}: other-speaker context has the same speaker")

    # --- write ------------------------------------------------------------
    _write_csv(out_dir / "targets.csv", TARGET_COLUMNS, [target.__dict__ for target in targets])
    _write_csv(out_dir / "coverage.csv", COVERAGE_COLUMNS, stats_rows)
    _write_csv(
        out_dir / "context_lags.csv",
        ["split", "lag", "same_count", "other_count"],
        lag_rows,
    )

    deviations = {
        split: {
            "expected": list(EXPECTED_COUNTS.get(split, ())),
            "observed": [counts[split]["dialogues"], counts[split]["raw_turns"], counts[split]["eligible_targets"]],
        }
        for split in counts
        if split in EXPECTED_COUNTS
        and tuple(counts[split][key] for key in ("dialogues", "raw_turns", "eligible_targets"))
        != EXPECTED_COUNTS[split]
    }

    sources_path = raw_dir / "SOURCES.json"
    source_revision = None
    if sources_path.exists():
        with open(sources_path, "r", encoding="utf-8") as handle:
            sources = json.load(handle)
        source_revision = {key: sources.get(key) for key in ("repo", "ref", "revision", "fetched_at")}

    manifest = {
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source_revision,
        "inputs": inputs,
        "counts": counts,
        "deviations_from_plan": deviations,
        "labels": list(get(config, "labels", list(datamod.LABELS))),
        "conditions": list(get(config, "conditions", ["current", "same", "other", "both"])),
        "config": {key: value for key, value in config.items() if not key.startswith("_")},
        "versions": _versions(),
        "git_commit": _repo_commit(),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=False)
        handle.write("\n")

    if not quiet:
        width = max(len(row["split"]) for row in stats_rows)
        print(f"{'split'.ljust(width)}  dialogues  raw_turns  eligible")
        for row in stats_rows:
            print(
                f"{row['split'].ljust(width)}  "
                f"{row['dialogues']:>9}  {row['raw_turns']:>9}  {row['eligible_targets']:>8}"
            )
        total = sum(row["eligible_targets"] for row in stats_rows)
        print(f"\ntotal eligible targets: {total}")
        if deviations:
            print("\nWARNING: counts differ from the inspected release:")
            for split, info in deviations.items():
                print(f"  {split}: expected {info['expected']}, observed {info['observed']}")
        print(f"\nwrote {out_dir / 'targets.csv'} ({len(targets)} rows)")
        print(f"wrote {out_dir / 'coverage.csv'}")
        print(f"wrote {out_dir / 'context_lags.csv'}")
        print(f"wrote {out_dir / 'manifest.json'}")

    return {
        "targets": targets,
        "stats": stats_rows,
        "deviations": deviations,
        "output_dir": str(out_dir),
    }
