"""Reading the official MaSaC/EDiReF files and extracting eligible targets.

Definitions fixed here and used by every condition:

* A turn is identified by ``(split, dialogue record index, turn index)``; episode
  names repeat across records, so history always resets per record.
* Speakers are stripped and casefolded. Non-string, blank or ``nan`` speakers are
  unknown: they can be neither a target nor a context candidate, but they still
  occupy a turn index and therefore count towards a lag.
* A target is retained only when an earlier turn by the same speaker *and* an
  earlier turn by a different known speaker both exist. That single rule keeps
  the target set identical for ``current``, ``same``, ``other`` and ``both``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

LABELS: tuple[str, ...] = (
    "anger",
    "contempt",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
)
LABEL_TO_ID: dict[str, int] = {label: index for index, label in enumerate(LABELS)}

UNKNOWN_SPEAKER = ""

_REQUIRED_KEYS = ("episode", "speakers", "utterances")
_EMPTY_STRINGS = {"", "nan", "none", "null", "unknown", "n/a", "na", "-"}


def normalize_speaker(raw: Any) -> str:
    """Return the canonical speaker id, or ``""`` when the speaker is unknown."""
    if not isinstance(raw, str):
        return UNKNOWN_SPEAKER
    cleaned = raw.strip().casefold()
    if cleaned in _EMPTY_STRINGS:
        return UNKNOWN_SPEAKER
    return cleaned


@dataclass(frozen=True)
class Dialogue:
    split: str
    record_index: int
    episode: str
    speakers: tuple[str, ...]
    utterances: tuple[str, ...]
    labels: tuple[str, ...]

    @property
    def dialogue_id(self) -> str:
        return dialogue_id(self.split, self.record_index)


def dialogue_id(split: str, record_index: int) -> str:
    return f"{split}/d{record_index:04d}"


def turn_id(split: str, record_index: int, turn_index: int) -> str:
    return f"{split}/d{record_index:04d}/t{turn_index:04d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_field(record: dict[str, Any], preferred: str | None) -> str:
    if preferred and preferred in record:
        return preferred
    for candidate in ("emotions", "labels"):
        if candidate in record:
            return candidate
    raise ValueError(f"record has no label field; keys={sorted(record)}")


def load_split(
    path: Path,
    split: str,
    expected_labels: Sequence[str] = LABELS,
    label_field: str | None = None,
) -> list[Dialogue]:
    """Load one official JSON file and validate its structure and labels."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a list of dialogue records")

    allowed = set(expected_labels)
    dialogues: list[Dialogue] = []
    for index, record in enumerate(raw):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {index} is not a mapping")
        missing = [key for key in _REQUIRED_KEYS if key not in record]
        if missing:
            raise ValueError(f"{path}: record {index} missing keys {missing}")

        field = _label_field(record, label_field)
        utterances = list(record["utterances"])
        speakers = list(record["speakers"])
        labels = list(record[field])
        if not (len(utterances) == len(speakers) == len(labels)):
            raise ValueError(
                f"{path}: record {index} misaligned "
                f"(utterances={len(utterances)}, speakers={len(speakers)}, {field}={len(labels)})"
            )
        bad = [label for label in labels if label not in allowed]
        if bad:
            raise ValueError(
                f"{path}: record {index} has unknown labels {sorted(set(bad))}; "
                f"expected {list(expected_labels)}"
            )

        dialogues.append(
            Dialogue(
                split=split,
                record_index=index,
                episode=str(record["episode"]),
                speakers=tuple(normalize_speaker(speaker) for speaker in speakers),
                utterances=tuple(str(utterance) for utterance in utterances),
                labels=tuple(str(label) for label in labels),
            )
        )
    return dialogues


@dataclass(frozen=True)
class Target:
    split: str
    dialogue_id: str
    turn_id: str
    record_index: int
    turn_index: int
    n_turns: int
    episode: str
    speaker: str
    text: str
    gold: str
    same_id: str
    same_index: int
    same_lag: int
    same_speaker: str
    same_text: str
    same_gold: str
    other_id: str
    other_index: int
    other_lag: int
    other_speaker: str
    other_text: str
    other_gold: str

    def context(self, condition: str) -> list[tuple[str, str, str]]:
        """Return the chosen context, same speaker first for Both."""
        pairs: list[tuple[str, str, str]] = []
        if condition in ("same", "both"):
            pairs.append((self.same_id, self.same_speaker, self.same_text))
        if condition in ("other", "both"):
            pairs.append((self.other_id, self.other_speaker, self.other_text))
        return pairs


@dataclass
class ScanStats:
    split: str
    dialogues: int = 0
    raw_turns: int = 0
    unknown_speaker_turns: int = 0
    eligible_targets: int = 0
    excluded_no_same: int = 0
    excluded_no_other: int = 0
    excluded_both_missing: int = 0

    def as_row(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "dialogues": self.dialogues,
            "raw_turns": self.raw_turns,
            "unknown_speaker_turns": self.unknown_speaker_turns,
            "eligible_targets": self.eligible_targets,
            "excluded_no_same": self.excluded_no_same,
            "excluded_no_other": self.excluded_no_other,
            "excluded_both_missing": self.excluded_both_missing,
            "eligible_fraction": round(self.eligible_targets / self.raw_turns, 4)
            if self.raw_turns
            else 0.0,
        }


def scan_dialogue(dialogue: Dialogue, stats: ScanStats) -> Iterator[Target]:
    """Yield eligible targets in chronological order, updating ``stats``."""
    stats.dialogues += 1
    history: dict[str, int] = {}

    for index, (speaker, text) in enumerate(zip(dialogue.speakers, dialogue.utterances)):
        stats.raw_turns += 1
        if not speaker:
            stats.unknown_speaker_turns += 1
            continue

        same_index = history.get(speaker)
        other_index = -1
        other_speaker = UNKNOWN_SPEAKER
        for candidate, candidate_index in history.items():
            if candidate != speaker and candidate_index > other_index:
                other_index, other_speaker = candidate_index, candidate

        if same_index is None and other_index < 0:
            stats.excluded_both_missing += 1
        elif same_index is None:
            stats.excluded_no_same += 1
        elif other_index < 0:
            stats.excluded_no_other += 1
        else:
            stats.eligible_targets += 1
            yield Target(
                split=dialogue.split,
                dialogue_id=dialogue.dialogue_id,
                turn_id=turn_id(dialogue.split, dialogue.record_index, index),
                record_index=dialogue.record_index,
                turn_index=index,
                n_turns=len(dialogue.utterances),
                episode=dialogue.episode,
                speaker=speaker,
                text=text,
                gold=dialogue.labels[index],
                same_id=turn_id(dialogue.split, dialogue.record_index, same_index),
                same_index=same_index,
                same_lag=index - same_index,
                same_speaker=dialogue.speakers[same_index],
                same_text=dialogue.utterances[same_index],
                same_gold=dialogue.labels[same_index],
                other_id=turn_id(dialogue.split, dialogue.record_index, other_index),
                other_index=other_index,
                other_lag=index - other_index,
                other_speaker=other_speaker,
                other_text=dialogue.utterances[other_index],
                other_gold=dialogue.labels[other_index],
            )

        history[speaker] = index


def scan_split(dialogue_list: Sequence[Dialogue], split: str) -> tuple[list[Target], ScanStats]:
    stats = ScanStats(split=split)
    targets = [target for dialogue in dialogue_list for target in scan_dialogue(dialogue, stats)]
    return targets, stats


_TARGET_INT_FIELDS = (
    "record_index",
    "turn_index",
    "n_turns",
    "same_index",
    "same_lag",
    "other_index",
    "other_lag",
)


def load_targets_csv(path: Path) -> list[Target]:
    """Rebuild the target table written by ``prepare`` (keeps every condition's ids)."""
    import csv

    with open(path, "r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    targets: list[Target] = []
    for row in rows:
        values: dict[str, Any] = dict(row)
        for field in _TARGET_INT_FIELDS:
            values[field] = int(values[field])
        targets.append(Target(**values))
    return targets

