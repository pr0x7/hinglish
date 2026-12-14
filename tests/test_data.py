"""Unit tests for dialogue turn eligibility."""

from __future__ import annotations

import pytest

from experiment.data import (
    Dialogue,
    ScanStats,
    load_split,
    normalize_speaker,
    scan_split,
)


def make_dialogue(speakers, utterances=None, labels=None, split="train", record_index=0, episode="ep"):
    utterances = utterances or [f"u{i}" for i in range(len(speakers))]
    labels = labels or ["neutral"] * len(speakers)
    return Dialogue(
        split=split,
        record_index=record_index,
        episode=episode,
        speakers=tuple(normalize_speaker(speaker) for speaker in speakers),
        utterances=tuple(utterances),
        labels=tuple(labels),
    )


def test_consecutive_turns_by_one_speaker_are_not_context():
    # A A B: no turn has both histories, so nothing is eligible.
    targets, stats = scan_split([make_dialogue(["A", "A", "B"])], "train")
    assert targets == []
    assert stats.eligible_targets == 0
    assert stats.excluded_both_missing == 1
    assert stats.excluded_no_other == 1
    assert stats.excluded_no_same == 1


def test_same_speaker_context_can_be_the_immediately_previous_turn():
    # A B B A: both turns 2 and 3 are eligible.
    targets, _ = scan_split([make_dialogue(["A", "B", "B", "A"])], "train")
    assert [target.turn_index for target in targets] == [2, 3]
    first, second = targets
    assert (first.same_lag, first.other_lag) == (1, 2)
    assert first.same_speaker == "b" and first.other_speaker == "a"
    assert (second.same_lag, second.other_lag) == (3, 1)


def test_three_person_dialogue_history_is_per_speaker():
    # A B C A B: target 3 sees A@0 (lag 3) and C@2 (lag 1); target 4 sees B@1 and A@3.
    targets, _ = scan_split([make_dialogue(["A", "B", "C", "A", "B"])], "train")
    assert [(t.turn_index, t.same_lag, t.other_lag) for t in targets] == [(3, 3, 1), (4, 3, 1)]
    third_person = targets[0]
    assert third_person.other_speaker == "c"
    assert third_person.same_speaker == "a"


def test_unknown_speakers_are_never_targets_or_context():
    # A <nan> B A: the unknown turn still counts towards the lag of A's context.
    dialogue = make_dialogue(["A", float("nan"), "B", "A"])
    targets, stats = scan_split([dialogue], "train")
    assert [target.turn_index for target in targets] == [3]
    assert targets[0].same_lag == 3
    assert stats.unknown_speaker_turns == 1
    assert all(target.speaker != "" for target in targets)


@pytest.mark.parametrize("value", [None, "", "   ", float("nan"), "NaN", "none", "-"])
def test_normalize_speaker_marks_missing_ids_unknown(value):
    assert normalize_speaker(value) == ""


def test_speaker_ids_are_stripped_and_casefolded():
    assert normalize_speaker("  RoseSh ") == "rosesh"
    dialogue = make_dialogue([" Maya", "ROSESH", "maya ", "ro sesh"])
    assert dialogue.speakers == ("maya", "rosesh", "maya", "ro sesh")


def test_record_boundaries_reset_history_even_for_the_same_episode():
    dialogues = [
        make_dialogue(["A", "B", "A"], split="train", record_index=0, episode="same.wmv"),
        make_dialogue(["A", "B", "A"], split="train", record_index=1, episode="same.wmv"),
    ]
    targets, stats = scan_split(dialogues, "train")
    assert len(targets) == 2
    assert {target.dialogue_id for target in targets} == {"train/d0000", "train/d0001"}
    for target in targets:
        assert target.same_id.startswith(target.dialogue_id)
        assert target.other_id.startswith(target.dialogue_id)
    assert stats.dialogues == 2
    assert len({target.turn_id for target in targets}) == 2


def test_every_context_precedes_its_target():
    dialogue = make_dialogue(["A", "B", "C", "A", "B", "A", "C"])
    targets, _ = scan_split([dialogue], "train")
    assert targets
    for target in targets:
        assert target.same_index < target.turn_index
        assert target.other_index < target.turn_index
        assert target.same_id != target.turn_id
        assert target.other_id != target.turn_id


def test_every_condition_has_its_contexts_available():
    """Eligibility is condition-independent, so each run can build its inputs."""
    dialogue = make_dialogue(["A", "B", "A", "C", "B", "A"])
    targets, _ = scan_split([dialogue], "train")
    assert targets
    for target in targets:
        assert len(target.context("current")) == 0
        assert len(target.context("same")) == 1
        assert len(target.context("other")) == 1
        assert len(target.context("both")) == 2
        same = target.context("same")[0]
        other = target.context("other")[0]
        assert same[0] == target.same_id and other[0] == target.other_id
        assert same[1] == target.speaker
        assert other[1] != target.speaker


def test_both_condition_returns_same_then_other():
    dialogue = make_dialogue(["A", "B", "A"], split="train", record_index=3)
    targets, _ = scan_split([dialogue], "train")
    target = targets[0]
    assert target.turn_index == 2
    ids = [item[0] for item in target.context("both")]
    assert ids == [target.same_id, target.other_id]
    assert set(ids) == {target.same_id, target.other_id}


def test_misaligned_record_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '[{"episode": "e", "speakers": ["A", "B"], "utterances": ["u"], "emotions": ["joy", "joy"]}]'
    )
    with pytest.raises(ValueError, match="misaligned"):
        load_split(path, "train")


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '[{"episode": "e", "speakers": ["A", "B"], "utterances": ["u", "v"], "emotions": ["joy", "sleepy"]}]'
    )
    with pytest.raises(ValueError, match="unknown labels"):
        load_split(path, "train")


def test_labelled_field_is_autodetected(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(
        '[{"episode": "e", "speakers": ["A", "B"], "utterances": ["u", "v"], "labels": ["joy", "fear"]}]'
    )
    dialogues = load_split(path, "test")
    assert dialogues[0].labels == ("joy", "fear")


def test_stats_row_reports_fraction():
    stats = ScanStats(split="train", dialogues=1, raw_turns=4, eligible_targets=2)
    row = stats.as_row()
    assert row["eligible_fraction"] == 0.5
    assert row["split"] == "train"
