from copy import deepcopy

import pytest

from rundelta.speech_validation import EVAL_COUNT, STAGES, TRAIN_COUNT, compare, select_clips


def test_clips_are_sorted_and_split_by_chapter():
    rows = [
        {"chapter_id": chapter, "id": f"{chapter}-{clip}"}
        for chapter in (30, 20, 10)
        for clip in (5, 4, 3, 2, 1, 0)
    ]
    train, held_out = select_clips(rows)
    assert [row["id"] for row in train] == [f"10-{i}" for i in range(TRAIN_COUNT)]
    assert [row["id"] for row in held_out] == [f"20-{i}" for i in range(EVAL_COUNT)]


@pytest.fixture
def trace():
    return {
        "artifacts": {"model": "pinned", "dataset": "pinned"},
        "initial": {"model": "same", "optimizer": "same"},
        "final": {"model": "same", "optimizer": "same"},
        "steps": [
            dict.fromkeys(STAGES, "same") | {"step": i, "epoch": 1, "batch": i, "clip": f"train-{i}"}
            for i in range(1, TRAIN_COUNT + 1)
        ],
        "predictions": [
            {"clip": f"eval-{i}", "text": "Hello.", "normalized": "hello"}
            for i in range(EVAL_COUNT)
        ],
        "reference_words": EVAL_COUNT,
    }


def test_exact_repeat(trace):
    assert compare(trace, deepcopy(trace)) == {
        "first": None, "same_final": True, "raw_changes": 0, "normalized_changes": 0,
    }


@pytest.mark.parametrize("stage", ["features", "encoder"])
def test_first_differing_stage_is_independent_of_transcript_change(trace, stage):
    candidate = deepcopy(trace)
    candidate["steps"][0][stage] = "different"
    candidate["steps"][0]["logits"] = "different"
    candidate["final"]["model"] = "different"
    candidate["predictions"][0]["text"] = "Hello!"
    diff = compare(trace, candidate)
    assert (diff["first"]["step"], diff["first"]["stage"]) == (1, stage)
    assert not diff["same_final"]
    assert (diff["raw_changes"], diff["normalized_changes"]) == (1, 0)


def test_mismatched_eval_clips_are_not_compared(trace):
    candidate = deepcopy(trace)
    candidate["predictions"].reverse()
    with pytest.raises(ValueError, match="held-out clips"):
        compare(trace, candidate)
