from copy import deepcopy

import pytest

from rundelta.vision_language import EVAL, STAGES, TRAIN, compare, grounding, normalized_answers


@pytest.fixture
def trace():
    return {
        "artifacts": {"model": "pinned", "photos": "pinned"},
        "initial": {"model": "same", "optimizer": "same"},
        "final": {"model": "same", "optimizer": "same"},
        "steps": [
            dict.fromkeys(STAGES, "same") | {"step": i, "epoch": 1, "batch": i}
            for i in range(1, len(TRAIN) + 1)
        ],
        "predictions": [
            dict(photo=case.photo, question=case.question, answer=case.answer) for case in EVAL
        ],
    }


def test_image_blind_answer_cannot_pass_a_swap():
    assert {case.photo for case in TRAIN}.isdisjoint(case.photo for case in EVAL)
    assert grounding(["yes"] * len(EVAL)) == (2, 0)
    assert grounding([case.answer for case in EVAL]) == (4, 2)


def test_identical_outputs_can_hide_an_encoder_difference(trace):
    candidate = deepcopy(trace)
    candidate["steps"][0]["vision_encoder"] = "different"
    candidate["steps"][0]["decoder"] = "different"
    candidate["final"]["model"] = "different"
    result = compare(trace, candidate)
    assert (result["first"]["step"], result["first"]["stage"]) == (1, "vision_encoder")
    assert not result["same_final"]
    assert result["raw_changes"] == result["normalized_changes"] == 0
    assert result["grounded_pairs"] == 2


def test_raw_and_normalized_answer_changes_are_counted_separately(trace):
    candidate = deepcopy(trace)
    candidate["predictions"][0]["answer"] = "YES. "
    result = compare(trace, candidate)
    assert result["first"] is None
    assert result["raw_changes"] == 1
    assert result["normalized_changes"] == 0


def test_reordered_photos_are_not_compared(trace):
    predictions = list(reversed(trace["predictions"]))
    with pytest.raises(ValueError, match="photo and question"):
        normalized_answers(predictions)
