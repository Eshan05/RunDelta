from copy import deepcopy

import pytest

from rundelta.trainer_validation import EXPECTED, STAGES, score


def suffix():
    return {
        "steps": [
            dict.fromkeys(STAGES, "same") | {"step": step, "epoch": 1, "batch": step}
            for step in range(5, 9)
        ],
        "final": {"model": "same"},
    }


@pytest.mark.parametrize("case", tuple(EXPECTED))
def test_score_predeclared_first_mismatch(case):
    reference = suffix()
    candidate = deepcopy(reference)
    expected = EXPECTED[case]
    if expected:
        step, phase = expected
        candidate["steps"][step - 5][phase] = "different"
        candidate["steps"][step - 5]["update"] = "also different"
    assert score(reference, candidate, expected)["status"] == ("localized" if expected else "match")


def test_score_keeps_misses_wrong_locations_and_clean_flags_separate():
    reference = suffix()
    candidate = deepcopy(reference)
    expected = EXPECTED["reset-dropout-rng"]
    assert score(reference, candidate, expected)["status"] == "miss"
    candidate["steps"][0]["batch_data"] = "different"
    assert score(reference, candidate, expected)["status"] == "wrong location"
    assert score(reference, candidate, None)["status"] == "false flag"
    candidate["steps"].pop()
    with pytest.raises(ValueError, match="missing resumed steps"):
        score(reference, candidate, expected)
