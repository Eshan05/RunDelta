from copy import deepcopy

import pytest

from rundelta.trajectory import STAGES, TRACE_VERSION, WORKLOAD, compare, describe


@pytest.fixture
def reference():
    return {
        "version": TRACE_VERSION,
        "workload": WORKLOAD,
        "dataset_hash": "digits",
        "config": {"hidden": 128, "batch": 64},
        "initial": {"model": "model-before", "optimizer": "optimizer-before"},
        "steps": [
            dict.fromkeys(STAGES, "match") | {"epoch": 1, "batch": batch}
            for batch in (1, 2)
        ],
        "final_hashes": {"model": "model-after", "optimizer": "optimizer-after", "rng": "rng-after"},
        "evaluation": {"accuracy": 0.5, "predictions": [2, 3]},
    }


def test_shuffled_batch_wins_over_downstream_mismatches(reference):
    candidate = deepcopy(reference)
    candidate["steps"][0].update(dict.fromkeys(STAGES, "different"))
    candidate["evaluation"]["predictions"] = [3, 2]
    result = compare(reference, candidate)
    assert result["first_mismatch"] == {"step": 1, "epoch": 1, "batch": 1, "stage": "batch_data"}
    assert result["changed_predictions"] == 2
    assert result["accuracy"] == (0.5, 0.5)


def test_computational_mismatch_after_a_matching_step(reference):
    candidate = deepcopy(reference)
    candidate["steps"][1].update(gradients="different", update="also different")
    candidate["final_hashes"]["optimizer"] = "different"
    result = compare(reference, candidate)
    assert result["first_mismatch"] == {"step": 2, "epoch": 1, "batch": 2, "stage": "gradients"}
    assert result["changed_predictions"] == 0
    assert result["final_state_differences"] == ["optimizer"]
    assert "not a root-cause diagnosis" in describe(result)


def test_initialization_precedes_training_steps(reference):
    candidate = deepcopy(reference)
    candidate["initial"]["model"] = "different"
    candidate["steps"][0]["batch_data"] = "also different"
    result = compare(reference, candidate)
    assert result["first_mismatch"] == {"step": 0, "stage": "model"}
    assert "before training" in describe(result)


def test_matching_prefix_does_not_imply_identical_runs(reference):
    candidate = deepcopy(reference)
    candidate["steps"].pop()
    candidate["final_hashes"]["rng"] = "different"
    result = compare(reference, candidate)
    assert result["first_mismatch"] is None
    assert "1 shared step." in describe(result)
    assert "Trace lengths differ: 2 vs 1 steps" in describe(result)
    assert result["final_state_differences"] == ["rng"]


def test_rejects_unaligned_dataset_or_step(reference):
    candidate = deepcopy(reference)
    candidate["dataset_hash"] = "different"
    with pytest.raises(ValueError, match="dataset fingerprints differ"):
        compare(reference, candidate)
    candidate["dataset_hash"] = reference["dataset_hash"]
    candidate["steps"][1]["batch"] = 3
    with pytest.raises(ValueError, match="step coordinates do not align"):
        compare(reference, candidate)


def test_cpu_and_cuda_can_be_aligned_but_rng_coverage_differs(reference):
    candidate = deepcopy(reference)
    candidate["device"] = {"type": "cuda"}
    candidate["final_hashes"]["rng"] = "torch, shuffle and CUDA RNGs"
    candidate["steps"][0]["forward"] = "different"
    result = compare(reference, candidate)
    assert result["first_mismatch"]["stage"] == "forward"
    assert result["final_state_differences"] == []
    assert "RNG fingerprints cover different state and were not compared" in describe(result)
