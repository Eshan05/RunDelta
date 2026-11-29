import json
import sys
from copy import deepcopy

import pytest

from rundelta.resume import digest
from rundelta.trainer_trace import (
    FORMAT, MICROBATCH, UPDATE, TrainerTrace, capture_trainer, compare, describe, describe_verification, main, verify_fix,
)

SAME, DIFFERENT = "0" * 64, "1" * 64
ROW_A, ROW_B, ROW_C = "a" * 64, "b" * 64, "c" * 64


@pytest.fixture
def trace():
    return {
        "format": FORMAT, "first_step": 1, "initial": {"model": SAME, "optimizer": SAME},
        "steps": [
            dict.fromkeys(UPDATE, SAME)
            | {"step": i, "microbatches": [dict.fromkeys(MICROBATCH, SAME) for _ in range(2)]}
            for i in range(1, 3)
        ],
        "final": {"model": SAME, "optimizer": SAME, "scheduler": SAME},
        "predictions": {ROW_A: SAME, ROW_B: DIFFERENT},
    }


def test_matches_independently_of_held_out_order(trace):
    other = deepcopy(trace)
    other["predictions"] = {ROW_B: DIFFERENT, ROW_A: SAME}
    result = compare(trace, other)
    assert result["first"] is None
    assert result["matching_prefix"] == 2
    assert result["predictions"] == {"status": "compared", "changed": 0, "total": 2}


def test_earliest_mismatch_is_chronological_with_accumulation(trace):
    other = deepcopy(trace)
    other["steps"][0]["microbatches"][0]["logits"] = DIFFERENT
    other["steps"][0]["microbatches"][1]["batch_data"] = DIFFERENT
    other["predictions"][ROW_B] = SAME
    result = compare(trace, other)
    assert result["first"] == {"step": 1, "microbatch": 1, "stage": "logits"}
    assert result["matched_before_difference"] == ["microbatch 1 batch_data"]
    assert result["initial_matches"] == {"model": True, "optimizer": True}
    assert "Held-out predictions changed: 1/2." in describe(result)


def test_unequal_trace_lengths_do_not_look_like_repeats(trace):
    other = deepcopy(trace)
    other["steps"].pop()
    result = compare(trace, other)
    assert result["first"] == {"step": 2, "stage": "trace_length"}
    assert result["matching_prefix"] == 1


def test_missing_measurement_is_not_counted_as_a_match(trace):
    other = deepcopy(trace)
    del other["steps"][0]["microbatches"][0]["loss"]
    with pytest.raises(ValueError, match=r"insufficient evidence: step 1 microbatch 1\.loss"):
        compare(trace, other)


def test_fp16_compares_scaler_and_skipped_updates(trace):
    trace["execution"] = {"backend": "single", "precision": "fp16", "world_size": 1, "rank": 0}
    trace["initial"]["scaler"] = trace["final"]["scaler"] = SAME
    for step in trace["steps"]:
        step.update(scaler=SAME, optimizer_step_skipped=False)
    candidate = deepcopy(trace)
    candidate["initial"]["scaler"] = DIFFERENT
    assert compare(trace, candidate)["first"] == {"step": 0, "stage": "initial_scaler"}
    candidate["initial"]["scaler"] = SAME
    candidate["steps"][0]["optimizer_step_skipped"] = True
    assert compare(trace, candidate)["first"] == {"step": 1, "stage": "optimizer_step_skipped"}
    candidate["steps"][0]["scaler"] = None
    with pytest.raises(ValueError, match=r"step 1\.scaler"):
        compare(candidate, candidate)
    candidate["steps"][0]["scaler"] = SAME
    del candidate["execution"]
    with pytest.raises(ValueError, match="inconsistent precision metadata"):
        compare(candidate, candidate)


def test_ddp_requires_the_same_rank_and_disallows_rank_local_repair(trace):
    trace["execution"] = {"backend": "ddp", "precision": "no", "world_size": 2, "rank": 1}
    assert compare(trace, trace)["first"] is None
    candidate = deepcopy(trace)
    candidate["execution"]["rank"] = 0
    with pytest.raises(ValueError, match="same backend, precision, world size and rank"):
        compare(trace, candidate)
    with pytest.raises(ValueError, match="DDP comparison is rank-local"):
        verify_fix(trace, trace, trace)


@pytest.mark.parametrize("predictions,message", [
    (None, "not recorded in both runs"), ({ROW_B: SAME, ROW_C: DIFFERENT}, "different held-out IDs"),
])
def test_eval_evidence_is_never_inferred(trace, predictions, message):
    other = deepcopy(trace)
    other["predictions"] = predictions
    assert compare(trace, other)["predictions"] == {"status": message}


def test_predictions_reject_ambiguous_ids():
    capture = TrainerTrace()
    with pytest.raises(ValueError, match="after trainer.train"):
        capture.record_predictions(["a"], ["yes"])
    capture.data["final"] = {}
    with pytest.raises(ValueError, match="duplicate"):
        capture.record_predictions(["a", "a"], ["yes", "no"])
    capture.record_predictions(["a"], ["yes"])
    assert list(capture.data["predictions"]) != ["a"]


@pytest.fixture
def window(trace):
    trace = deepcopy(trace)
    trace.update(first_step=13, capture_window=[13, 14])
    for step in trace["steps"]:
        step["step"] += 12
    return trace


def test_matching_window_does_not_claim_a_matching_run(window):
    result = compare(window, deepcopy(window))
    assert result["matching_prefix"] == 2
    assert "Steps outside this window were not observed" in describe(result)
    assert "No recorded training difference in the captured window" in describe(result)


def test_differing_entry_state_does_not_claim_fault_began_at_entry(window):
    other = deepcopy(window)
    other["initial"]["model"] = DIFFERENT
    result = compare(window, other)
    assert result["first"] == {"step": 12, "stage": "initial_model"}
    assert "Window entry state already differs" in describe(result)
    assert "Earlier cause not observed" in describe(result)


def test_window_mismatch_is_reported_at_its_absolute_step(window):
    other = deepcopy(window)
    other["steps"][1]["microbatches"][1]["loss"] = DIFFERENT
    result = compare(window, other)
    assert result["first"] == {"step": 14, "microbatch": 2, "stage": "loss"}
    assert "First difference in the captured window: step 14, microbatch 2, loss" in describe(result)


def test_window_exit_state_can_be_the_first_observed_difference(window):
    other = deepcopy(window)
    other["final"]["scheduler"] = DIFFERENT
    result = compare(window, other)
    assert result["first"] == {"step": 14, "stage": "final_scheduler"}
    assert "Window exit state first differs after step 14: scheduler" in describe(result)


def test_partial_and_unaligned_windows_are_rejected(trace, window):
    with pytest.raises(ValueError, match="same capture window"):
        compare(trace, window)
    window["steps"].pop()
    with pytest.raises(ValueError, match="does not cover its declared window"):
        compare(window, window)


@pytest.mark.parametrize("steps", [(0, 5), (8, 2), (True, 4), (3,), "12"])
def test_bad_capture_windows_fail_before_attaching(steps, tmp_path):
    with pytest.raises(ValueError, match="inclusive pair"):
        with capture_trainer(None, tmp_path / "trace.json", steps=steps):
            pytest.fail("invalid trace window accepted")


@pytest.fixture
def repair_case(window):
    ref = deepcopy(window)
    ref.update(
        training_started_after_step=0, training_end_step=14,
        training_final=deepcopy(ref["final"]),
        training_final_source="train_return",
        environment={"model": "Classifier", "device": "cpu", "torch": "example", "transformers": "example"},
        data_order={"seed": 13, "data_seed": 13, "ignore_data_skip": False},
    )
    ref["steps"][0]["microbatches"][1]["batch_ids"] = [11, 12]
    repaired = deepcopy(ref)
    repaired["training_started_after_step"] = 12
    changed = deepcopy(repaired)
    changed["data_order"]["ignore_data_skip"] = True
    changed["steps"][0]["microbatches"][1].update(batch_data=DIFFERENT, batch_ids=[1, 2])
    changed["final"]["model"] = DIFFERENT
    return ref, changed, repaired


def test_three_run_verifier_emits_localized_batch_evidence(repair_case):
    result = verify_fix(*repair_case)
    assert result["passed"] and all(result["checks"].values())
    assert result["changed"]["first"] == {"step": 13, "microbatch": 2, "stage": "batch_data"}
    assert result["evidence"]["first_batch"] == {"reference": [11, 12], "changed": [1, 2], "repaired": [11, 12]}
    assert "Fix verification: PASS" in describe_verification(result)


def test_legacy_end_can_be_compared_but_not_used_to_certify_a_repair(repair_case):
    ref, changed, repaired = repair_case
    del repaired["training_final_source"]
    assert "Legacy end state" in describe(compare(ref, repaired))
    with pytest.raises(ValueError, match="post-callback final state"):
        verify_fix(ref, changed, repaired)


def test_explicitly_absent_scheduler_is_valid(repair_case):
    for trace in repair_case:
        trace["final"]["scheduler"] = trace["training_final"]["scheduler"] = digest(None)
    assert verify_fix(*repair_case)["passed"]
    ref, _, legacy = repair_case
    del legacy["training_final_source"]
    legacy["final"]["scheduler"] = legacy["training_final"]["scheduler"] = None
    assert compare(ref, legacy)["training_final_matches"]["scheduler"]


@pytest.mark.parametrize(("path", "invalid"), [
    (("steps", 0, "microbatches", 0, "loss"), None),
    (("steps", 0, "gradients"), "not-a-hash"),
    (("initial", "model"), None),
    (("final", "optimizer"), 17),
    (("training_final", "model"), None),
    (("training_final", "scheduler"), None),
    (("predictions", ROW_A), None),
])
def test_matching_invalid_measurements_cannot_certify_a_repair(repair_case, path, invalid):
    for trace in repair_case:
        parent = trace
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = invalid
    with pytest.raises(ValueError, match="insufficient evidence"):
        verify_fix(*repair_case)


def test_diagnosis_reports_unlocalized_end_of_training_drift(repair_case, tmp_path, monkeypatch, capsys):
    ref, _, changed = repair_case
    changed["training_final"]["model"] = DIFFERENT
    paths = [tmp_path / name for name in ("ref.json", "changed.json")]
    for path, trace in zip(paths, (ref, changed), strict=True):
        path.write_text(json.dumps(trace), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["trainer_trace", *map(str, paths), "--diagnose", "--json"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["first"] is None
    assert result["diagnosis"]["status"] == "unknown"
    assert result["training_final_matches"]["model"] is False
    assert "End-of-training state: model: differs" in describe(result)


def test_unfixed_run_and_unobserved_change_cannot_pass(repair_case):
    ref, changed, repaired = repair_case
    assert not verify_fix(ref, changed, changed)["passed"]
    assert not verify_fix(ref, repaired, repaired)["passed"]


@pytest.mark.parametrize("failure", ["predictions", "scheduler", "training_final", "batch_ids", "missing_microbatch"])
def test_repair_must_match_beyond_first_diagnosis(repair_case, failure):
    ref, changed, repaired = repair_case
    if failure == "predictions":
        repaired["predictions"] = None
    elif failure == "scheduler":
        repaired["final"]["scheduler"] = DIFFERENT
    elif failure == "training_final":
        repaired["training_final"]["model"] = DIFFERENT
    elif failure == "batch_ids":
        repaired["steps"][0]["microbatches"][1]["batch_ids"] = [1, 2]
    else:
        repaired["steps"][0]["microbatches"].pop()
    assert not verify_fix(ref, changed, repaired)["passed"]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("training_end_step", 15, "final training step"),
    ("training_started_after_step", 11, "every step"),
    ("environment", {"device": "cuda"}, "same recorded model class"),
])
def test_verification_rejects_unobserved_or_unaligned_scope(repair_case, field, value, message):
    ref, changed, repaired = repair_case
    repaired[field] = value
    with pytest.raises(ValueError, match=message):
        verify_fix(ref, changed, repaired)


def test_cli_exit_codes_distinguish_match_failure_and_incompatible_trace(repair_case, tmp_path, monkeypatch, capsys):
    paths = []
    for name, trace in zip(("reference", "changed", "repaired"), repair_case, strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(trace), encoding="utf-8")
        paths.append(str(path))
    reference, changed, repaired = paths
    monkeypatch.setattr(sys, "argv", ["trainer_trace", reference, changed, "--repaired", repaired, "--json"])
    main()
    assert json.loads(capsys.readouterr().out)["passed"]

    monkeypatch.setattr(sys, "argv", ["trainer_trace", reference, changed, "--repaired", changed])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "Fix verification: FAIL" in capsys.readouterr().out

    incompatible = tmp_path / "incompatible.json"
    incompatible.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["trainer_trace", reference, changed, "--repaired", str(incompatible)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
