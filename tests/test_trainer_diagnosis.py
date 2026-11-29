from copy import deepcopy

from rundelta.trainer_diagnosis import infer_cause, with_intervention


def traces(stage):
    trace = {
        "first_step": 5, "environment": {"device": "cpu"},
        "steps": [{
            "step": 5, "microbatches": [{
                "batch_ids": ["row-1"], "input_fields": {"input_ids": "tokens", "labels": "label"},
                "forward_rng": "original",
            }],
        }],
    }
    first = {"step": 5, "microbatch": 1, "stage": stage}
    return trace, deepcopy(trace), {"first": first}


def test_matching_ids_distinguish_prepared_fields_from_sampling():
    ref, changed, comparison = traces("batch_data")
    batch = changed["steps"][0]["microbatches"][0]
    batch["input_fields"]["labels"] = "changed label"
    classified = infer_cause(ref, changed, comparison)
    assert classified["cause"] == "input_preparation"
    assert "labels" in classified["reasons"][0]

    batch["batch_ids"] = ["row-2"]
    assert infer_cause(ref, changed, comparison)["cause"] == "sampling"
    del batch["batch_ids"]
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"


def test_forward_rng_change_is_only_a_hypothesis_until_replay():
    ref, changed, comparison = traces("logits")
    batch = changed["steps"][0]["microbatches"][0]
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"
    batch["forward_rng"] = "changed"
    diagnosis = infer_cause(ref, changed, comparison)
    assert diagnosis["status"] == "suspected"
    for repaired, passed, intervention in [
        (ref, False, "forward_rng"), (ref, True, "sampling"), (changed, True, "forward_rng"),
    ]:
        assert with_intervention(diagnosis, ref, repaired, passed, intervention)["status"] == "suspected"
    assert with_intervention(diagnosis, ref, ref, True, "forward_rng")["status"] == "confirmed_on_replay"
    changed["environment"]["device"] = "cuda"
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"


def test_lr_alone_is_not_evidence_of_scheduler_failure():
    ref, changed, comparison = traces("learning_rate")
    ref["steps"][0]["evidence"] = {"learning_rates": [0.05], "scheduler": "same"}
    changed["steps"][0]["evidence"] = {"learning_rates": [0.04], "scheduler": "same"}
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"
    changed["steps"][0]["evidence"]["scheduler"] = "changed"
    assert infer_cause(ref, changed, comparison)["cause"] == "scheduler"


def test_final_only_divergence_is_not_diagnosed():
    result = infer_cause({}, {}, {"first": None, "training_final_matches": {"model": False}})
    assert result["status"] == "unknown" and result["cause"] is None


def test_loss_normalization_requires_same_terms_and_two_measured_divisors():
    ref, changed, comparison = traces("loss")
    left = ref["steps"][0]["microbatches"][0]
    right = changed["steps"][0]["microbatches"][0]
    left["loss_probe"] = {"sum": 20.0, "returned": 2.0, "microbatch_targets": 4, "group_targets": 10}
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"
    right["loss_probe"] = left["loss_probe"] | {"returned": 5.0}
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"
    for trace in (ref, changed):
        trace["steps"][0]["microbatches"].append({"loss_probe": {"microbatch_targets": 6, "group_targets": 10}})
    diagnosis = infer_cause(ref, changed, comparison)
    assert diagnosis["cause"] == "loss_normalization"
    assert with_intervention(diagnosis, ref, ref, True, "loss_normalization")["status"] == "confirmed_on_replay"
    assert with_intervention(diagnosis, ref, changed, True, "loss_normalization")["status"] == "suspected"
    incomplete = deepcopy(ref)
    del incomplete["steps"][0]["microbatches"][1]["loss_probe"]
    assert with_intervention(diagnosis, ref, incomplete, True, "loss_normalization")["status"] == "suspected"
    for update in ({"sum": 24.0, "returned": 6.0}, {"returned": 6.0},
                   {"group_targets": 4}, {"returned": float("inf")}):
        right["loss_probe"] = left["loss_probe"] | {"returned": 5.0} | update
        assert infer_cause(ref, changed, comparison)["status"] == "unknown"
    right["loss_probe"] = left["loss_probe"] | {"returned": 5.0}
    changed["steps"][0]["microbatches"][1]["loss_probe"]["microbatch_targets"] = 5
    assert infer_cause(ref, changed, comparison)["status"] == "unknown"
