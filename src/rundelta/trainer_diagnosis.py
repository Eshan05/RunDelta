"""Interpret observed Trainer differences without treating a hypothesis as a repair."""
from __future__ import annotations

from math import isclose, isfinite

CAUSES = ("sampling", "input_preparation", "forward_rng", "loss_normalization", "optimizer_state", "scheduler")


def _loss_divisor(evidence):
    if not isinstance(evidence, dict):
        return None
    total, actual = (evidence.get(key) for key in ("sum", "returned"))
    local, group = (evidence.get(key) for key in ("microbatch_targets", "group_targets"))
    if type(local) is not int or type(group) is not int or not 0 < local < group:
        return None
    if any(type(value) not in (int, float) or not isfinite(value) for value in (total, actual)):
        return None
    matches = [n for n in (local, group) if isclose(total / n, actual, rel_tol=1e-6, abs_tol=1e-8)]
    return matches[0] if len(matches) == 1 else None


def value_at(trace, path):
    try:
        for key in path:
            trace = trace[key]
        return trace
    except (KeyError, IndexError, TypeError):
        return None


def _complete_loss_group(trace, step, expected):
    batches = value_at(trace, (*step, "microbatches")) or []
    counts = []
    for batch in batches:
        terms = batch.get("loss_probe")
        if not isinstance(terms, dict) or terms.get("group_targets") != expected:
            return False
        count = terms.get("microbatch_targets")
        if type(count) is not int or count < 0:
            return False
        counts.append(count)
    return sum(counts) == expected


def infer_cause(reference, changed, comparison):
    """Return the cause category supported by the recorded discriminating evidence, if any."""
    first = comparison["first"]
    result = {"status": "unknown", "cause": None, "reasons": [], "measurements": []}

    def suspect(cause, reason, *paths):
        result.update(status="suspected", cause=cause, reasons=[reason], measurements=[
            {"path": list(path), "reference": value_at(reference, path), "changed": value_at(changed, path)}
            for path in paths
        ])
        return result

    def different(path):
        left, right = value_at(reference, path), value_at(changed, path)
        return left is not None and right is not None and left != right

    if first is None:
        if not all(comparison.get("training_final_matches", {}).values()):
            result["reasons"] = ["Only the end-of-training state differed; the change was not localized within training."]
        else:
            result.update(status="no_difference", reasons=["No recorded training difference to diagnose."])
        return result
    stage = first["stage"]
    index = first["step"] - reference["first_step"]
    step = ("steps", index)
    if "microbatch" in first:
        batch = (*step, "microbatches", first["microbatch"] - 1)
    if stage == "batch_data":
        ids = (*batch, "batch_ids")
        fields = (*batch, "input_fields")
        left, right = value_at(reference, ids), value_at(changed, ids)
        if left and right and different(ids):
            return suspect("sampling", f"The prepared batch had different ordered sample IDs: {left} vs {right}.", ids)
        if left and left == right and different(fields):
            a, b = value_at(reference, fields), value_at(changed, fields)
            changed_fields = sorted(key for key in a.keys() | b.keys() if a.get(key) != b.get(key))
            return suspect("input_preparation", "Sample IDs matched, but prepared fields differed: "
                           + ", ".join(changed_fields) + ".", ids, fields)
        result["reasons"] = ["The batch fingerprint differed, but the trace cannot distinguish sample selection from preparation."]
    elif stage == "logits":
        rng = (*batch, "forward_rng")
        same_environment = reference.get("environment") and reference["environment"] == changed.get("environment")
        if same_environment and different(rng):
            return suspect("forward_rng", "The batch matched but the recorded Torch RNG state differed before the forward call.", rng)
        result["reasons"] = ["The batch matched but logits differed. No comparable change in the recorded pre-forward RNG explains it."]
    elif stage == "loss":
        path = (*batch, "loss_probe")
        left, right = value_at(reference, path), value_at(changed, path)
        left_divisor, right_divisor = map(_loss_divisor, (left, right))
        if (left_divisor is not None and right_divisor is not None and left_divisor != right_divisor
                and all(left[key] == right[key] for key in ("sum", "microbatch_targets", "group_targets"))
                and all(_complete_loss_group(trace, step, left["group_targets"]) for trace in (reference, changed))):
            group = value_at(reference, (*step, "microbatches"))
            probe_paths = [(*step, "microbatches", i, "loss_probe") for i in range(len(group))]
            return suspect("loss_normalization", "Inputs and logits matched. The recorded loss sum and target counts "
                           f"also matched, but the reported losses fit different divisors: {left_divisor} vs "
                           f"{right_divisor} targets.", *probe_paths)
        result["reasons"] = ["The loss differed; no comparable loss probe isolates a change in normalization."]
    elif stage == "initial_optimizer":
        entries = ("entry_evidence", "optimizer_entries")
        reason = "The model matched at entry, but the optimizer state already differed."
        paths = [("initial", "optimizer")]
        if different(entries):
            reason += f" Recorded state entries: {value_at(reference, entries)} vs {value_at(changed, entries)}."
            paths.append(entries)
        return suspect("optimizer_state", reason, *paths)
    elif stage == "optimizer_state":
        return suspect("optimizer_state", "The recorded gradients matched before the optimizer state differed.",
                       (*step, "optimizer_state"))
    elif stage == "learning_rate":
        rate = (*step, "evidence", "learning_rates")
        rates = (value_at(reference, rate), value_at(changed, rate))
        for j in range(index + 1):
            schedule = ("steps", j, "evidence", "scheduler")
            if different(schedule):
                return suspect("scheduler", f"Learning rates differed at step {first['step']}: {rates[0]} vs {rates[1]}. A scheduler-state "
                               f"mismatch was recorded at step {reference['steps'][j]['step']}.", schedule, rate)
        result["reasons"] = ["The learning rate differed, but the trace does not identify what changed it."]
    else:
        result["reasons"] = [f"The first difference was {stage}; there is not enough recorded evidence to attribute it."]
    return result


def with_intervention(diagnosis, reference, repaired, passed, intervention):
    """Credit a controlled replay only when its stated intervention and evidence agree."""
    if intervention is None:
        return diagnosis
    if intervention not in CAUSES:
        raise ValueError(f"unknown intervention: {intervention}")
    result = {**diagnosis, "declared_intervention": intervention}
    if not passed:
        result["confirmation"] = "The repair did not pass the trace checks."
    elif diagnosis["cause"] != intervention:
        result["confirmation"] = "The declared intervention was not supported by the recorded cause evidence."
    elif not diagnosis["measurements"] or not all(
        item["reference"] is not None and value_at(repaired, item["path"]) == value_at(reference, item["path"])
        for item in diagnosis["measurements"]
    ):
        result["confirmation"] = "The repair passed the trace checks but did not restore all recorded cause evidence."
    else:
        result.update(
            status="confirmed_on_replay",
            confirmation="The repair passed and restored the recorded cause evidence under the declared single change.",
        )
    return result
