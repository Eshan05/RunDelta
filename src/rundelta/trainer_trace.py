"""Capture and compare Hugging Face Trainer runs without owning their training loop."""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
from math import isfinite
from pathlib import Path

from .resume import digest
from .trainer_diagnosis import CAUSES, infer_cause, with_intervention

FORMAT = "rundelta.trainer.v1"
INITIAL = ("model", "optimizer")
FINAL = ("model", "optimizer", "scheduler")
MICROBATCH = ("batch_data", "logits", "loss")
UPDATE = ("gradients", "optimizer_state", "learning_rate", "update")
TRAIN_RETURN = "train_return"
NO_SCHEDULER = digest(None)
SHA256 = re.compile(r"[0-9a-f]{64}")
SINGLE = {"backend": "single", "precision": "no", "world_size": 1, "rank": 0}


def _execution(trace):
    mode = trace.get("execution", SINGLE)
    if (
        not isinstance(mode, Mapping) or mode.keys() != SINGLE.keys()
        or type(mode["world_size"]) is not int or type(mode["rank"]) is not int
    ):
        raise ValueError("invalid execution metadata")
    backend, precision, world, rank = (mode[key] for key in ("backend", "precision", "world_size", "rank"))
    if not (
        (backend == "single" and precision in ("no", "fp16") and world == 1 and rank == 0)
        or (backend == "ddp" and precision == "no" and world > 1 and 0 <= rank < world)
    ):
        raise ValueError("unsupported trace execution mode")
    return mode


class TrainerTrace:
    def __init__(self):
        self.data = {"format": FORMAT, "initial": None, "steps": [], "final": None, "predictions": None}

    def record_predictions(self, ids, predictions):
        """Record one str, int or bool per stable held-out ID; order need not match."""
        if self.data["final"] is None:
            raise ValueError("record predictions after trainer.train() finishes")
        if self.data["predictions"] is not None:
            raise ValueError("record only one held-out set per trace")
        records = {}
        for key, value in zip(ids, predictions, strict=True):
            if type(key) not in (str, int) or type(value) not in (str, int, bool):
                raise ValueError("predictions require string/integer IDs and scalar string/integer/boolean values")
            fingerprint = digest(key)
            if fingerprint in records:
                raise ValueError(f"duplicate held-out ID: {key!r}")
            records[fingerprint] = digest(value)
        if not records:
            raise ValueError("held-out predictions must not be empty")
        self.data["predictions"] = records


@contextmanager
def capture_trainer(trainer, path, *, steps=None, batch_ids=None, diagnostics=False, loss_probe=None):
    """Trace training; batch_ids can supply stable, non-sensitive sample IDs.

    A read-only loss_probe(inputs, logits, num_items_in_batch) returns
    (unreduced sum, microbatch targets, group targets), or None.
    """
    if steps is not None:
        if (
            not isinstance(steps, (tuple, list)) or len(steps) != 2
            or any(type(step) is not int for step in steps) or not 1 <= steps[0] <= steps[1]
        ):
            raise ValueError("steps must be an inclusive pair of positive optimizer-step numbers")
        steps = tuple(steps)

    import torch
    import transformers
    from transformers import TrainerCallback

    args, accelerator = trainer.args, trainer.accelerator
    world = args.world_size
    if trainer.is_deepspeed_enabled or trainer.is_fsdp_enabled:
        raise ValueError("Trainer capture does not support DeepSpeed or FSDP sharded state")
    precision = accelerator.mixed_precision
    mode = dict(SINGLE, precision=precision)
    path = Path(path)
    scaler = None
    if world != 1:
        if (
            precision != "no" or args.device.type != "cpu"
            or accelerator.distributed_type.name != "MULTI_CPU" or not torch.distributed.is_initialized()
            or torch.distributed.get_backend() != "gloo"
        ):
            raise ValueError("Multiprocess capture requires CPU DDP with Gloo and no mixed precision")
        if loss_probe is not None:
            raise ValueError("Loss probes are not supported for multiprocess capture")
        rank = torch.distributed.get_rank()
        if torch.distributed.get_world_size() != world:
            raise ValueError("Trainer world size does not match the process group")
        mode.update(backend="ddp", world_size=world, rank=rank)
        path = path.with_name(f"{path.stem}.rank{rank}{path.suffix}")
    elif precision != "no":
        if (
            precision != "fp16" or args.device.type != "cuda"
            or accelerator.scaler is None or not accelerator.scaler.is_enabled()
        ):
            raise ValueError("Mixed precision capture requires single-process CUDA FP16 with GradScaler")
        scaler = accelerator.scaler
    if path.exists():
        raise FileExistsError(f"trace already exists: {path}")
    trace = TrainerTrace()
    data = trace.data
    data["execution"] = mode
    data["capture_window"] = list(steps) if steps else None
    data["environment"] = {
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "device": str(args.device), "model": type(trainer.model).__name__,
    }
    data["data_order"] = {name: getattr(args, name) for name in ("seed", "data_seed", "ignore_data_skip")}

    def capture_entry(model, optimizer):
        state = optimizer.state_dict()["state"]
        data["initial"] = {"model": digest(model.state_dict()), "optimizer": digest(state)}
        if scaler is not None:
            data["initial"]["scaler"] = digest(scaler.state_dict())
        if diagnostics:
            data["entry_evidence"] = {"optimizer_entries": len(state)}

    def final_state(model, optimizer, lr_scheduler):
        state = {
            "model": digest(model.state_dict()),
            "optimizer": digest(optimizer.state_dict()),
            "scheduler": digest(lr_scheduler.state_dict()) if lr_scheduler is not None else NO_SCHEDULER,
        }
        if scaler is not None:
            state["scaler"] = digest(scaler.state_dict())
        return state

    class Observer(TrainerCallback):
        active = False
        step = None
        window_final = None

        def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
            if "first_step" in data:
                raise ValueError("capture one training run per trace")
            if scaler is not None:
                inner = getattr(optimizer, "optimizer", None)
                if (
                    type(inner) is not torch.optim.AdamW or getattr(optimizer, "scaler", None) is not scaler
                    or any(group.get("fused") for group in inner.param_groups)
                ):
                    raise ValueError("CUDA FP16 tracing requires the unfused Trainer optimizer (optim='adamw_torch')")
            if steps and steps[0] <= state.global_step:
                raise ValueError("capture window must begin after the checkpoint's completed steps")
            data["training_started_after_step"] = state.global_step
            data["first_step"] = steps[0] if steps else state.global_step + 1
            if not steps:
                capture_entry(model, optimizer)
            self.active = True

        def on_step_begin(self, args, state, control, model, optimizer, **kwargs):
            step = state.global_step + 1
            if steps and not steps[0] <= step <= steps[1]:
                return
            if steps and step == steps[0]:
                capture_entry(model, optimizer)
            self.step = {"step": step, "microbatches": []}

        def on_pre_optimizer_step(self, args, state, control, model, optimizer, lr_scheduler=None, **kwargs):
            if self.step is None:
                return
            states = optimizer.state_dict()["state"]
            rates = [group["lr"] for group in optimizer.param_groups]
            self.step.update(
                gradients=digest({name: parameter.grad for name, parameter in model.named_parameters()}),
                optimizer_state=digest(states),
                learning_rate=digest(rates),
            )
            if diagnostics:
                schedule = lr_scheduler.state_dict() if lr_scheduler is not None else None
                self.step["evidence"] = {
                    "optimizer_entries": len(states), "learning_rates": [float(rate) for rate in rates],
                    "scheduler": digest(schedule) if schedule is not None else None,
                }

        def on_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            if self.step is not None:
                self.step["update"] = digest((model.state_dict(), optimizer.state_dict()))
                if scaler is not None:
                    self.step["optimizer_step_skipped"] = accelerator.optimizer_step_was_skipped
                    self.step["scaler"] = digest(scaler.state_dict())

        def on_step_end(self, args, state, control, model, optimizer, lr_scheduler, **kwargs):
            if self.step is None:
                return
            if self.step["step"] != state.global_step or not self.step["microbatches"] or "update" not in self.step:
                raise ValueError("Trainer did not emit a complete optimizer step")
            data["steps"].append(self.step)
            self.step = None
            if steps and state.global_step == steps[1]:
                self.window_final = final_state(model, optimizer, lr_scheduler)

        def on_train_end(self, args, state, control, **kwargs):
            self.active = False

    observer = Observer()
    original = trainer.compute_loss
    instance_override = "compute_loss" in vars(trainer)
    original_train = trainer.train
    train_override = "train" in vars(trainer)

    @wraps(original_train)
    def observe_train(*args, **kwargs):
        result = original_train(*args, **kwargs)
        observer.active = False
        end = trainer.state.global_step
        data["training_end_step"] = end
        if steps:
            if observer.window_final is None or len(data["steps"]) != steps[1] - steps[0] + 1:
                raise ValueError("training ended before completing the requested capture window")
            data["final"] = observer.window_final
        if not steps or steps[1] == end:
            # Callbacks registered after the observer have also finished now.
            state = final_state(trainer.model, trainer.optimizer, trainer.lr_scheduler)
            data["training_final"] = state
            data["training_final_source"] = TRAIN_RETURN
            if not steps:
                data["final"] = state
        return result

    def observe_loss(model, inputs, return_outputs=False, *args, **kwargs):
        if not observer.active or observer.step is None or not model.training:
            return original(model, inputs, return_outputs, *args, **kwargs)
        batch = digest(inputs)
        evidence = {}
        if batch_ids is not None:
            ids = list(batch_ids(inputs))
            if not ids or any(type(key) not in (str, int) for key in ids):
                raise ValueError("batch_ids must return non-empty string/integer identifiers")
            evidence["batch_ids"] = ids
        if diagnostics:
            rng = {"cpu": torch.get_rng_state()}
            if trainer.args.device.type == "cuda":
                rng["cuda"] = torch.cuda.get_rng_state(trainer.args.device)
            evidence["forward_rng"] = digest(rng)
            evidence["input_fields"] = {key: digest(value) for key, value in inputs.items()}
        probe_inputs = inputs.copy() if loss_probe is not None else None
        loss, outputs = original(model, inputs, True, *args, **kwargs)
        logits = outputs.get("logits") if isinstance(outputs, Mapping) else getattr(outputs, "logits", None)
        if logits is None:
            raise ValueError("Trainer capture requires model outputs with named logits")
        if loss_probe is not None:
            # Trainer's loss takes ownership of some input keys, such as labels.
            count = kwargs.get("num_items_in_batch", args[0] if args else None)
            with torch.no_grad():
                terms = loss_probe(probe_inputs, logits.detach(), count)
            if terms is not None:
                total, local, group = terms
                actual = float(loss.detach())
                if type(local) is not int or type(group) is not int:
                    raise ValueError("loss_probe must return integer target counts")
                total = float(total)
                if isfinite(total) and isfinite(actual):
                    evidence["loss_probe"] = {"sum": total, "returned": actual, "microbatch_targets": local,
                                              "group_targets": group}
        observer.step["microbatches"].append({
            "batch_data": batch, "logits": digest(logits), "loss": digest(loss), **evidence,
        })
        return (loss, outputs) if return_outputs else loss

    trainer.add_callback(observer)
    trainer.compute_loss = observe_loss
    trainer.train = observe_train
    try:
        yield trace
        if data["final"] is None or not data["steps"]:
            raise ValueError("no completed optimizer steps; call trainer.train() inside capture_trainer")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    finally:
        trainer.remove_callback(observer)
        if instance_override:
            trainer.compute_loss = original
        else:
            del trainer.compute_loss
        if train_override:
            trainer.train = original_train
        else:
            del trainer.train


def _check_hash(value, where):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"insufficient evidence: {where} is missing or not a SHA-256 fingerprint")


def _check_hashes(record, keys, where, *, legacy_scheduler=False):
    if not isinstance(record, Mapping):
        raise ValueError(f"insufficient evidence: {where} is not a measurement object")
    for key in keys:
        value = record.get(key)
        if legacy_scheduler and key == "scheduler" and key in record and value is None:
            continue
        _check_hash(value, f"{where}.{key}")


def _compare_final(left, right, keys):
    matches = {key: left[key] == right[key] for key in keys}
    matches["scheduler"] = (left["scheduler"] or NO_SCHEDULER) == (right["scheduler"] or NO_SCHEDULER)
    return matches


def _check(trace):
    if not isinstance(trace, dict) or trace.get("format") != FORMAT:
        raise ValueError(f"expected a {FORMAT} trace")
    if type(trace["first_step"]) is not int or trace["first_step"] < 1 or not trace["steps"]:
        raise ValueError("trace has no recorded optimizer steps")
    window = trace.get("capture_window")
    if window is not None and window != [trace["first_step"], trace["first_step"] + len(trace["steps"]) - 1]:
        raise ValueError("trace does not cover its declared window")
    legacy = trace.get("training_final_source") != TRAIN_RETURN
    mode = _execution(trace)
    fp16 = mode["precision"] == "fp16"
    extra = ("scaler",) if fp16 else ()
    _check_hashes(trace.get("initial"), INITIAL + extra, "initial")
    _check_hashes(trace.get("final"), FINAL + extra, "final", legacy_scheduler=legacy)
    if "training_final" in trace:
        _check_hashes(trace["training_final"], FINAL + extra, "training_final", legacy_scheduler=legacy)
    predictions = trace.get("predictions")
    if predictions is not None:
        if not isinstance(predictions, Mapping) or not predictions:
            raise ValueError("insufficient evidence: predictions must be a non-empty measurement object")
        for key, value in predictions.items():
            _check_hash(key, "held-out ID")
            _check_hash(value, f"prediction for held-out ID {key}")
    for index, step in enumerate(trace["steps"], start=trace["first_step"]):
        if type(step["step"]) is not int or step["step"] != index or not step["microbatches"]:
            raise ValueError("trace has missing or out-of-order steps")
        _check_hashes(step, UPDATE, f"step {index}")
        if fp16:
            _check_hash(step.get("scaler"), f"step {index}.scaler")
            if type(step.get("optimizer_step_skipped")) is not bool:
                raise ValueError(f"insufficient evidence: step {index}.optimizer_step_skipped must be boolean")
        elif "scaler" in step or "optimizer_step_skipped" in step:
            raise ValueError(f"inconsistent precision metadata at step {index}")
        if "evidence" in step:
            evidence = step["evidence"]
            if not isinstance(evidence, Mapping):
                raise ValueError(f"insufficient evidence: step {index} evidence is not a measurement object")
            schedule = evidence.get("scheduler")
            if schedule is not None:
                _check_hash(schedule, f"step {index} scheduler evidence")
        for number, batch in enumerate(step["microbatches"], start=1):
            where = f"step {index} microbatch {number}"
            _check_hashes(batch, MICROBATCH, where)
            if "forward_rng" in batch:
                _check_hash(batch["forward_rng"], f"{where}.forward_rng")
            if "input_fields" in batch:
                fields = batch["input_fields"]
                if not isinstance(fields, Mapping):
                    raise ValueError(f"insufficient evidence: {where}.input_fields is not a measurement object")
                _check_hashes(fields, fields, f"{where}.input_fields")
    return mode


def compare(reference, candidate):
    """Compare the common chronological prefix and independently compare held-out results."""
    mode, other_mode = (_check(trace) for trace in (reference, candidate))
    if mode != other_mode:
        raise ValueError("traces must use the same backend, precision, world size and rank")
    fp16 = mode["precision"] == "fp16"
    extra = ("scaler",) if fp16 else ()
    update_keys = UPDATE[:-1] + ("optimizer_step_skipped", "update", "scaler") if fp16 else UPDATE
    window = reference.get("capture_window")
    if window != candidate.get("capture_window"):
        raise ValueError("traces must use the same capture window (or both capture the full run)")
    start = reference["first_step"]
    if start != candidate["first_step"]:
        raise ValueError("traces begin at different optimizer steps; start both from the same step")
    left, right = reference["steps"], candidate["steps"]
    checked = 0
    matched = []
    initial_matches = {key: reference["initial"][key] == candidate["initial"][key] for key in INITIAL + extra}
    first = next((
        {"step": start - 1, "stage": f"initial_{key}"}
        for key, match in initial_matches.items() if not match
    ), None)
    if first is None:
        for a, b in zip(left, right):
            step = {"step": a["step"]}
            matched = []
            for index, (am, bm) in enumerate(zip(a["microbatches"], b["microbatches"]), start=1):
                for stage in MICROBATCH:
                    if am[stage] != bm[stage]:
                        first = step | {"microbatch": index, "stage": stage}
                        break
                    matched.append(f"microbatch {index} {stage}")
                if first:
                    break
            if not first and len(a["microbatches"]) != len(b["microbatches"]):
                first = step | {"stage": "microbatch_count"}
            if first:
                break
            for stage in update_keys:
                if a[stage] != b[stage]:
                    first = step | {"stage": stage}
                    break
                matched.append(stage)
            if first:
                break
            checked += 1
        else:
            matched = []
            if len(left) != len(right):
                first = {"step": start + checked, "stage": "trace_length"}
    final_keys = FINAL + extra
    final_matches = _compare_final(reference["final"], candidate["final"], final_keys)
    if first is None:
        first = next((
            {"step": start + checked - 1, "stage": f"final_{key}"}
            for key, match in final_matches.items() if not match
        ), None)
    a, b = reference.get("predictions"), candidate.get("predictions")
    if a is None or b is None:
        predictions = {"status": "not recorded in both runs"}
    elif a.keys() != b.keys():
        predictions = {"status": "different held-out IDs"}
    else:
        predictions = {"status": "compared", "changed": sum(a[key] != b[key] for key in a), "total": len(a)}
    result = {
        "first": first, "capture_window": window, "matching_prefix": checked, "step_counts": [len(left), len(right)],
        "matched_before_difference": matched, "predictions": predictions,
        "initial_matches": initial_matches, "final_matches": final_matches,
    }
    end = reference.get("training_end_step")
    if type(end) is int and end == candidate.get("training_end_step") == left[-1]["step"] == right[-1]["step"]:
        a, b = (trace.get("training_final", {}) for trace in (reference, candidate))
        if set(a) == set(b) == set(final_keys):
            result["training_final_matches"] = _compare_final(a, b, final_keys)
            result["training_final_after_callbacks"] = all(
                trace.get("training_final_source") == TRAIN_RETURN for trace in (reference, candidate)
            )
    if "execution" in reference or "execution" in candidate:
        result["execution"] = mode
    return result


def describe(result):
    lines = []
    mode = result.get("execution")
    if mode:
        precision = "no mixed precision" if mode["precision"] == "no" else mode["precision"].upper()
        backend = "Single process" if mode["backend"] == "single" else f"DDP rank {mode['rank']} of {mode['world_size']} ranks"
        lines.append(f"Execution: {backend}, {precision}.")
    window = result["capture_window"]
    first = result["first"]
    if window:
        lines.append(f"Captured optimizer steps {window[0]}-{window[1]} (inclusive). Steps outside this window were not observed.")
    if first is None:
        lines.append("No recorded training difference in the captured window." if window else "No recorded training difference.")
    elif window and first["stage"].startswith("initial_"):
        field = first["stage"].removeprefix("initial_")
        lines.append(f"Window entry state already differs: {field}, before step {window[0]}. Earlier cause not observed.")
    elif first["stage"].startswith("final_"):
        field = first["stage"].removeprefix("final_")
        boundary = "Window exit" if window else "End-of-run"
        lines.append(f"{boundary} state first differs after step {first['step']}: {field}.")
    else:
        microbatch = f", microbatch {first['microbatch']}" if "microbatch" in first else ""
        scope = " in the captured window" if window else ""
        lines.append(f"First difference{scope}: step {first['step']}{microbatch}, {first['stage']}.")
    counts = " vs ".join(str(count) for count in result["step_counts"])
    lines.append(f"Optimizer steps: {counts} recorded; {result['matching_prefix']} match from the start.")
    if result["matched_before_difference"]:
        lines.append("Still matched on that step: " + ", ".join(result["matched_before_difference"]) + ".")
    for boundary in ("initial", "final"):
        matches = ", ".join(
            f"{name}: {'matches' if value else 'differs'}" for name, value in result[f"{boundary}_matches"].items()
        )
        scope = " captured" if window else ""
        lines.append(f"{boundary.capitalize()}{scope} state: {matches}.")
    if "training_final_matches" in result:
        end = ", ".join(f"{name}: {'matches' if match else 'differs'}"
                        for name, match in result["training_final_matches"].items())
        lines.append(f"End-of-training state: {end}.")
        if not result.get("training_final_after_callbacks"):
            lines.append("Legacy end state may precede callbacks; recapture before verifying a repair.")
    outcome = result["predictions"]
    if outcome["status"] == "compared":
        lines.append(f"Held-out predictions changed: {outcome['changed']}/{outcome['total']}.")
    else:
        lines.append(f"Held-out predictions not compared: {outcome['status']}.")
    return "\n".join(lines)


def verify_fix(reference, changed, repaired, *, intervention=None):
    """Verify exact repair of observed training, final state and held-out predictions."""
    mode = _execution(reference)
    if mode["backend"] != "single":
        raise ValueError("repair verification requires a single-process trace; DDP comparison is rank-local")
    final_keys = set(FINAL + (("scaler",) if mode["precision"] == "fp16" else ()))
    before, after = (compare(reference, other) for other in (changed, repaired))
    start = reference["first_step"]
    for name, trace in (("reference", reference), ("changed", changed), ("repaired", repaired)):
        begin, end = (trace.get(key) for key in ("training_started_after_step", "training_end_step"))
        if type(begin) is not int or type(end) is not int:
            raise ValueError("verification requires training boundaries; capture fresh traces")
        if not 0 <= begin < start or end != trace["steps"][-1]["step"]:
            raise ValueError(f"{name} trace must include the final training step and a valid start")
        if end != reference["training_end_step"]:
            raise ValueError("verification requires the same final optimizer step")
        if name != "reference" and begin != start - 1:
            raise ValueError(f"{name} trace must cover every step from its training or resume boundary")
        if not trace.get("environment") or trace["environment"] != reference.get("environment"):
            raise ValueError("verification requires the same recorded model class, device and software versions")
        if set(trace["final"]) != final_keys:
            raise ValueError(f"{name} trace must contain the required final measurements")
        if set(trace.get("training_final", {})) != final_keys:
            raise ValueError(f"{name} trace must include end-of-training state; capture fresh traces")
        if trace.get("training_final_source") != TRAIN_RETURN:
            raise ValueError(f"{name} trace has no post-callback final state; capture fresh traces")

    checks = {
        "Training divergence observed in the changed run": (
            before["first"] is not None or not all(before["training_final_matches"].values())
        ),
        "Repaired captured training matches": after["first"] is None,
        "Repaired end-of-training state matches": all(after["training_final_matches"].values()),
        "Same held-out IDs across all three runs": all(
            result["predictions"]["status"] == "compared" and result["predictions"]["total"] > 0
            for result in (before, after)
        ),
        "Repaired held-out predictions match": (
            after["predictions"]["status"] == "compared" and after["predictions"]["changed"] == 0
        ),
    }
    ref_ids, repaired_ids = (
        [[batch.get("batch_ids") for batch in step["microbatches"]] for step in trace["steps"]]
        for trace in (reference, repaired)
    )
    if any(ids is not None for run in (ref_ids, repaired_ids) for step in run for ids in step):
        checks["Repaired batch identifiers match"] = ref_ids == repaired_ids
    evidence = {}
    first = before["first"]
    if first and first["stage"] == "batch_data":
        index, microbatch = first["step"] - start, first["microbatch"] - 1
        evidence["first_batch"] = {}
        for name, trace in (("reference", reference), ("changed", changed), ("repaired", repaired)):
            batches = trace["steps"][index]["microbatches"]
            evidence["first_batch"][name] = batches[microbatch].get("batch_ids") if microbatch < len(batches) else None
    evidence["data_order"] = {
        name: trace.get("data_order") for name, trace in
        (("reference", reference), ("changed", changed), ("repaired", repaired))
    }
    passed = all(checks.values())
    diagnosis = with_intervention(infer_cause(reference, changed, before), reference, repaired, passed, intervention)
    return {
        "passed": passed, "checks": checks, "changed": before, "repaired": after,
        "evidence": evidence, "diagnosis": diagnosis,
    }


def describe_verification(result):
    lines = [
        f"Fix verification: {'PASS' if result['passed'] else 'FAIL'}",
        "", "Changed run:", describe(result["changed"]),
    ]
    evidence = result["evidence"]
    if "first_batch" in evidence:
        lines.append("Recorded identifiers at the first differing batch:")
        for name, ids in evidence["first_batch"].items():
            lines.append(f"  {name}: {json.dumps(ids) if ids is not None else 'not recorded'}")
    if all(config is not None for config in evidence["data_order"].values()):
        lines.append("Recorded data-order settings (context, not proof of cause on their own):")
        for name, config in evidence["data_order"].items():
            lines.append(f"  {name}: " + ", ".join(f"{key}={value}" for key, value in config.items()))
    lines.extend(["", "Repaired run:", describe(result["repaired"]), "", "Required checks:"])
    lines.extend(f"  {'PASS' if passed else 'FAIL'}: {name}" for name, passed in result["checks"].items())
    lines.extend(["", describe_diagnosis(result["diagnosis"])])
    return "\n".join(lines)


def describe_diagnosis(diagnosis):
    title = diagnosis["status"].replace("_", " ")
    cause = diagnosis["cause"]
    if cause:
        title += f" ({cause.replace('_', ' ')})"
    lines = [f"Cause assessment: {title}.", *diagnosis["reasons"]]
    if "confirmation" in diagnosis:
        lines.append(diagnosis["confirmation"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repaired", type=Path, help="verify a repair against the reference and changed run")
    parser.add_argument("--diagnose", action="store_true", help="report evidence and a cause hypothesis")
    parser.add_argument("--intervention", choices=CAUSES,
                        help="with --repaired, declare the one component you changed to test the hypothesis")
    parser.add_argument("--json", action="store_true", help="emit a machine-readable comparison")
    args = parser.parse_args()
    if args.intervention and not args.repaired:
        parser.error("--intervention requires --repaired")
    try:
        paths = (args.reference, args.candidate) + ((args.repaired,) if args.repaired else ())
        traces = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if args.repaired:
            result = verify_fix(*traces, intervention=args.intervention)
        else:
            result = compare(*traces)
            if args.diagnose:
                result["diagnosis"] = infer_cause(*traces, result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot compare traces: {error}\n")
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.repaired:
        print(describe_verification(result))
    else:
        print(describe(result))
        if args.diagnose:
            print("\n" + describe_diagnosis(result["diagnosis"]))
    if args.repaired and not result["passed"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
