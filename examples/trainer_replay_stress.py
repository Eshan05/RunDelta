"""Stress Trainer diagnosis with pretrained BERT and held-out SST-2 sentences."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

from rundelta.resume import digest
from rundelta.trainer_diagnosis import infer_cause
from rundelta.trainer_trace import capture_trainer, compare, verify_fix

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
BOUNDARY, LATE_STEP, END = 8, 14, 20
CHECKPOINT = f"checkpoint-{BOUNDARY}"
SETTINGS = {"ignore_data_skip": False, "flip_labels": False, "dropout_rate": None, "mutate_on_end": False}
SETTING_REPAIRS = {"sampler": "ignore_data_skip", "labels": "flip_labels", "hidden_dropout": "dropout_rate",
                   "end_callback": "mutate_on_end"}
CHECKPOINT_REPAIRS = {"rng": "rng_state.pth", "adam": "optimizer.pt", "scheduler": "scheduler.pt"}


def read_settings(setup):
    return json.loads((setup / "run.json").read_text(encoding="utf-8"))


def write_settings(setup, settings):
    (setup / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fault_setup(checkpoint, target, arm, seed, device):
    shutil.copytree(checkpoint, target / CHECKPOINT)
    settings = SETTINGS.copy()
    if arm in {"sampler", "compound"}:
        settings["ignore_data_skip"] = True
    if arm in {"labels", "compound"}:
        settings["flip_labels"] = True
    if arm == "hidden_dropout":
        settings["dropout_rate"] = 0.35
    if arm == "end_callback":
        settings["mutate_on_end"] = True
    write_settings(target, settings)
    if arm in CHECKPOINT_REPAIRS:
        artifact = target / CHECKPOINT / CHECKPOINT_REPAIRS[arm]
        # This is the locally generated checkpoint; the RNG file includes NumPy objects.
        payload = torch.load(artifact, map_location="cpu", weights_only=arm != "rng")
        if arm == "rng":
            payload[device] = torch.Generator(device=device).manual_seed(seed + 1000).get_state()
        elif arm == "adam":
            payload["state"] = {}
        else:
            payload["last_epoch"] -= 1
        torch.save(payload, artifact)


def repair_setup(faulty, target, backup, arm):
    shutil.copytree(faulty, target)
    changed_setting = SETTING_REPAIRS.get(arm)
    if changed_setting is not None:
        settings = read_settings(target)
        settings[changed_setting] = SETTINGS[changed_setting]
        write_settings(target, settings)
        artifact = Path("run.json")
    else:
        filename = CHECKPOINT_REPAIRS[arm]
        artifact = Path(CHECKPOINT) / filename
        shutil.copyfile(backup / filename, target / artifact)
    before = checksum(faulty / artifact)
    after = checksum(target / artifact)
    differences = {path.relative_to(faulty) for path in faulty.rglob("*")
                   if path.is_file() and checksum(path) != checksum(target / path.relative_to(faulty))}
    if differences != {artifact}:
        raise AssertionError(f"expected only {artifact} to change, got {differences}")
    if changed_setting is not None:
        old, new = read_settings(faulty), read_settings(target)
        if {key for key in old if old[key] != new[key]} != {changed_setting}:
            raise AssertionError(f"the repair must change only {changed_setting}")
    return {"faulty_setup": faulty.name, "repaired_setup": target.name, "artifact": artifact.as_posix(),
            "setting": changed_setting, "before_sha256": before, "after_sha256": after}


def run(data, output, seed, device, from_setup=None):
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def read(split):
        with (data / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        texts = [row["sentence"] for row in rows]
        encoded = tokenizer(texts, max_length=64, padding="max_length", truncation=True)
        return [
            {**{field: values[i] for field, values in encoded.items()}, "labels": int(row["label"]), "sample_id": i}
            for i, row in enumerate(rows)
        ], texts

    train_data, _ = read("train")
    held_out, held_out_ids = read("validation")

    class PilotTrainer(Trainer):
        def _prepare_inputs(self, inputs):
            inputs = super()._prepare_inputs(inputs)
            if self.is_in_train and self.state.global_step == LATE_STEP - 1:
                self.late_batches += 1
                if self.late_batches == 2 and self.flip_labels:
                    inputs["labels"] = 1 - inputs["labels"]
            return inputs

        def compute_loss(self, model, inputs, *args, **kwargs):
            return super().compute_loss(model, {k: v for k, v in inputs.items() if k != "sample_id"}, *args, **kwargs)

    checkpoint = output / "reference" / CHECKPOINT

    class MutateOnEnd(TrainerCallback):
        def on_train_end(self, args, state, control, model, **kwargs):
            with torch.no_grad():
                model.classifier.bias[0] += 0.125

    def train(arm, *, resume=True, instrument=True, setup=None):
        print(f"{device} seed {seed}: {arm}", flush=True)
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager", num_labels=2,
        )
        settings = read_settings(setup) if setup is not None else SETTINGS
        if settings["dropout_rate"] is not None:
            model.dropout.p = settings["dropout_rate"]
        args = TrainingArguments(
            output_dir=str(output / arm), use_cpu=device == "cpu", full_determinism=True, tf32=False,
            seed=seed, data_seed=seed, max_steps=END, gradient_accumulation_steps=2,
            per_device_train_batch_size=4, per_device_eval_batch_size=8,
            optim="adamw_torch", learning_rate=5e-4, lr_scheduler_type="linear",
            ignore_data_skip=settings["ignore_data_skip"], remove_unused_columns=False,
            save_strategy="steps" if arm == "reference" else "no", save_steps=BOUNDARY,
            dataloader_pin_memory=False, logging_strategy="no", disable_tqdm=True, report_to="none",
        )
        trainer = PilotTrainer(model=model, args=args, train_dataset=train_data)
        trainer.flip_labels, trainer.late_batches = settings["flip_labels"], 0
        if settings["mutate_on_end"]:
            trainer.add_callback(MutateOnEnd())

        def predict():
            return trainer.predict(held_out).predictions.argmax(axis=-1).tolist()

        source = str(setup / CHECKPOINT if setup is not None else checkpoint) if resume else None
        if not instrument:
            trainer.train(resume_from_checkpoint=source)
            return {
                "model": digest(model.state_dict()), "optimizer": digest(trainer.optimizer.state_dict()),
                "scheduler": digest(trainer.lr_scheduler.state_dict()),
                "predictions": dict(zip(map(digest, held_out_ids), map(digest, predict()), strict=True)),
            }
        with capture_trainer(trainer, output / f"{arm}.json", steps=(BOUNDARY + 1, END), diagnostics=True,
                             batch_ids=lambda inputs: inputs["sample_id"].tolist()) as trace:
            trainer.train(resume_from_checkpoint=source)
            trace.record_predictions(held_out_ids, predict())
        return trace.data

    if from_setup is not None:
        train("replay", setup=from_setup)
        return True

    reference = train("reference", resume=False)
    clean = train("clean")
    untraced = train("untraced", instrument=False)
    cases = {
        "sampler": ("sampling", {"step": 9, "microbatch": 1, "stage": "batch_data"}),
        "labels": ("input_preparation", {"step": 14, "microbatch": 2, "stage": "batch_data"}),
        "rng": ("forward_rng", {"step": 9, "microbatch": 1, "stage": "logits"}),
        "adam": ("optimizer_state", {"step": 8, "stage": "initial_optimizer"}),
        "scheduler": ("scheduler", {"step": 10, "stage": "learning_rate"}),
        "hidden_dropout": (None, {"step": 9, "microbatch": 1, "stage": "logits"}),
        "end_callback": (None, None),
    }
    setups = output / "setups"
    arms = {}
    for arm in (*cases, "compound"):
        faulty = setups / arm
        fault_setup(checkpoint, faulty, arm, seed, device)
        arms[arm] = train(arm, setup=faulty)
    checks, measurements = {}, {}
    unchanged = infer_cause(reference, clean, compare(reference, clean))
    checks["clean resume has no difference"] = unchanged["status"] == "no_difference"
    checks["traced vs untraced identical final state and predictions"] = (
        clean["training_final"] | {"predictions": clean["predictions"]}
    ) == untraced
    repaired_traces = {}
    for arm, (cause, location) in cases.items():
        repaired = setups / f"repair-{arm}"
        intervention = repair_setup(setups / arm, repaired, checkpoint, arm)
        fresh = train(f"repair-{arm}", setup=repaired)
        repaired_traces[arm] = fresh
        result = verify_fix(reference, arms[arm], fresh, intervention=cause)
        diagnosis = result["diagnosis"]
        checks[f"{arm}: location"] = result["changed"]["first"] == location
        checks[f"{arm}: diagnosis"] = (diagnosis["cause"], diagnosis["status"]) == (
            cause, "confirmed_on_replay" if cause else "unknown",
        )
        checks[f"{arm}: exact repair"] = result["passed"]
        measurements[arm] = {**result, "repair": intervention, "repair_trace": f"repair-{arm}.json"}

    partial_setup = setups / "repair-compound-sampler"
    repair_setup(setups / "compound", partial_setup, checkpoint, "sampler")
    partial_trace = train("repair-compound-sampler", setup=partial_setup)
    partial = verify_fix(reference, arms["compound"], partial_trace, intervention="sampling")
    checks["sampler-only repair still rejected at second microbatch of step 14"] = (
        not partial["passed"] and partial["repaired"]["matching_prefix"] == 5
        and partial["repaired"]["first"] == cases["labels"][1]
        and partial["diagnosis"]["status"] == "suspected"
    )
    complete_setup = setups / "repair-compound-both"
    repair_setup(partial_setup, complete_setup, checkpoint, "labels")
    compound = verify_fix(reference, arms["compound"], train("repair-compound-both", setup=complete_setup))
    checks["fixing both changes restores trace without certifying a single cause"] = (
        compound["passed"] and compound["diagnosis"]["status"] == "suspected"
    )
    wrong = verify_fix(reference, arms["sampler"], repaired_traces["sampler"], intervention="scheduler")
    checks["exact trace cannot confirm a wrong intervention"] = (
        wrong["passed"] and wrong["diagnosis"]["status"] == "suspected"
    )
    end = compare(reference, arms["end_callback"])
    checks["two-trace diagnosis sees callback drift without claiming a location"] = (
        end["first"] is None and end["training_final_matches"]["model"] is False
        and infer_cause(reference, arms["end_callback"], end)["status"] == "unknown"
    )
    results = {"seed": seed, "device": device, "environment": reference["environment"],
               "checks": checks, "cases": measurements, "compound_partial": partial, "compound_full": compound}
    (output / "result.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    return all(checks.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder from prepare_trainer_demo.py")
    parser.add_argument("--out", type=Path, required=True, help="new directory for traces and results")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--from-setup", type=Path, help="replay one saved setup rather than run the suite")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    raise SystemExit(0 if run(args.data, args.out, args.seed, args.device, args.from_setup) else 1)
