"""Validate checkpoint diagnosis against the stock Hugging Face Trainer loop."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .model_diff import fetch, weight_digest
from .resume import BOUNDARY, STEPS, digest
from .trajectory import first_mismatch

SEEDS = (13, 29, 47, 61, 83)
MODEL = {"repo": "hf-internal-testing/tiny-random-gpt2", "revision": "71034c5d8bde858ff824298bdedc65515b97d2b9"}
WEIGHT_SHA256 = "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500"
STAGES = ("batch_data", "forward", "loss", "gradients", "optimizer_state", "learning_rate", "update")
EXPECTED = {
    "clean": None,
    "skip-sampler-restore": (5, "batch_data"),
    "reset-dropout-rng": (5, "forward"),
    "forget-adam-moments": (5, "optimizer_state"),
    "rewind-scheduler": (6, "learning_rate"),
}
DIAGNOSIS_CASES = {
    "skip-sampler-restore": "sampling",
    "mask-training-label": "input_preparation",
    "reset-dropout-rng": "forward_rng",
    "forget-adam-moments": "optimizer_state",
    "rewind-scheduler": "scheduler",
    "change-dropout-rate": None,
}


def score(reference, candidate, expected):
    expected_steps = list(range(BOUNDARY + 1, STEPS + 1))
    if any([step["step"] for step in run["steps"]] != expected_steps for run in (reference, candidate)):
        raise ValueError("trace is missing resumed steps or their absolute coordinates")
    first = first_mismatch(reference, candidate, stages=STAGES, initial_stages=())
    observed = None if first is None else (first["step"], first["stage"])
    if expected is None:
        status = "match" if observed is None and reference["final"] == candidate["final"] else "false flag"
    elif observed is None:
        status = "miss"
    elif observed == expected:
        status = "localized"
    else:
        status = "wrong location"
    return {"expected": expected, "observed": observed, "status": status}


def run_seed(seed: int, out: Path, *, diagnose=False) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, default_data_collator

    from .trainer_trace import capture_trainer, compare, verify_fix
    from .trainer_diagnosis import infer_cause

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    snapshot = fetch(MODEL, ("config.json", "model.safetensors"))
    if weight_digest(snapshot / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("tiny GPT-2 checkpoint hash mismatch")
    # Each seed defines its own fixed token fixture. No text-quality claims are made.
    tokens = torch.randint(25, 1000, (24, 32), generator=torch.Generator().manual_seed(seed))
    tokens[:, 0] = torch.arange(len(tokens))
    data = [{"input_ids": row, "labels": row.clone()} for row in tokens]
    held_out = [
        {"input_ids": row, "labels": row.clone()} for row in
        torch.randint(25, 1000, (6, 32), generator=torch.Generator().manual_seed(seed + 3000))
    ] if diagnose else []

    class Capture(TrainerCallback):
        def __init__(self, enabled):
            self.enabled = enabled
            self.steps = []
            self.times = []

        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()

        def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            if self.enabled and state.global_step >= BOUNDARY:
                self.steps[-1].update(
                    gradients=digest({name: param.grad for name, param in model.named_parameters()}),
                    optimizer_state=digest(optimizer.state_dict()["state"]),
                    learning_rate=[group["lr"] for group in optimizer.param_groups],
                )

        def on_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            if self.enabled and state.global_step >= BOUNDARY:
                self.steps[-1]["update"] = digest({
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                })

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step > BOUNDARY:
                self.times.append(time.perf_counter() - self.started)

    class ValidationTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not self.capture.enabled or self.state.global_step < BOUNDARY:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            step = self.state.global_step + 1
            entry = {"step": step, "epoch": 1, "batch": step, "batch_data": digest(inputs)}
            loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
            entry.update(forward=digest(outputs.logits), loss=digest(loss))
            self.capture.steps.append(entry)
            return (loss, outputs) if return_outputs else loss

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if checkpoint is not None and self.fault == "reset-dropout-rng":
                torch.set_rng_state(torch.Generator().manual_seed(seed + 1000).get_state())
            elif checkpoint is not None and self.fault == "change-dropout-rate":
                self.model.transformer.drop.p = 0.25

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if checkpoint is None:
                return
            if self.fault == "forget-adam-moments":
                self.optimizer.state.clear()
            elif self.fault == "rewind-scheduler":
                schedule = self.lr_scheduler.state_dict()
                schedule["last_epoch"] -= 1
                self.lr_scheduler.load_state_dict(schedule)

    def train(mode, resume_from=None):
        model, loading = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
            trust_remote_code=False, use_safetensors=True, output_loading_info=True,
        )
        if loading["missing_keys"] or loading["mismatched_keys"]:
            raise ValueError("tiny GPT-2 weights did not load completely")
        model.config.use_cache = False
        if not model.config.resid_pdrop:
            raise ValueError("dropout must be enabled for the RNG control")
        capture = Capture(not diagnose and mode != "untraced")
        args = TrainingArguments(
            output_dir=str(out / mode), use_cpu=True, full_determinism=True,
            seed=seed, data_seed=seed, per_device_train_batch_size=1, max_steps=STEPS,
            optim="adamw_torch", learning_rate=1e-3, lr_scheduler_type="linear",
            dataloader_num_workers=0, dataloader_pin_memory=False,
            save_strategy="steps" if resume_from is None else "no", save_steps=BOUNDARY,
            logging_strategy="no", disable_tqdm=True, report_to="none",
            ignore_data_skip=(mode == "skip-sampler-restore"),
        )
        # Capture the same events without replacing Trainer's data, backward, optimizer, or save loop.
        trainer = ValidationTrainer(model=model, args=args, train_dataset=data, callbacks=[capture])
        if mode == "mask-training-label":
            def collate(features):
                batch = default_data_collator(features)
                batch["labels"][:, 1] = -100
                return batch

            trainer.data_collator = collate
        trainer.capture, trainer.fault = capture, mode
        if diagnose:
            def ids(inputs):
                return inputs["input_ids"][:, 0].tolist()

            with capture_trainer(trainer, out / f"{mode}.json", steps=(BOUNDARY + 1, STEPS),
                                 batch_ids=ids, diagnostics=True) as trace:
                trainer.train(resume_from_checkpoint=resume_from)
                if mode == "mask-training-label":
                    trainer.data_collator = default_data_collator
                logits = trainer.predict(held_out).predictions
                trace.record_predictions(range(len(held_out)), logits[:, -2].argmax(axis=-1).tolist())
            return trace.data
        trainer.train(resume_from_checkpoint=resume_from)
        return {
            "steps": capture.steps, "seconds": capture.times,
            "final": {
                "model": digest(model.state_dict()), "optimizer": digest(trainer.optimizer.state_dict()),
                "scheduler": digest(trainer.lr_scheduler.state_dict()), "rng": digest(torch.get_rng_state()),
            },
        }

    if diagnose:
        reference = train("reference")
        checkpoint = str(out / "reference" / f"checkpoint-{BOUNDARY}")
        repaired = train("clean", checkpoint)
        clean = infer_cause(reference, repaired, compare(reference, repaired))
        cases = {}
        for mode, expected in DIAGNOSIS_CASES.items():
            changed = train(mode, checkpoint)
            before = infer_cause(reference, changed, compare(reference, changed))
            checked = verify_fix(reference, changed, repaired, intervention=expected)
            cases[mode] = {
                "location": checked["changed"]["first"], "before": before,
                "after": checked["diagnosis"], "verified": checked["passed"],
            }
        return {"seed": seed, "torch": str(torch.__version__), "transformers": transformers.__version__,
                "clean": clean, "cases": cases}

    # Alternate order so a cold first run is not always counted against tracing.
    baseline_order = ("reference", "untraced") if SEEDS.index(seed) % 2 == 0 else ("untraced", "reference")
    runs = {mode: train(mode) for mode in baseline_order}
    checkpoint = str(out / "reference" / f"checkpoint-{BOUNDARY}")
    for mode in EXPECTED:
        runs[mode] = train(mode, checkpoint)
    return {
        "seed": seed, "torch": str(torch.__version__), "transformers": transformers.__version__,
        "dataset_hash": digest(tokens), "runs": runs,
        "scores": {mode: score(runs["reference"], runs[mode], expect) for mode, expect in EXPECTED.items()},
        "trace_neutral": runs["reference"]["final"] == runs["untraced"]["final"],
    }


def summarize(results: list[dict]) -> str:
    counts = {name: 0 for name in ("match", "localized", "miss", "wrong location", "false flag")}
    for result in results:
        for case in result["scores"].values():
            counts[case["status"]] += 1
    lines = [
        "# External Trainer resume validation", "",
        f"PyTorch {results[0]['torch']}; Transformers {results[0]['transformers']}; CPU, FP32. "
        "Tiny random GPT-2; batch 1, 32 tokens, AdamW, linear decay, dropout enabled. "
        "Hugging Face Trainer owned the training loop and native checkpoint. "
        "Each seed ran in a fresh process; each arm within a seed constructed a fresh Trainer and model.",
        "",
        "Expected locations were declared in advance. The comparator received only the traces, "
        "not the fault name. Step 5 is the first step after the checkpoint.", "",
        "| Case | Expected first recorded difference | Correct / tested |",
        "| --- | --- | ---: |",
    ]
    for mode, expected in EXPECTED.items():
        correct = sum(result["scores"][mode]["status"] in ("match", "localized") for result in results)
        location = "None" if expected is None else f"Step {expected[0]}, `{expected[1]}`"
        lines.append(f"| {mode} | {location} | {correct} / {len(results)} |")
    lines.extend([
        "",
        f"Misses: **{counts['miss']}**. Wrong locations: **{counts['wrong location']}**. False flags on clean resumes: **{counts['false flag']}**.",
        f"Tracing changed final state in **{sum(not result['trace_neutral'] for result in results)} / {len(results)}** healthy paired runs.",
        "",
        "## Tracing cost", "",
        "Paired medians across four warmed steps per arm. The timer covers the training step and callbacks, "
        "not loading, checkpoint I/O, or input retrieval. This is a small CPU workload, not an overhead bound.",
        "",
        "| Seed | Without fingerprints (ms/step) | With fingerprints (ms/step) | Ratio |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for result in results:
        runs = result["runs"]
        plain = 1000 * statistics.median(runs["untraced"]["seconds"])
        traced = 1000 * statistics.median(runs["reference"]["seconds"])
        lines.append(f"| {result['seed']} | {plain:.2f} | {traced:.2f} | {traced / plain:.2f}x |")
    lines.extend([
        "",
        "This is evidence for four injected faults on one external trainer and one small model, "
        "not evidence about natural incidents, other trainers, or distributed training.", "",
    ])
    return "\n".join(lines)


def summarize_diagnosis(results):
    lines = [
        "# Trainer diagnosis and controlled replay", "",
        f"CPU, PyTorch {results[0]['torch']}, Transformers {results[0]['transformers']}. "
        "Pinned tiny GPT-2 and a fixed token fixture per seed; four observed steps after checkpoint 4. "
        "Broken and repaired resumes use the same checkpoint; the reference runs uninterrupted. "
        "Each broken run modifies one component. Held-out next-token choices are checked on six separate examples.", "",
        "The initial hypothesis sees only the public trace pair, not the injection name. "
        "The single intervention is declared separately for verification.", "",
        "| Injected change | Expected inference | Correct hypothesis | Confirmed on replay | Exact repair |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    total = len(results)
    for case, expected in DIAGNOSIS_CASES.items():
        arms = [result["cases"][case] for result in results]
        correct = sum(
            arm["before"]["cause"] == expected
            and arm["before"]["status"] == ("suspected" if expected else "unknown") for arm in arms
        )
        confirmed = sum(arm["after"]["status"] == "confirmed_on_replay" for arm in arms)
        verified = sum(arm["verified"] for arm in arms)
        confirmation = f"{confirmed}/{total}" if expected else "n/a"
        lines.append(f"| {case} | {expected or 'unknown'} | {correct}/{total} | {confirmation} | {verified}/{total} |")
    clean = sum(result["clean"]["status"] == "no_difference" for result in results)
    lines.extend([
        "", f"Clean control: no cause reported on {clean}/{total} seeds.", "",
        "The dropout-rate control is deliberately unrecorded by the diagnostics. Matching pre-forward Torch RNG "
        "with different logits does not identify the cause. A run can pass exact repair verification without "
        "enough evidence to classify what was repaired.", "",
        "These are injected changes on one small Trainer setup, not accuracy estimates for arbitrary incidents.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--diagnose", action="store_true", help="exercise public diagnosis and repair checks")
    parser.add_argument("--worker", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        stats = run_seed(args.worker, args.out, diagnose=args.diagnose)
        (args.out / "result.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        return
    results = []
    for seed in SEEDS:
        print(f"Validating Trainer, seed {seed}", flush=True)
        out = args.out / f"seed-{seed}"
        subprocess.run([
            sys.executable, "-m", "rundelta.trainer_validation", "--out", str(out), "--worker", str(seed),
            *(["--diagnose"] if args.diagnose else []),
        ], check=True, env=dict(os.environ, PYTHONHASHSEED="0"))
        results.append(json.loads((out / "result.json").read_text(encoding="utf-8")))
    report = summarize_diagnosis(results) if args.diagnose else summarize(results)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
