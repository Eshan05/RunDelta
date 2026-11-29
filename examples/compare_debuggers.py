"""Compare local Trainer debugging workflows on a small CPU workload."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

MODES = ("off", "rundelta", "debugmode", "hooks", "checkpoints", "torchlens")
INCIDENTS = {"batch": 3, "adam": 6, "end": 13}
STEPS = 12
CHECKPOINTS = (4, 8, 12)


def peak_rss():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss * (1 if sys.platform == "darwin" else 1024)


def first_difference(left, right):
    for step, (a, b) in enumerate(zip(left, right, strict=True), 1):
        if a != b:
            if isinstance(a, dict) and isinstance(b, dict):
                detail = next((key for key in a if a[key] != b.get(key)), "trace structure")
            else:
                detail = "trace structure"
            return {"step": step, "detail": detail}
    return None


def run_worker(mode, out, coverage):
    import torch
    import transformers
    from transformers import Trainer, TrainerCallback, TrainingArguments

    from rundelta.resume import digest
    from rundelta.trainer_trace import capture_trainer, compare

    DebugMode = tl = None
    if mode == "debugmode":
        from torch.utils._debug_mode import DebugMode
    if mode == "torchlens":
        import torchlens as tl

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # Load runtime and measurement dependencies before the timed training region.
    peak_rss()
    generator = torch.Generator().manual_seed(31)
    rows = [
        {"x": features, "labels": i % 3}
        for i, features in enumerate(torch.randn(STEPS * 4, 32, generator=generator).tolist())
    ]

    def run(fault, arm):
        torch.manual_seed(37)
        debug = DebugMode(record_output=True, record_nn_module=False) if DebugMode else None
        traces, steps, marks, hooks = [], [], [0], []
        step = {}

        class Classifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.network = torch.nn.Sequential(
                    torch.nn.Linear(32, 64), torch.nn.Tanh(), torch.nn.Linear(64, 3),
                )

            def forward(self, x, labels):
                if tl:
                    traced = tl.trace(self.network, x, capture=tl.options.CaptureOptions(save_grads=True))
                    traces.append(traced)
                    logits = traced[traced.output_layers[0]].out
                else:
                    logits = self.network(x)
                return {"loss": torch.nn.functional.cross_entropy(logits, labels), "logits": logits}

        class FixtureTrainer(Trainer):
            def _prepare_inputs(self, inputs):
                inputs = super()._prepare_inputs(inputs)
                if self.model.training and self.state.global_step + 1 == INCIDENTS["batch"]:
                    inputs["labels"] = (inputs["labels"] + int(fault == "batch")) % 3
                return inputs

        class Observe(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
                if state.global_step + 1 == INCIDENTS["adam"]:
                    with torch.no_grad():
                        optimizer.state[model.network[0].weight]["exp_avg"].add_(0.25 if fault == "adam" else 0.0)

            def on_step_end(self, args, state, control, **kwargs):
                if debug is not None:
                    marks.append(len(debug.logs))
                if tl:
                    observed = {}
                    for capture in traces:
                        for label in capture.layer_labels:
                            op = capture[label]
                            observed[f"{label} activation"] = digest(op.out)
                            if op.grad is not None:
                                observed[f"{label} gradient"] = digest(op.grad)
                        capture.cleanup()
                    traces.clear()
                    steps.append(observed)
                elif mode == "hooks":
                    steps.append(step.copy())
                    step.clear()

            def on_train_end(self, args, state, control, model, **kwargs):
                with torch.no_grad():
                    model.network[-1].bias.add_(1.0 if fault == "end" else 0.0)

        model = Classifier()
        if mode == "hooks":
            for name, module in model.network.named_children():
                def forward(_module, _inputs, output, *, name=name):
                    step[f"{name} forward"] = digest(output)

                def backward(_module, _inputs, output, *, name=name):
                    step[f"{name} backward"] = digest(output)

                hooks.extend((module.register_forward_hook(forward), module.register_full_backward_hook(backward)))

        arm.mkdir(parents=True)
        trainer = FixtureTrainer(model=model, train_dataset=rows, callbacks=[Observe()], args=TrainingArguments(
            str(arm / "trainer"), use_cpu=True, seed=37, data_seed=31, max_steps=STEPS,
            per_device_train_batch_size=4, optim="adamw_torch", save_strategy="steps" if mode == "checkpoints" else "no",
            save_steps=CHECKPOINTS[0], logging_strategy="no", report_to="none", disable_tqdm=True,
            dataloader_num_workers=0, dataloader_pin_memory=False,
        ))
        path = arm / "trace.json"
        start = perf_counter()
        with ExitStack() as stack:
            for hook in hooks:
                stack.callback(hook.remove)
            trace = stack.enter_context(capture_trainer(trainer, path)) if mode == "rundelta" else None
            stack.enter_context(debug if debug is not None else nullcontext())
            if debug is not None:
                stack.enter_context(DebugMode.log_tensor_hashes(hash_fn="hash_tensor", hash_inputs=True))
            trainer.train()
        if debug is not None:
            marks.append(len(debug.logs))
            DebugMode.save_logs(debug.logs, path)
        elif mode in ("hooks", "torchlens"):
            path.write_text(json.dumps(steps, indent=2) + "\n", encoding="utf-8")
        elapsed = perf_counter() - start
        rss = peak_rss()
        final = digest((model.state_dict(), trainer.optimizer.state_dict(), trainer.lr_scheduler.state_dict()))
        artifacts = sum(file.stat().st_size for file in arm.rglob("*") if file.is_file())
        return {
            "seconds": elapsed, "rss_bytes": rss, "artifact_bytes": artifacts, "final": final,
            "trace": trace.data if trace else steps, "debug": debug, "marks": marks, "path": arm / "trainer",
        }

    def compare_checks(a, b):
        from safetensors.torch import load_file

        if a["final"] == b["final"]:
            return None
        probes = 0
        low, high = -1, len(CHECKPOINTS)
        while high - low > 1:
            mid = (high + low) // 2
            path = f"checkpoint-{CHECKPOINTS[mid]}"
            probes += 1
            values = []
            for run in (a, b):
                folder = run["path"] / path
                values.append(digest((
                    load_file(folder / "model.safetensors"),
                    torch.load(folder / "optimizer.pt", weights_only=True, map_location="cpu"),
                    torch.load(folder / "scheduler.pt", weights_only=True, map_location="cpu"),
                )))
            if values[0] == values[1]:
                low = mid
            else:
                high = mid
        lower = CHECKPOINTS[low] if low != -1 else 0
        if high == len(CHECKPOINTS):
            return {"step": STEPS + 1, "detail": "after the final checkpoint", "probes": probes}
        return {"interval": [lower, CHECKPOINTS[high]], "detail": "checkpoint state", "probes": probes}

    def investigate(a, b):
        if mode == "rundelta":
            first = compare(a["trace"], b["trace"])["first"]
            if first is None:
                return None
            end = first["stage"].startswith("final_")
            return {"step": first["step"] + int(end), "detail": first["stage"]}
        if mode == "checkpoints":
            return compare_checks(a, b)
        if mode == "debugmode":
            for step in range(1, STEPS + 2):
                batches = (run["debug"].logs[run["marks"][step - 1]:run["marks"][step]] for run in (a, b))
                try:
                    mismatches = DebugMode.check_hash_mismatches(*batches, compare_inputs=True)
                except ValueError as error:
                    return {"step": step, "detail": str(error), "kind": "structure"}
                if mismatches:
                    return {"step": step, "detail": mismatches[0]["call"], "kind": "hash"}
            return None
        if mode in ("hooks", "torchlens"):
            return first_difference(a["trace"], b["trace"])
        return None

    reference = run("clean", out / "reference")
    result = {key: reference[key] for key in ("seconds", "rss_bytes", "artifact_bytes", "final")}
    result["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    if tl:
        result["versions"]["torchlens"] = version("torchlens")
    if coverage:
        result["coverage"] = {}
        for fault in ("clean", *INCIDENTS):
            candidate = run(fault, out / fault)
            started = perf_counter()
            found = investigate(reference, candidate)
            result["coverage"][fault] = {
                "found": found, "comparison_seconds": perf_counter() - started, "final": candidate["final"],
            }
    (out / "measurement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--coverage", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.out, args.coverage)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    measurements = {mode: [] for mode in MODES}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0")
    for repeat in range(args.repeats):
        offset = 2 * repeat % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            out = args.out / f"{repeat}-{mode}"
            print(f"Repeat {repeat + 1}: {mode}", flush=True)
            subprocess.run([
                sys.executable, __file__, "--worker", mode, "--out", str(out),
                *(["--coverage"] if repeat == 0 else []),
            ], check=True, env=env)
            measurements[mode].append(json.loads((out / "measurement.json").read_text(encoding="utf-8")))
    untraced = measurements["off"][0]
    for name, row in untraced["coverage"].items():
        if (row["final"] == untraced["final"]) != (name == "clean"):
            raise ValueError(f"unexpected outcome in the untraced {name} control")
    for mode, rows in measurements.items():
        if any(row["final"] != measurements["off"][0]["final"] for row in rows):
            raise ValueError(f"{mode} changed the clean training trajectory")
        controls = rows[0]["coverage"]
        if controls["clean"]["found"] is not None:
            raise ValueError(f"{mode} flagged a clean repeat: {controls['clean']['found']}")
        for fault, row in controls.items():
            if row["final"] != measurements["off"][0]["coverage"][fault]["final"]:
                raise ValueError(f"{mode} changed the {fault} incident outcome")
        seconds = statistics.median(row["seconds"] for row in rows)
        rss = statistics.median(row["rss_bytes"] / 2**20 for row in rows)
        print(f"{mode}: {seconds:.3f} s, {rss:.1f} MiB; "
              f"{ {key: val['found'] for key, val in controls.items()} }")
    result = {
        "platform": platform.platform(), "cpu": platform.processor(), "steps": STEPS,
        "checkpoint_steps": CHECKPOINTS, "incidents": INCIDENTS, "measurements": measurements,
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
