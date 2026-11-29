"""Measure tracing overhead on the same pinned SmolLM2 fine-tune."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .model_diff import BASE_FILES, fetch, weight_digest
from .resume import LORA_RANK, MAX_TOKENS, digest
from .trainer_trace import capture_trainer
from .worker import environment

MODES = ("off", "full", "window")
WARMUP_STEPS = 4


def run(manifest_path, out, mode, device, steps, window):
    import psutil
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    gpu = device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(13)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref = manifest["base"]
    snapshot = fetch(ref, BASE_FILES)
    if weight_digest(snapshot / "model.safetensors") != ref["weights_sha256"]:
        raise ValueError("base weights do not match the manifest")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True, use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=LORA_RANK, lora_alpha=8,
        lora_dropout=0.1, target_modules=["q_proj", "v_proj"],
    ))
    tokens = [
        torch.tensor(tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS))
        for text in manifest["train"]
    ]
    dataset = [{"input_ids": ids, "labels": ids.clone()} for ids in tokens]

    def sync():
        if gpu:
            torch.cuda.synchronize()

    class StepTimes(TrainerCallback):
        def __init__(self):
            self.values = []

        def on_step_begin(self, args, state, control, **kwargs):
            sync()
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            sync()
            self.values.append(time.perf_counter() - self.started)

    timer = StepTimes()
    trainer = Trainer(
        model=model, train_dataset=dataset, callbacks=[timer],
        args=TrainingArguments(
            output_dir=str(out / "trainer"), use_cpu=not gpu, full_determinism=True,
            seed=13, data_seed=13, max_steps=steps, per_device_train_batch_size=1,
            learning_rate=1e-3, optim="adamw_torch", lr_scheduler_type="linear",
            save_strategy="no", logging_strategy="no", report_to="none", disable_tqdm=True,
            dataloader_num_workers=0, dataloader_pin_memory=False,
        ),
    )
    path = out / "trace.json"
    if mode == "window":
        manager = capture_trainer(trainer, path, steps=window)
    elif mode == "full":
        manager = capture_trainer(trainer, path)
    else:
        manager = nullcontext()
    sync()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with manager:
        trainer.train()
    sync()
    elapsed = time.perf_counter() - started
    memory = psutil.Process().memory_info()
    if sys.platform == "win32":
        peak_rss = memory.peak_wset
    else:
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    peak_cuda = torch.cuda.max_memory_allocated() if gpu else None
    if len(timer.values) != steps:
        raise ValueError("Trainer emitted an unexpected number of optimizer steps")

    return {
        "mode": mode, "device": torch.cuda.get_device_name() if gpu else "CPU",
        "environment": environment(), "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "step_seconds": timer.values, "elapsed_seconds": elapsed, "peak_rss_bytes": peak_rss,
        "peak_cuda_bytes": peak_cuda, "trace_bytes": path.stat().st_size if path.is_file() else 0,
        "final": {
            "model": digest(model.state_dict()), "optimizer": digest(trainer.optimizer.state_dict()),
            "scheduler": digest(trainer.lr_scheduler.state_dict()),
        },
    }


def verify_window_slices(out, repeats, window):
    start, end = window
    for repeat in range(1, repeats + 1):
        full, bounded = (
            json.loads((out / f"repeat-{repeat}-{mode}" / "trace.json").read_text(encoding="utf-8"))
            for mode in ("full", "window")
        )
        expected = [step for step in full["steps"] if start <= step["step"] <= end]
        if len(expected) != end - start + 1 or bounded["steps"] != expected:
            raise ValueError(f"repeat {repeat}: window does not match the corresponding section of the full trace")


def summarize(runs, steps, window, *, window_verified=False):
    reference = runs[0]
    if any(run["final"] != reference["final"] for run in runs[1:]):
        raise ValueError("traced and untraced runs did not have identical final state")
    groups = {}
    for mode in MODES:
        arms = [run for run in runs if run["mode"] == mode]
        if not arms:
            continue
        medians = [statistics.median(run["step_seconds"][WARMUP_STEPS:]) for run in arms]
        wall = [run["elapsed_seconds"] for run in arms]
        rss = [run["peak_rss_bytes"] / 2**20 for run in arms]
        groups[mode] = {
            "step_ms": statistics.median(medians) * 1000,
            "wall_s": statistics.median(wall), "wall_min": min(wall), "wall_max": max(wall),
            "peak_rss_mib": statistics.median(rss), "rss_min": min(rss), "rss_max": max(rss),
            "peak_cuda_mib": None if arms[0]["peak_cuda_bytes"] is None else
            statistics.median(run["peak_cuda_bytes"] for run in arms) / 2**20,
            "trace_kib": statistics.median(run["trace_bytes"] for run in arms) / 2**10,
            "count": len(arms),
        }
        if mode == "window":
            start, stop = window[0] - 1, window[1]
            groups[mode]["captured_step_ms"] = 1000 * statistics.median(
                statistics.median(run["step_seconds"][start:stop]) for run in arms
            )
    lines = [
        "# Trainer tracing overhead", "",
        f"FP32 SmolLM2-135M, {reference['parameters']:,} total parameters; "
        f"{reference['trainable_parameters']:,} trainable LoRA parameters. "
        f"{steps} optimizer steps per run, batch size 1, at most {MAX_TOKENS} tokens. "
        f"{reference['device']}, PyTorch {reference['environment']['packages']['torch']}, "
        f"Transformers {reference['transformers']}. All final model, optimizer and scheduler fingerprints matched.",
        "",
        "| Mode | Repeats | Step median | Total time (range) | Peak host RSS (range) | Peak CUDA allocation | Trace size |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, row in groups.items():
        cuda = "N/A" if row["peak_cuda_mib"] is None else f"{row['peak_cuda_mib']:.0f} MiB"
        label = f"Window ({window[0]}-{window[1]})" if mode == "window" else mode.capitalize()
        lines.append(
            f"| {label} | {row['count']} | {row['step_ms']:.1f} ms | "
            f"{row['wall_s']:.2f} s ({row['wall_min']:.2f}-{row['wall_max']:.2f}) | "
            f"{row['peak_rss_mib']:.0f} MiB ({row['rss_min']:.0f}-{row['rss_max']:.0f}) | "
            f"{cuda} | {row['trace_kib']:.1f} KiB |"
        )
    if all(mode in groups for mode in MODES):
        baseline, full, bounded = (groups[mode]["wall_s"] for mode in MODES)
        lines.extend([
            "",
            f"Full trace took **{full / baseline:.2f}x** the untraced time; "
            f"the window took **{bounded / baseline:.2f}x**. "
            f"Median time per step inside the window was {groups['window']['captured_step_ms']:.1f} ms.",
        ])
    if window_verified:
        lines.append("Every window recorded exactly the same step fingerprints as the corresponding full trace.")
    lines.extend([
        "", "Capture fingerprints the whole model after each recorded update, including the frozen base weights. "
        "The CUDA path copies tensors to host memory before hashing them. "
        "This experiment measures the combined cost of capture, not how much of it comes from device transfers "
        "versus hashing, or how the same run would behave on CPU.",
        "", "Lower time, memory and trace size mean less overhead. Each arm ran in a fresh process; arm order "
        "rotated across repeats. Step time is the median of per-run medians after the first four steps. "
        "A window's step median includes both recorded and unrecorded steps. Total time includes the capture context, "
        "the window-exit snapshot, trace serialization and the Trainer call, but not model loading "
        "or the final verification hash. Step timings bracket batch execution, not the window-exit snapshot. "
        "Host RSS is the process high-water mark (including startup); check the range before interpreting a median. "
        "CUDA allocation is the peak managed by PyTorch "
        "after resetting the counter just before training, not total GPU memory. Timing synchronizes CUDA at step "
        "boundaries in every arm. The small text fixture is a performance workload, not a quality benchmark.", "",
    ])
    return "\n".join(lines), groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--window", nargs=2, type=int, default=(13, 20))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or args.steps <= WARMUP_STEPS:
        parser.error("require at least one repeat and more than four steps")
    if len(set(args.modes)) != len(args.modes):
        parser.error("select each mode at most once")
    if "window" in (args.modes if args.worker is None else (args.worker,)) and not (
        1 <= args.window[0] <= args.window[1] <= args.steps
    ):
        parser.error("the capture window must be inside the training run")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = run(args.manifest, args.out, args.worker, args.device, args.steps, tuple(args.window))
        (args.out / "measurement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return
    runs = []
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for repeat in range(args.repeats):
        offset = repeat % len(args.modes)
        for mode in args.modes[offset:] + args.modes[:offset]:
            out = args.out / f"repeat-{repeat + 1}-{mode}"
            print(f"Repeat {repeat + 1}: {mode}", flush=True)
            subprocess.run([
                sys.executable, "-m", "rundelta.trainer_cost", str(args.manifest), "--out", str(out),
                "--device", args.device, "--worker", mode, "--steps", str(args.steps),
                "--window", *map(str, args.window),
            ], check=True, env=env)
            runs.append(json.loads((out / "measurement.json").read_text(encoding="utf-8")))
    window_verified = {"full", "window"} <= set(args.modes)
    if window_verified:
        verify_window_slices(args.out, args.repeats, args.window)
    text, groups = summarize(runs, args.steps, args.window, window_verified=window_verified)
    (args.out / "summary.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(text, encoding="utf-8")
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
