"""Record and compare training trajectories for the digits workload."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import BASE
from .runner import run_once

TRACE_VERSION = 1
WORKLOAD = "digits-mlp"
STAGES = ("batch_data", "forward", "loss", "gradients", "update")
STAGE_LABELS = {
    "model": "initial model state",
    "optimizer": "initial optimizer state",
    "batch_data": "batch data (sample IDs, features, and labels)",
    "forward": "forward output (logits)",
    "loss": "loss",
    "gradients": "gradients",
    "update": "model or optimizer state after the update",
}


def record(config: dict) -> dict:
    run = run_once(config, trace=True)
    return {
        "version": TRACE_VERSION,
        "workload": WORKLOAD,
        "dataset_hash": run["dataset_hash"],
        "config": run["config"],
        "environment": run["environment"],
        "torch_threads": run["torch_threads"],
        **run["trace"],
        "final_hashes": run["hashes"],
        "evaluation": {"accuracy": run["acc"], "predictions": run["predictions"].tolist()},
    }


def first_mismatch(left: dict, right: dict, *, stages=STAGES, initial_stages=("model", "optimizer")) -> dict | None:
    first = None
    for stage in initial_stages:
        if left["initial"][stage] != right["initial"][stage]:
            first = {"step": 0, "stage": stage}
            break

    for index, (a, b) in enumerate(zip(left["steps"], right["steps"]), start=1):
        step = a.get("step", index)
        if (step, a["epoch"], a["batch"]) != (b.get("step", index), b["epoch"], b["batch"]):
            raise ValueError(f"step coordinates do not align at step {step}")
        if first is None:
            for stage in stages:
                if a[stage] != b[stage]:
                    first = {"step": step, "epoch": a["epoch"], "batch": a["batch"], "stage": stage}
                    break
    return first


def compare(left: dict, right: dict) -> dict:
    for side, trace in (("left", left), ("right", right)):
        if trace["version"] != TRACE_VERSION or trace["workload"] != WORKLOAD:
            raise ValueError(f"unsupported trace format or workload on the {side}")
        if not trace["steps"]:
            raise ValueError(f"no steps in the {side} trace")
    if left["dataset_hash"] != right["dataset_hash"]:
        raise ValueError("dataset fingerprints differ; training batches and evaluation cannot be aligned")
    for field in ("hidden", "batch"):
        if left["config"][field] != right["config"][field]:
            raise ValueError(f"cannot align runs with different {field} settings")

    a, b = left["evaluation"], right["evaluation"]
    if len(a["predictions"]) != len(b["predictions"]) or not a["predictions"]:
        raise ValueError("held-out predictions cannot be aligned")
    devices = tuple(run.get("device", {}).get("type", "cpu") for run in (left, right))
    state_names = ("model", "optimizer", "rng") if devices[0] == devices[1] else ("model", "optimizer")
    return {
        "first_mismatch": first_mismatch(left, right),
        "left_steps": len(left["steps"]),
        "right_steps": len(right["steps"]),
        "changed_predictions": sum(x != y for x, y in zip(a["predictions"], b["predictions"], strict=True)),
        "evaluated": len(a["predictions"]),
        "accuracy": (a["accuracy"], b["accuracy"]),
        "devices": devices,
        "final_state_differences": [
            name for name in state_names if left["final_hashes"][name] != right["final_hashes"][name]
        ],
    }


def describe(result: dict) -> str:
    first = result["first_mismatch"]
    left, right = result["left_steps"], result["right_steps"]
    if first is None:
        shared = min(left, right)
        lines = [f"No training-stage mismatch in {shared} shared {'step' if shared == 1 else 'steps'}."]
    else:
        location = "before training"
        if first["step"]:
            location = f"step {first['step']} (epoch {first['epoch']}, batch {first['batch']})"
        lines = [
            f"First recorded mismatch: {location}, {STAGE_LABELS[first['stage']]}.",
            "This is the earliest recorded stage, not a root-cause diagnosis.",
        ]
    if left != right:
        lines.append(f"Trace lengths differ: {left} vs {right} steps. Only the shared steps were compared.")
    differences = ", ".join(result["final_state_differences"]) or "none"
    lines.append(f"Final state differences: {differences}.")
    left_device, right_device = result["devices"]
    if left_device != right_device:
        lines.append(f"Devices: {left_device} vs {right_device}. RNG fingerprints cover different state and were not compared.")
    a, b = result["accuracy"]
    lines.extend([
        f"Held-out labels changed: {result['changed_predictions']}/{result['evaluated']}.",
        f"Final held-out accuracy: {a:.2%} vs {b:.2%}.",
    ])
    return "\n".join(lines)


def positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    capture = subcommands.add_parser("record", help="train in a fresh process and save stage fingerprints")
    capture.add_argument("out", type=Path)
    capture.add_argument("--threads", type=positive, default=BASE["threads"])
    capture.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    capture.add_argument("--deterministic", action="store_true", help="enable PyTorch deterministic algorithms")
    capture.add_argument("--epochs", type=positive, default=2)
    capture.add_argument("--seed", type=int, default=BASE["seed"])
    capture.add_argument("--shuffle-seed", type=int, help="defaults to the model seed")
    diff = subcommands.add_parser("compare", help="find the first recorded mismatch between two traces")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "record":
            shuffle_seed = args.seed if args.shuffle_seed is None else args.shuffle_seed
            trace = record(dict(
                BASE, epochs=args.epochs, threads=args.threads, seed=args.seed, shuffle_seed=shuffle_seed,
                device=args.device, deterministic=args.deterministic,
            ))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            print(f"Recorded {len(trace['steps'])} training steps to {args.out}.")
        else:
            left, right = (json.loads(path.read_text(encoding="utf-8")) for path in (args.left, args.right))
            print(describe(compare(left, right)))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"rundelta: {exc}\n")


if __name__ == "__main__":
    main()
