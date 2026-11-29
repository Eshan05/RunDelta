"""Replay the first mismatching operator in the paired digits training run."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import MethodType

import numpy as np

from .experiment import BASE
from .fingerprint import fingerprint
from .trajectory import first_mismatch
from .worker import native_state, train_torch

ARMS = ("cpu-native", "cuda-native", "cpu-shared", "cuda-shared")
CONFIG = dict(BASE, threads=1, epochs=2, deterministic=True, trace=True)
PROBES = ((0, 1, 2), (0, 1, 8), (0, 8, 32), (1, 2, 3), (0, 32, 63), (0, 7, 47))


def first_operation(left, right):
    if [(a["name"], a["operator"]) for a in left] != [(b["name"], b["operator"]) for b in right]:
        raise ValueError("first-forward operator sequences do not align")
    for a, b in zip(left, right, strict=True):
        if a["output"] != b["output"] or a["operands"] != b["operands"]:
            return {"name": a["name"], "operator": a["operator"], "same_operands": a["operands"] == b["operands"]}
    return None


def record(arm, out, layer=None, *, seed=CONFIG["seed"]):
    import torch

    device = arm.split("-")[0]
    entries = []
    reference = (
        json.loads((out / "cpu-native.json").read_text(encoding="utf-8"))["operators"]
        if arm == "cuda-native" else None
    )
    saw_mismatch = False

    def shared_linear(module, x):
        return torch.nn.functional.linear(x.cpu(), module.weight.cpu(), module.bias.cpu()).to(x.device)

    def inspect(model):
        layers = (layer,) if isinstance(layer, str) else layer
        for name in layers or ():
            chosen = model.get_submodule(name)
            if not isinstance(chosen, torch.nn.Linear) or chosen.bias is None:
                raise ValueError("shared reference requires a biased Linear")
            # Keep parameter ownership and autograd intact; only this call shares a CPU implementation.
            chosen.forward = MethodType(shared_linear, chosen)
        for name, child in model.named_children():
            def capture(module, args, output, name=name):
                nonlocal saw_mismatch
                weight = module.weight if isinstance(module, torch.nn.Linear) else None
                bias = module.bias if isinstance(module, torch.nn.Linear) else None
                operands = native_state((args[0], weight, bias))
                result = native_state(output)
                entry = {
                    "name": name, "operator": type(module).__name__,
                    "operands": fingerprint(operands), "output": fingerprint(result),
                }
                if reference is not None and not saw_mismatch and entry != reference[len(entries)]:
                    saw_mismatch = True
                    if entry["operands"] == reference[len(entries)]["operands"] and weight is not None and bias is not None:
                        np.savez(out / "operands.npz", inputs=operands[0], weight=operands[1], bias=operands[2])
                entries.append(entry)
                handles.pop(name).remove()

            handles[name] = child.register_forward_hook(capture)

    handles = {}
    started = dict(CONFIG, device=device, seed=seed)
    _, predictions, run = train_torch(started, inspect_model=inspect)
    result = {
        **run["trace"], "operators": entries, "final": run["hashes"],
        "predictions": predictions.tolist(), "accuracy": run["acc"], "dataset_hash": run["dataset_hash"],
    }
    (out / f"{arm}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def bit_difference(a, b):
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError("expected paired FP32 arrays of the same shape")
    return {
        "different": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
        "total": a.size, "max_abs": float(np.abs(a.astype(np.float64) - b).max()),
    }


def rounded_dot(inputs, weight, order):
    """Round each FP32 product and addition separately, without a fused multiply-add."""
    product = inputs[:, None, :] * weight[None, :, :]
    if order == "pairwise":
        while product.shape[-1] > 1:
            width = product.shape[-1]
            paired = product[..., :width - width % 2:2] + product[..., 1:width:2]
            product = np.concatenate((paired, product[..., -1:]), axis=-1) if width % 2 else paired
        return product[..., 0]
    if order not in ("forward", "reverse"):
        raise ValueError(f"unknown summation order: {order}")
    indices = range(product.shape[-1])
    if order == "reverse":
        indices = reversed(indices)
    total = np.zeros(product.shape[:-1], dtype=np.float32)
    for index in indices:
        total += product[..., index]
    return total


def replay(path, cpu, cuda, operation):
    import torch

    torch.set_num_threads(CONFIG["threads"])
    torch.use_deterministic_algorithms(True)
    with np.load(path, allow_pickle=False) as file:
        x, w, b = (file[key] for key in ("inputs", "weight", "bias"))
    expected = [next(entry for entry in arm["operators"] if entry["name"] == operation["name"]) for arm in (cpu, cuda)]
    if any(entry["operands"] != fingerprint((x, w, b)) for entry in expected):
        raise ValueError("saved operands do not match both native runs")

    def compute(device, x, w, b):
        a, weight, bias = (torch.from_numpy(val).to(device) for val in (x, w, b))
        with torch.no_grad():
            linear = torch.nn.functional.linear(a, weight, bias)
            dot = a @ weight.T
            return native_state((linear, dot, dot + bias))

    devices = ("cpu", "cuda")
    results = [compute(device, x, w, b) for device in devices]
    if any(fingerprint(result[0]) != entry["output"] for result, entry in zip(results, expected, strict=True)):
        raise ValueError("isolated replay did not reproduce both first-forward outputs")
    left, right = results
    orders = ("forward", "reverse", "pairwise")
    candidates = {
        order: [bit_difference(rounded_dot(x, w, order), result[1])["different"] for result in results]
        for order in orders
    }
    probes = []
    for slots in PROBES:
        # Exact products, no bias, same matrix shapes; all placements have exact sum one.
        px, pw = np.zeros_like(x), np.zeros_like(w)
        px[:, slots] = 1
        pw[:, slots] = (2**24, 1, -(2**24))
        zero = np.zeros_like(b)
        native = [compute(device, px, pw, zero)[1] for device in devices]
        fixed = {order: rounded_dot(px, pw, order) for order in orders}
        probes.append({
            "slots": slots, "outputs": [np.unique(result).tolist() for result in native],
            "different": bit_difference(*native)["different"],
            "fixed_matches": [[order for order in orders if bit_difference(fixed[order], result)["different"] == 0]
                              for result in native],
        })
    return {
        "linear": bit_difference(left[0], right[0]), "without_bias": bit_difference(left[1], right[1]),
        "split_matches_linear": [bit_difference(result[0], result[2])["different"] == 0 for result in results],
        "dot_candidates": candidates, "probes": probes,
    }


def compare_runs(left, right):
    if left["dataset_hash"] != right["dataset_hash"] or len(left["steps"]) != len(right["steps"]):
        raise ValueError("training runs cannot be aligned")
    return {
        "operator": first_operation(left["operators"], right["operators"]),
        "training": first_mismatch(left, right),
        "final_model_matches": left["final"]["model"] == right["final"]["model"],
        "final_optimizer_matches": left["final"]["optimizer"] == right["final"]["optimizer"],
        "labels_changed": sum(a != b for a, b in zip(left["predictions"], right["predictions"], strict=True)),
        "held_out": len(left["predictions"]),
    }


def report(result):
    native, shared, math = (result[key] for key in ("native", "shared", "replay"))
    lines = [
        "# Replay the first CPU/GPU training difference", "",
        f"Digits MLP, FP32, {result['gpu']}; seed 0 and one CPU thread. All arms used deterministic "
        "PyTorch algorithms and the same CPU-generated initial weights and batch order. No training fault was injected. "
        f"Each arm trained for {result['steps']} updates in a fresh process.", "",
        "| CPU vs GPU | First different call in step 1 | Inputs to that call | First training-stage difference | Final model matches | Held-out labels changed |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for name, compared in (("Native", native), ("One shared Linear", shared)):
        op, first = compared["operator"], compared["training"]
        operator = f"`{op['name']}` ({op['operator']})" if op else "None"
        inputs = ("match" if op["same_operands"] else "differ") if op else "N/A"
        stage = f"Step {first['step']}, `{first['stage']}`" if first else "None"
        same = "yes" if compared["final_model_matches"] else "no"
        lines.append(
            f"| {name} | {operator} | {inputs} | {stage} | {same} "
            f"| {compared['labels_changed']}/{compared['held_out']} |"
        )
    lines.extend([
        "",
        f"The intervention routes only layer `{result['layer']}` through the same CPU linear operation in both "
        "runs, including autograd for that layer. The CPU-only repeat with this substitution matched the native CPU "
        "trace, final model and optimizer, and held-out labels. Other layers still ran on the original device.", "",
        "## Replay on identical operands", "",
        f"The isolated biased linear replay reproduced both recorded output fingerprints for inputs "
        f"`{result['input_shape']}` and weights `{result['weight_shape']}`.", "",
        "| Comparison | Different FP32 entries | Maximum absolute difference |",
        "| --- | ---: | ---: |",
    ])
    for name, key in (("Native linear", "linear"), ("Matrix product without bias", "without_bias")):
        item = math[key]
        lines.append(f"| {name} | {item['different']}/{item['total']} | {item['max_abs']:.3g} |")
    if all(math["split_matches_linear"]):
        lines.extend(["", "Adding the bias separately reproduced the native linear fingerprints on both backends. "
                      "The disagreement was already present in the matrix product."])
    else:
        lines.extend(["", "The bias-free product also helps distinguish the dot product from the full linear epilogue. "
                      "The separated bias path did not reproduce the full result on both backends."])
    lines.extend([
        "", "## Accumulation-order control", "",
        "Keep the real matrix shapes but use exact products comprising only 2^24, 1 and -2^24. "
        "The exact sum is one for every placement. Bias is zero, so the test isolates the sum of products.",
        "", "| Nonzero product indices | Native CPU | Native CUDA | FP32 reference order(s) matching CPU / CUDA |",
        "| --- | --- | --- | --- |",
    ])
    for probe in math["probes"]:
        slots = ", ".join(map(str, probe["slots"]))
        outputs = [" / ".join(f"{x:g}" for x in values) for values in probe["outputs"]]
        match = " / ".join(", ".join(orders) or "none" for orders in probe["fixed_matches"])
        lines.append(f"| {slots} | {outputs[0]} | {outputs[1]} | {match} |")
    lines.extend([
        "",
        "On the original training operands, separately rounded FP32 dot products produced the following "
        "mismatch counts. Lower means a closer bitwise match to that native result, not more accurate predictions.",
        "", "| Reference order | CPU mismatches | CUDA mismatches |",
        "| --- | ---: | ---: |",
    ])
    for order, (cpu_count, cuda_count) in math["dot_candidates"].items():
        lines.append(f"| {order} | {cpu_count} | {cuda_count} |")
    lines.extend([
        "",
        "A different grouping or order of additions is sufficient to reproduce the cancellation behavior in the "
        "controlled probe. This does not recover the native kernels' full accumulation trees or establish their exact "
        "rounding choices on the training operands. The shared CPU call is a diagnostic intervention, not a fast "
        "or general cross-device determinism mode.",
        "",
        "Related work: [Taming Bitwise Behavior in GPU Kernels with Tensor Core](https://arxiv.org/abs/2609.11356) "
        "uses controlled arithmetic probes and additionally reconstructs and verifies supported GPU kernels. "
        "This study does not reproduce the paper's Tensor Core or compiler results.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--layer", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        record(args.worker, args.out, args.layer)
        return
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty")
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = env["CUBLAS_WORKSPACE_CONFIG"]
    runs = {}

    def run(arm, layer=None):
        print(f"Training digits MLP: {arm}", flush=True)
        subprocess.run([
            sys.executable, "-m", "rundelta.operation_replay", "--out", str(args.out), "--worker", arm,
            *(["--layer", layer] if layer is not None else []),
        ], check=True, env=env)
        runs[arm] = json.loads((args.out / f"{arm}.json").read_text(encoding="utf-8"))

    for arm in ARMS[:2]:
        run(arm)
    cpu, cuda = runs["cpu-native"], runs["cuda-native"]
    native = compare_runs(cpu, cuda)
    operation = native["operator"]
    if not operation or not operation["same_operands"] or operation["operator"] != "Linear":
        raise ValueError(f"did not find a paired Linear to replay: {operation!r}")
    if native["training"] is None or native["training"]["step"] != 1 or native["training"]["stage"] != "forward":
        raise ValueError("did not reproduce the existing first-step forward mismatch")
    layer = operation["name"]
    for arm in ARMS[2:]:
        run(arm, layer)
    control = compare_runs(cpu, runs["cpu-shared"])
    if (control["operator"] or control["training"] or control["labels_changed"]
            or not control["final_model_matches"] or not control["final_optimizer_matches"]):
        raise ValueError("the shared CPU call changed the CPU control, so the intervention is not isolated")
    path = args.out / "operands.npz"
    math = replay(path, cpu, cuda, operation)
    with np.load(path, allow_pickle=False) as file:
        input_shape, weight_shape = (list(file[key].shape) for key in ("inputs", "weight"))
    summary = {
        "layer": layer, "input_shape": input_shape, "weight_shape": weight_shape,
        "gpu": cuda["device"]["name"], "steps": len(cpu["steps"]), "native": native, "replay": math,
        "shared": compare_runs(runs["cpu-shared"], runs["cuda-shared"]),
    }
    write_report = report(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(write_report, encoding="utf-8")
    if args.report:
        args.report.write_text(write_report, encoding="utf-8")
    print(write_report, end="")


if __name__ == "__main__":
    main()
