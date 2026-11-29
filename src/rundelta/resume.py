"""Run the uninterrupted, clean resume, and lost-sampler-position controls."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .fingerprint import fingerprint
from .model_diff import BASE_FILES, fetch, weight_digest
from .trajectory import first_mismatch
from .worker import environment, native_state

MODES = ("reference", "clean", "reset-sampler")
STEPS = 8
BOUNDARY = 4
MAX_TOKENS = 32
LORA_RANK = 4


def digest(value):
    return fingerprint(native_state(value))


def rng_snapshot(torch, device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def save_checkpoint(torch, path, settings, step, order, cursor, trainable, optimizer, device, *, generators=None):
    torch.save({
        "settings": settings, "step": step, "order": order, "cursor": cursor,
        "adapter": {name: param.detach().cpu() for name, param in trainable.items()},
        "optimizer": optimizer.state_dict(), "rng": rng_snapshot(torch, device),
        "generators": {name: generator.get_state() for name, generator in (generators or {}).items()},
    }, path)


def restore_checkpoint(torch, path, settings, trainable, optimizer, device, *, reset_sampler=False, generators=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["settings"] != settings or checkpoint["step"] != BOUNDARY:
        raise ValueError("checkpoint does not match this experiment")
    if checkpoint["cursor"] != BOUNDARY or len(checkpoint["order"]) < STEPS:
        raise ValueError("checkpoint sampler position or permutation is invalid")
    if list(trainable) != list(checkpoint["adapter"]):
        raise ValueError("checkpoint adapter parameter names or order do not match")
    with torch.no_grad():
        for name, parameter in trainable.items():
            saved = checkpoint["adapter"][name]
            if parameter.shape != saved.shape or parameter.dtype != saved.dtype:
                raise ValueError(f"checkpoint tensor does not match {name}")
            parameter.copy_(saved)
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"]["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(checkpoint["rng"]["cuda"], device)
    for name, generator in (generators or {}).items():
        generator.set_state(checkpoint["generators"][name])
    return checkpoint["order"], 0 if reset_sampler else checkpoint["cursor"]


def worker(mode, manifest_path, out, device_name):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref = manifest["base"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    base = fetch(ref, BASE_FILES)
    if weight_digest(base / "model.safetensors") != ref["weights_sha256"]:
        raise ValueError("base weights do not match the manifest")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    def encode(texts):
        return [
            tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS)
            for text in texts
        ]

    train, held_out = encode(manifest["train"]), encode(manifest["held_out"])
    if len(train) < STEPS or not held_out or any(len(ids) < 2 for ids in train + held_out):
        raise ValueError("need at least eight training sequences and one held-out sequence of two or more tokens")
    settings = {
        "base": ref,
        "dataset_hash": fingerprint({"train": train, "held_out": held_out}),
        "device": device.type,
        "torch": str(torch.__version__),
        "steps": STEPS,
        "boundary": BOUNDARY,
        "lora_rank": LORA_RANK,
        "lora_dropout": 0.1,
    }
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float32, local_files_only=True, use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
    )
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=LORA_RANK, lora_alpha=8,
        lora_dropout=settings["lora_dropout"], target_modules=["q_proj", "v_proj"],
    )).to(device).train()
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-3, foreach=False, fused=False)
    checkpoint_path = out / "checkpoint.pt"

    def hashes():
        return {
            "model": digest(trainable),
            "optimizer": digest(optimizer.state_dict()),
            "rng": digest(rng_snapshot(torch, device)),
        }

    if mode == "reference":
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(1)).tolist()
        cursor, completed = 0, 0
    else:
        order, cursor = restore_checkpoint(
            torch, checkpoint_path, settings, trainable, optimizer, device, reset_sampler=(mode == "reset-sampler"),
        )
        boundary_hashes, boundary_cursor = hashes(), cursor
        completed = BOUNDARY

    steps = []
    for step in range(completed + 1, STEPS + 1):
        sample = order[cursor]
        cursor += 1
        ids = torch.tensor([train[sample]], device=device)
        optimizer.zero_grad(set_to_none=True)
        entry = None
        if step > BOUNDARY:
            entry = {
                "step": step, "epoch": 1, "batch": step, "sample": sample,
                "batch_data": digest({"sample": sample, "input_ids": ids}),
            }
        logits = model(input_ids=ids, use_cache=False).logits
        if entry is not None:
            entry["forward"] = digest(logits)
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
        if entry is not None:
            entry["loss"] = digest(loss)
        loss.backward()
        if entry is not None:
            entry["gradients"] = digest({name: param.grad for name, param in trainable.items()})
        optimizer.step()
        if entry is not None:
            entry["update"] = digest({"model": trainable, "optimizer": optimizer.state_dict()})
            steps.append(entry)
        if mode == "reference" and step == BOUNDARY:
            boundary_hashes, boundary_cursor = hashes(), cursor
            save_checkpoint(torch, checkpoint_path, settings, step, order, cursor, trainable, optimizer, device)

    final = hashes()
    gpu_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.eval()
    predictions, nll = [], 0.0
    with torch.inference_mode():
        for text in held_out:
            ids = torch.tensor([text], device=device)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
            nll += torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum").item()
            predictions.extend(logits.argmax(dim=-1).tolist())
    result = {
        "settings": settings, "environment": environment(), "mode": mode,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_allocated_bytes": gpu_peak,
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "cursor": boundary_cursor, "initial": boundary_hashes, "steps": steps, "final": final,
        "held_out": {"mean_nll": nll / len(predictions), "predictions": predictions},
    }
    (out / f"{mode}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_runs(reference, clean, broken):
    expected = list(range(BOUNDARY + 1, STEPS + 1))
    for candidate in (reference, clean, broken):
        if candidate["settings"] != reference["settings"] or [step["step"] for step in candidate["steps"]] != expected:
            raise ValueError("resume trace does not cover the same workload and steps")
        if candidate["initial"] != reference["initial"]:
            raise ValueError("model, optimizer, or RNG already differed at the resume boundary")
    if clean["cursor"] != reference["cursor"] or broken["cursor"] != 0:
        raise ValueError("sampler-position control did not apply")
    if first_mismatch(reference, clean) is not None or reference["final"] != clean["final"]:
        raise ValueError("clean resume did not reproduce the reference")
    if reference["held_out"] != clean["held_out"]:
        raise ValueError("clean resume did not reproduce held-out results")
    first = first_mismatch(reference, broken)
    if not first or (first["step"], first["stage"]) != (BOUNDARY + 1, "batch_data"):
        raise ValueError("lost sampler position was not detected in the first resumed batch")
    return first


def report(reference, clean, broken) -> str:
    first = verify_runs(reference, clean, broken)
    a, b = reference["held_out"], broken["held_out"]
    predictions = a["predictions"]
    changed = sum(x != y for x, y in zip(predictions, b["predictions"], strict=True))
    settings = reference["settings"]
    device = reference["gpu"] or "CPU"
    lines = [
        f"# SmolLM2 checkpoint resume: {device}", "",
        f"PyTorch {settings['torch']}, FP32, {reference['trainable_parameters']:,} trainable LoRA parameters, "
        f"batch size 1, up to {MAX_TOKENS} tokens. A fresh process ran each arm.",
        f"Base: [{settings['base']['repo']}](https://huggingface.co/{settings['base']['repo']}/tree/{settings['base']['revision']}).",
        "",
        "The reference saved a checkpoint after step 4 and continued. Both resumes restored its LoRA weights, "
        "AdamW state, RNG state, and sample permutation. Only the broken resume restarted the sampler cursor at zero.",
        "",
        f"- **Clean resume:** all {len(clean['steps'])} resumed steps and all final hashes matched the reference.",
        f"- **Lost sampler position:** first mismatch at step {first['step']}, batch data. Expected sample "
        f"{reference['steps'][0]['sample']}, got sample {broken['steps'][0]['sample']} (zero-based IDs).",
        f"- **Held-out effect:** {changed}/{len(predictions)} top-token predictions changed. Mean next-token NLL "
        f"(lower is better): {a['mean_nll']:.6f} reference, {b['mean_nll']:.6f} broken resume.",
    ]
    if reference["peak_cuda_allocated_bytes"] is not None:
        peak = max(arm["peak_cuda_allocated_bytes"] for arm in (reference, clean, broken)) / 2**20
        lines.append(f"- **Peak PyTorch CUDA allocation:** {peak:.1f} MiB, excluding context and non-PyTorch allocations.")
    lines.extend(["", "This is a resume-correctness check on a small authored corpus, not a language-quality benchmark."])
    return "\n".join(lines) + "\n"


def run_arms(module, modes, device, out, *worker_args):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for mode in modes:
        print(f"Training: {mode}", flush=True)
        subprocess.run([
            sys.executable, "-m", module, *worker_args, "--device", device,
            "--out", str(out), "--worker", mode,
        ], check=True, env=env)
    return [json.loads((out / f"{mode}.json").read_text(encoding="utf-8")) for mode in modes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(args.worker, args.manifest, args.out, args.device)
            return
        runs = run_arms("rundelta.resume", MODES, args.device, args.out, str(args.manifest))
        result = report(*runs)
        (args.out / "report.md").write_text(result, encoding="utf-8")
        if args.report is not None:
            args.report.write_text(result, encoding="utf-8")
        print(result, end="")
    except (OSError, RuntimeError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"resume: {exc}\n")


if __name__ == "__main__":
    main()
