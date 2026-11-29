"""Compare two published linear LoRA adapters on one pinned Hugging Face base."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

BASE_FILES = (
    "config.json", "generation_config.json", "merges.txt", "model.safetensors",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
ARMS = ("base", "left", "right")
LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


def validate_manifest(manifest: dict) -> None:
    for name in ARMS:
        ref = manifest[name]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", ref["repo"]) or not re.fullmatch(r"[0-9a-f]{40}", ref["revision"]):
            raise ValueError(f"{name} requires a public Hub repo ID and a full commit SHA")
    probes = manifest["probes"]
    if not probes or len({probe["name"] for probe in probes}) != len(probes):
        raise ValueError("provide at least one probe, with unique names")
    for probe in probes:
        if not probe["prefix"].strip() or len(set(probe["choices"])) < 2 or any(not c.strip() for c in probe["choices"]):
            raise ValueError(f"{probe['name']}: provide a prefix and at least two different continuations")


def check_adapter(config: dict, base: dict) -> bool:
    if config["base_model_name_or_path"] != base["repo"]:
        raise ValueError("adapter declares a different base model")
    revision = config.get("revision")
    if revision is not None and revision != base["revision"]:
        raise ValueError("adapter declares a different or unpinned base revision")
    if (config.get("peft_type"), config.get("task_type")) != ("LORA", "CAUSAL_LM"):
        raise ValueError("only causal-LM LoRA adapters are supported")
    unsupported = ("use_dora", "use_qalora", "use_bdlora", "lora_bias", "fan_in_fan_out", "modules_to_save",
                   "layer_replication", "target_parameters", "trainable_token_indices", "alora_invocation_tokens")
    if config.get("bias", "none") != "none" or any(config.get(key) for key in unsupported):
        raise ValueError("only linear LoRA deltas without extra saved parameters are supported")
    return revision == base["revision"]


def delta_metrics(left: np.ndarray | None, right: np.ndarray | None) -> dict:
    a = None if left is None else left.astype(np.float64).ravel()
    b = None if right is None else right.astype(np.float64).ravel()
    an = 0.0 if a is None else float(np.linalg.norm(a))
    bn = 0.0 if b is None else float(np.linalg.norm(b))
    if a is None or b is None:
        distance = an + bn
        cosine = None
    else:
        if left.shape != right.shape:
            raise ValueError("incompatible delta shapes")
        distance = float(np.linalg.norm(a - b))
        cosine = float(np.clip(np.dot(a, b) / (an * bn), -1, 1)) if an and bn else None
    if not all(map(math.isfinite, (an, bn, distance))) or (cosine is not None and not math.isfinite(cosine)):
        raise ValueError("nonfinite adapter delta")
    return {"left_norm": an, "right_norm": bn, "difference_norm": distance, "cosine": cosine}


def js_bits(log_a: np.ndarray, log_b: np.ndarray) -> float:
    a, b = log_a.astype(np.float64), log_b.astype(np.float64)
    middle = np.logaddexp(a, b) - math.log(2)
    value = np.sum(np.exp(a) * (a - middle) + np.exp(b) * (b - middle)) / (2 * math.log(2))
    return float(np.clip(value, 0, 1))


def fetch(ref: dict, files: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=ref["repo"], revision=ref["revision"], allow_patterns=list(files), token=False,
    ))


def weight_digest(path: Path) -> str:
    if not path.is_file() or path.stat().st_size < 8:
        raise ValueError(f"missing or incomplete {path.name}; retry with HTTP in a fresh Hub cache")
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def check_adapter_keys(keys: list[str]) -> None:
    if not keys or any(not key.endswith(LORA_SUFFIXES) for key in keys):
        raise ValueError("adapter weights contain non-LoRA tensors or are empty")
    a, b = (
        {key.removesuffix(suffix) for key in keys if key.endswith(suffix)}
        for suffix in LORA_SUFFIXES
    )
    if a != b:
        raise ValueError("adapter weights must have paired LoRA A and B matrices")


def verify_loaded_adapter(model, path: Path, name: str) -> None:
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(path / "adapter_model.safetensors")
    loaded = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
    if saved.keys() != loaded.keys():
        raise ValueError(f"{name}: expected only matching linear LoRA A and B tensors")
    if any(not torch.equal(value.to(loaded[key].dtype), loaded[key].detach().cpu()) for key, value in saved.items()):
        raise ValueError(f"{name}: loaded weights do not match the published adapter tensors")


def compare_layers(model) -> tuple[dict, list]:
    import torch
    from peft.tuners.lora.layer import LoraLayer

    groups: dict[str, Counter] = {}
    layers = []
    with torch.inference_mode():
        for name, layer in model.named_modules():
            if not isinstance(layer, LoraLayer):
                continue
            if not isinstance(layer.get_base_layer(), torch.nn.Linear):
                raise ValueError("this comparison supports linear target modules only")
            present = [arm for arm in ("left", "right") if arm in layer.lora_A]
            if not present:
                raise ValueError(f"{name}: no supported LoRA matrices")
            deltas = [
                layer.get_delta_weight(arm).detach().cpu().numpy() if arm in present else None
                for arm in ("left", "right")
            ]
            group = groups.setdefault(name.rsplit(".", 1)[-1], Counter(left=0, right=0, shared=0))
            group.update(present)
            group["shared"] += len(present) == 2
            layers.append({"layer": name.removeprefix("base_model.model."), **delta_metrics(*deltas)})
    if not layers:
        raise ValueError("no supported layers were loaded")
    return groups, sorted(layers, key=lambda row: (-row["difference_norm"], row["layer"]))


def score_probes(model, tokenizer, probes: list[dict]) -> list:
    import torch

    encoded = [
        (probe, tokenizer.encode(probe["prefix"], add_special_tokens=False),
         [tokenizer.encode(choice, add_special_tokens=False) for choice in probe["choices"]])
        for probe in probes
    ]
    if any(not prefix or any(not ids for ids in choices) for _, prefix, choices in encoded):
        raise ValueError("each probe part must encode to at least one token")
    scores = [{} for _ in encoded]
    distributions = [{} for _ in encoded]

    def log_probs(ids):
        logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
        return logits.log_softmax(dim=-1)

    def score_arm(arm):
        for (probe, prefix, choices), result, next_tokens in zip(encoded, scores, distributions, strict=True):
            next_logs = log_probs(prefix)[-1]
            next_tokens[arm] = next_logs.numpy().copy()
            option_scores = []
            for choice in choices:
                if len(choice) == 1:
                    mean = next_logs[choice[0]].item()
                else:
                    logs = log_probs(prefix + choice[:-1])[len(prefix) - 1:]
                    mean = logs.gather(1, torch.tensor(choice)[:, None]).mean().item()
                option_scores.append(mean)
            if not all(map(math.isfinite, option_scores)) or not torch.isfinite(next_logs).all():
                raise ValueError(f"{probe['name']}: nonfinite model scores")
            result[arm] = {
                "mean_logprob_nats": option_scores,
                "preferred_choice": int(np.argmax(option_scores)),
                "top_next_token": tokenizer.decode([int(next_logs.argmax())]),
            }

    with torch.inference_mode():
        with model.disable_adapter():
            score_arm("base")
        for arm in ("left", "right"):
            model.set_adapter(arm)
            score_arm(arm)
    return [
        {**probe, "scores": result, "js_bits": {
            f"{a}_vs_{b}": js_bits(logs[a], logs[b])
            for a, b in (("base", "left"), ("base", "right"), ("left", "right"))
        }}
        for (probe, _, _), result, logs in zip(encoded, scores, distributions, strict=True)
    ]


def run(manifest: dict) -> dict:
    validate_manifest(manifest)
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    pinned = {}
    paths = {}
    digests = {}
    for arm in ("left", "right"):
        path = fetch(manifest[arm], ADAPTER_FILES)
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        pinned[arm] = check_adapter(config, manifest["base"])
        weights = path / "adapter_model.safetensors"
        digests[arm] = weight_digest(weights)
        with safe_open(weights, framework="pt") as file:
            check_adapter_keys(file.keys())
        paths[arm] = path

    base = fetch(manifest["base"], BASE_FILES)
    base_config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if base_config.get("quantization_config"):
        raise ValueError("the base must be unquantized and use a single model.safetensors file")
    digests["base"] = weight_digest(base / "model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float32, use_safetensors=True, trust_remote_code=False, local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, paths["left"], adapter_name="left", local_files_only=True)
    model.load_adapter(paths["right"], adapter_name="right", local_files_only=True)
    model.eval()
    for arm, path in paths.items():
        verify_loaded_adapter(model, path, arm)
    groups, layers = compare_layers(model)
    return {
        "artifacts": {arm: {**manifest[arm], "weights_sha256": digests[arm]} for arm in ARMS},
        "training_base_revision_declared": pinned,
        "environment": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")},
        "module_counts": groups,
        "layers": layers,
        "probes": score_probes(model, tokenizer, manifest["probes"]),
    }


def markdown(result: dict) -> str:
    lines = ["# Model diff", ""]
    for arm, ref in result["artifacts"].items():
        lines.append(f"- **{arm.title()}:** [{ref['repo']}](https://huggingface.co/{ref['repo']}/tree/{ref['revision']})")
    for arm, known in result["training_base_revision_declared"].items():
        if not known:
            lines.append(f"- The {arm} adapter does not record the commit it was trained on. It was applied to the base linked above.")
    lines.extend([
        "",
        "## Where the weights changed",
        "",
        "| Target | Left | Right | Shared |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, counts in sorted(result["module_counts"].items()):
        lines.append(f"| `{name}` | {counts['left']} | {counts['right']} | {counts['shared']} |")
    lines.extend([
        "",
        "Largest differences between effective LoRA deltas (Frobenius norm). "
        "An untargeted layer has zero delta. Cosine compares direction only when both deltas are nonzero; "
        "a large difference is not a measure of importance.",
        "",
        "| Layer | Left norm | Right norm | Difference norm | Cosine |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in result["layers"][:6]:
        cosine = "n/a" if row["cosine"] is None else f"{row['cosine']:.3f}"
        lines.append(f"| `{row['layer']}` | {row['left_norm']:.3f} | {row['right_norm']:.3f} | "
                     f"{row['difference_norm']:.3f} | {cosine} |")
    lines.extend([
        "",
        "## What changed on shared inputs",
        "",
        "All arms use the base tokenizer and exactly the same prefix tokens. Preferences are based on "
        "mean log probability per continuation token. JS measures next-token distribution disagreement "
        "in bits (zero means identical), not correctness. These are hand-written probes, not a quality benchmark.",
        "",
        "| Probe | Base prefers | Left prefers | Right prefers | Left vs right JS (bits) |",
        "| --- | --- | --- | --- | ---: |",
    ])
    for row in result["probes"]:
        options = [row["choices"][row["scores"][arm]["preferred_choice"]].strip() for arm in ARMS]
        cells = [f"`{value.replace('|', '&#124;').replace(chr(10), ' ')}`" for value in options]
        lines.append(f"| {row['name']} | {' | '.join(cells)} | {row['js_bits']['left_vs_right']:.4f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = run(manifest)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "model-diff.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        (args.out / "model-diff.md").write_text(markdown(result), encoding="utf-8")
        print(f"Wrote Model Diff results to {args.out}.")
    except ImportError as exc:
        parser.exit(2, f"model diff requires the models extra: {exc}\n")
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"model diff: {exc}\n")


if __name__ == "__main__":
    main()
