"""Trace a pretrained visual question answering model on CPU and CUDA."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

from .model_diff import fetch, weight_digest
from .resume import digest
from .trajectory import first_mismatch
from .worker import environment

MODEL = {
    "repo": "microsoft/git-base-vqav2",
    "revision": "a1847946b7f6bd5aa92d1326714d50dd7b11aad0",
    "sha256": "d6fe0c0b99e7a8018f3097e536415393f3c7023129511eb7eee6e15b41fe4f50",
}
MODEL_FILES = (
    "config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)
PHOTO_REVISION = "e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae"
PHOTO_TREE = f"https://github.com/scikit-image/scikit-image/tree/{PHOTO_REVISION}/skimage/data"
PHOTO_RAW = f"https://raw.githubusercontent.com/scikit-image/scikit-image/{PHOTO_REVISION}/skimage/data"
PHOTO_HASHES = {
    "astronaut.png": "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    "coffee.png": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    "chelsea.png": "596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb",
    "rocket.jpg": "c2dd0de7c538df8d111e479619b129464d0269d0ae5fd18ca91d33a7fdfea95c",
}
STAGES = (
    "batch_data", "processed_inputs", "vision_encoder", "image_projection", "decoder",
    "logits", "loss", "gradients", "update",
)


@dataclass(frozen=True)
class Example:
    photo: str
    question: str
    answer: str


TRAIN = (
    Example("chelsea.png", "What animal is in this photo?", "cat"),
    Example("rocket.jpg", "What vehicle is shown?", "rocket"),
    Example("chelsea.png", "Is there a cat in the photo?", "yes"),
    Example("rocket.jpg", "Is there a cat in the photo?", "no"),
)
EVAL = (
    Example("astronaut.png", "Is there a person in the photo?", "yes"),
    Example("coffee.png", "Is there a person in the photo?", "no"),
    Example("astronaut.png", "Is there a cup in the photo?", "no"),
    Example("coffee.png", "Is there a cup in the photo?", "yes"),
)


def image_bytes(cache: Path, photo: str) -> bytes:
    path = cache / photo
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(f"{PHOTO_RAW}/{photo}", timeout=30) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != PHOTO_HASHES[photo]:
        raise ValueError(f"{photo}: unexpected photo bytes")
    if not path.is_file():
        path.write_bytes(data)
    return data


def run(device_name: str, image_cache: Path) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, GitForCausalLM

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    snapshot = fetch(MODEL, MODEL_FILES)
    if weight_digest(snapshot / "model.safetensors") != MODEL["sha256"]:
        raise ValueError("GIT weights do not match the pinned artifact")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model, loading = GitForCausalLM.from_pretrained(
        snapshot, dtype=torch.float32, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("GIT checkpoint did not load completely")
    model.requires_grad_(False).eval()
    model.git.encoder.layer[-1].requires_grad_(True)
    model.to(device)
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, foreach=False, fused=False)

    image_cache.mkdir(parents=True, exist_ok=True)
    sources = {photo: image_bytes(image_cache, photo) for photo in PHOTO_HASHES}
    pixels = {}
    for photo, data in sources.items():
        with Image.open(io.BytesIO(data)) as image:
            pixels[photo] = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values

    def prompt(question):
        tokens = processor.tokenizer(question, add_special_tokens=False).input_ids
        return [processor.tokenizer.cls_token_id, *tokens]

    def state_hashes():
        return {"model": digest(parameters), "optimizer": digest(optimizer.state_dict())}

    def record(stage, unpack=lambda value: value):
        def hook(_module, _inputs, output):
            stages[stage] = digest(unpack(output))
        return hook

    stages = {}
    initial = state_hashes()
    steps = []
    handles = [
        model.git.image_encoder.register_forward_hook(record("vision_encoder", lambda x: x.last_hidden_state)),
        model.git.visual_projection.register_forward_hook(record("image_projection")),
    ]
    try:
        for step, case in enumerate(TRAIN, start=1):
            stages.clear()
            target = processor.tokenizer(case.answer, add_special_tokens=False).input_ids
            target = [*target, processor.tokenizer.sep_token_id]
            ids = torch.tensor([[*prompt(case.question), *target]], device=device)
            image = pixels[case.photo].to(device)
            entry = {
                "step": step, "epoch": 1, "batch": step,
                "batch_data": digest((PHOTO_HASHES[case.photo], case.question, case.answer)),
                "processed_inputs": digest((image, ids, target)),
            }
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=ids, pixel_values=image, use_cache=False, output_hidden_states=True,
                logits_to_keep=len(target) + 1,
            )
            # Predict the answer and its terminator, not the question or the final position.
            logits = output.logits[0, :-1]
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device=device))
            entry.update(
                **stages, decoder=digest(output.hidden_states[-1][:, -ids.size(1):]),
                logits=digest(logits), loss=digest(loss), loss_value=loss.item(),
            )
            loss.backward()
            entry["gradients"] = digest({name: param.grad for name, param in parameters.items()})
            optimizer.step()
            entry["update"] = digest(state_hashes())
            steps.append(entry)
    finally:
        for handle in handles:
            handle.remove()

    predictions = []
    with torch.inference_mode():
        for case in EVAL:
            ids = torch.tensor([prompt(case.question)], device=device)
            generated = model.generate(
                input_ids=ids, pixel_values=pixels[case.photo].to(device), do_sample=False, max_new_tokens=6,
            )
            completion = processor.tokenizer.decode(generated[0, ids.size(1):], skip_special_tokens=True)
            predictions.append(dict(photo=case.photo, question=case.question, answer=completion))
    return {
        "device": device.type, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "environment": environment(), "transformers": version("transformers"),
        "artifacts": {"model": MODEL, "photos": PHOTO_HASHES},
        "parameters": sum(param.numel() for param in model.parameters()),
        "trainable_parameters": sum(param.numel() for param in parameters.values()),
        "initial": initial, "steps": steps, "final": state_hashes(), "predictions": predictions,
    }


def normalized_answers(predictions):
    if [(p["photo"], p["question"]) for p in predictions] != [(c.photo, c.question) for c in EVAL]:
        raise ValueError("held-out photo and question pairs do not align")
    return [p["answer"].strip().casefold().rstrip(".!?") for p in predictions]


def grounding(answers):
    pairs = {}
    for case, answer in zip(EVAL, answers, strict=True):
        pairs.setdefault(case.question, []).append(answer == case.answer)
    return sum(sum(pair) for pair in pairs.values()), sum(all(pair) for pair in pairs.values())


def compare(reference, candidate):
    if reference["artifacts"] != candidate["artifacts"]:
        raise ValueError("pretrained weights or photos differ between runs")
    for run in (reference, candidate):
        if [s["step"] for s in run["steps"]] != list(range(1, len(TRAIN) + 1)):
            raise ValueError("training trace is incomplete")
    left, right = reference["predictions"], candidate["predictions"]
    normalized_left, normalized_right = normalized_answers(left), normalized_answers(right)
    correct, grounded_pairs = grounding(normalized_right)
    return {
        "first": first_mismatch(reference, candidate, stages=STAGES),
        "same_final": reference["final"] == candidate["final"],
        "raw_changes": sum(a["answer"] != b["answer"] for a, b in zip(left, right, strict=True)),
        "normalized_changes": sum(a != b for a, b in zip(normalized_left, normalized_right, strict=True)),
        "correct": correct, "grounded_pairs": grounded_pairs,
    }


def report(runs):
    reference = runs["cpu-reference"]
    lines = [
        "# Visual question answering: CPU repeat and device comparison", "",
        f"Pretrained [GIT-base VQAv2](https://huggingface.co/{MODEL['repo']}/tree/{MODEL['revision']}), "
        f"{reference['parameters']:,} parameters. FP32 throughout. Four answer-only updates at batch size one "
        f"(AdamW, learning rate 1e-5); only the final decoder block ({reference['trainable_parameters']:,} parameters) "
        "was trainable. The vision encoder, image projection and remaining decoder weights were frozen.",
        f"Photos: [scikit-image examples]({PHOTO_TREE}). Train on the cat and rocket; "
        "evaluate on the astronaut and coffee photos. Held-out prompts are repeated verbatim on both photos.",
        f"PyTorch {reference['environment']['packages']['torch']}; Transformers {reference['transformers']}. "
        "A fresh process per run. Each run trained and decoded on the same device, with no injected fault.", "",
        "| Run vs CPU reference | First difference | Final trainable state matches | Raw / normalized answer changes | Correct answers | Correct image swaps |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for name, run in runs.items():
        result = compare(reference, run)
        first = result["first"]
        where = "None" if first is None else (
            f"Step {first['step']}, `{first['stage']}`" if first["step"] else f"Initial `{first['stage']}`"
        )
        same = "yes" if result["same_final"] else "no"
        label = run["gpu"] or name
        if name == "cpu-repeat" and (first is not None or not result["same_final"] or result["raw_changes"]):
            label += " (repeatability control did not match)"
        lines.append(
            f"| {label} | {where} | {same} | {result['raw_changes']} / {result['normalized_changes']} "
            f"| {result['correct']}/{len(EVAL)} | {result['grounded_pairs']}/{len(EVAL) // 2} |"
        )
    lines.extend(["", "## Held-out answers", "",
                  "| Photo | Question | Expected | " + " | ".join(runs) + " |",
                  "| --- | --- | --- |" + " --- |" * len(runs)])
    labels = [normalized_answers(run["predictions"]) for run in runs.values()]
    for index, case in enumerate(EVAL):
        values = " | ".join((answers[index] or "(empty)").replace("|", r"\|") for answers in labels)
        lines.append(f"| `{case.photo}` | {case.question} | {case.answer} | {values} |")
    lines.extend([
        "",
        "An image swap is correct only if the same question gets both opposite answers right. "
        "Raw comparisons use the decoded answers unchanged; scoring ignores casing, surrounding whitespace and terminal punctuation. "
        "Higher correctness is better. This is a grounding check on two held-out photos, not a VQA benchmark or evidence "
        "that the photos were absent from pretraining. A first differing stage identifies where to look, not the exact operation or a fault.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--image-cache", type=Path)
    parser.add_argument("--with-cuda", action="store_true")
    parser.add_argument("--worker", choices=("cpu-reference", "cpu-repeat", "cuda"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = run("cuda" if args.worker == "cuda" else "cpu", args.image_cache or args.out / "images")
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        (args.out / f"{args.worker}.json").write_text(text, encoding="utf-8")
        return
    arms = ["cpu-reference", "cpu-repeat", *(["cuda"] if args.with_cuda else [])]
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    runs = {}
    for arm in arms:
        print(f"Training GIT: {arm}", flush=True)
        subprocess.run([
            sys.executable, "-m", "rundelta.vision_language", "--out", str(args.out), "--worker", arm,
            *(["--image-cache", str(args.image_cache)] if args.image_cache else []),
        ], check=True, env=env)
        runs[arm] = json.loads((args.out / f"{arm}.json").read_text(encoding="utf-8"))
    text = report(runs)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
