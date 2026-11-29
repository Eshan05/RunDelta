"""Catch a lost augmentation RNG using an RGB classifier and real photo crops."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .model_diff import fetch, weight_digest
from .resume import BOUNDARY, STEPS, digest, restore_checkpoint, rng_snapshot, run_arms, save_checkpoint
from .trajectory import first_mismatch
from .worker import environment

MODES = ("reference", "clean", "reset-crop-rng")
PHOTOS = ("china.jpg", "flower.jpg")
PRETRAINED = {
    "repo": "apple/mobilevit-xx-small",
    "revision": "e8752773142588ffa0580c4b0445b1dfb15cb162",
    "weights_sha256": "635a7cdd86f6ffd9e6ceb2f0b5b5f1971af129d12cb693ef70fe2ac471ff6399",
}
MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
TILE = 96
CROP = 64
TILE_ORIGINS = [(y, x) for y in (72, 184) for x in (100, 260, 420)]


def random_crop(torch, tile, generator):
    y, x = torch.randint(TILE - CROP + 1, (2,), generator=generator).tolist()
    return tile[y:y + CROP, x:x + CROP], (y, x)


def load_pretrained(torch, device):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    snapshot = fetch(PRETRAINED, MODEL_FILES)
    if weight_digest(snapshot / "model.safetensors") != PRETRAINED["weights_sha256"]:
        raise ValueError("pretrained MobileViT weights do not match the pinned checkpoint")
    processor = AutoImageProcessor.from_pretrained(
        snapshot, backend="pil", local_files_only=True, trust_remote_code=False,
    )
    model, loading = AutoModelForImageClassification.from_pretrained(
        snapshot, dtype=torch.float32, use_safetensors=True, local_files_only=True,
        trust_remote_code=False, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("pretrained MobileViT did not load all model weights")
    model.requires_grad_(False)
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(PHOTOS))
    model.to(device).eval()
    model.classifier.train()
    return processor, model


def worker(mode, out, device_name):
    import torch
    from PIL import Image
    from sklearn.datasets import load_sample_image

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    photos = {name: load_sample_image(name) for name in PHOTOS}
    tiles = [
        (f"{name}:{y},{x}", torch.from_numpy(image[y:y + TILE, x:x + TILE].copy()), label)
        for label, (name, image) in enumerate(photos.items())
        for y, x in TILE_ORIGINS
    ]
    processor, model = load_pretrained(torch, device)
    backbone_hash = digest(model.base_model.state_dict())
    settings = {
        "device": device.type, "torch": str(torch.__version__),
        "dataset_hash": digest(photos), "tile_origins": [list(origin) for origin in TILE_ORIGINS],
        "crop_size": CROP, "steps": STEPS, "boundary": BOUNDARY,
        "pretrained": PRETRAINED, "backbone_hash": backbone_hash,
    }
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-3, foreach=False, fused=False)
    crop_rng = torch.Generator().manual_seed(2)
    checkpoint = out / "checkpoint.pt"

    def hashes():
        return {
            "model": digest(parameters),
            "optimizer": digest(optimizer.state_dict()),
            "rng": digest(rng_snapshot(torch, device)),
        }

    if mode == "reference":
        order = torch.randperm(len(tiles), generator=torch.Generator().manual_seed(1)).tolist()
        cursor, completed = 0, 0
    else:
        generators = {"crop": crop_rng} if mode == "clean" else None
        order, cursor = restore_checkpoint(
            torch, checkpoint, settings, parameters, optimizer, device, generators=generators,
        )
        initial, initial_crop_rng = hashes(), digest(crop_rng.get_state())
        boundary_cursor, completed = cursor, BOUNDARY

    steps = []
    for step in range(completed + 1, STEPS + 1):
        sample, tile, label = tiles[order[cursor]]
        cursor += 1
        crop, offset = random_crop(torch, tile, crop_rng)
        crop_image = Image.fromarray(crop.numpy())
        pixels = processor(images=crop_image, return_tensors="pt")["pixel_values"].to(device)
        target = torch.tensor([label], device=device)
        entry = None
        if step > BOUNDARY:
            entry = {
                "step": step, "epoch": 1, "batch": step, "sample": sample, "label": label,
                "crop_offset_yx": list(offset), "pixels": digest(pixels),
                "batch_data": digest({"sample": sample, "pixels": pixels, "label": label}),
            }
        if step == BOUNDARY + 1:
            crop_image.save(out / f"{mode}-crop.png")
        optimizer.zero_grad(set_to_none=True)
        logits = model(pixel_values=pixels).logits
        if entry is not None:
            entry["forward"] = digest(logits)
        loss = torch.nn.functional.cross_entropy(logits, target)
        if entry is not None:
            entry["loss"] = digest(loss)
        loss.backward()
        if entry is not None:
            entry["gradients"] = digest({name: param.grad for name, param in parameters.items()})
        optimizer.step()
        if entry is not None:
            entry["update"] = digest({"model": parameters, "optimizer": optimizer.state_dict()})
            steps.append(entry)
        if mode == "reference" and step == BOUNDARY:
            initial, initial_crop_rng, boundary_cursor = hashes(), digest(crop_rng.get_state()), cursor
            save_checkpoint(
                torch, checkpoint, settings, step, order, cursor, parameters, optimizer, device,
                generators={"crop": crop_rng},
            )

    if digest(model.base_model.state_dict()) != backbone_hash:
        raise ValueError("frozen MobileViT backbone changed during training")
    result = {
        "settings": settings, "environment": environment(), "mode": mode,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters.values()),
        "cursor": boundary_cursor, "initial": initial, "initial_crop_rng": initial_crop_rng,
        "steps": steps, "final": {**hashes(), "crop_rng": digest(crop_rng.get_state())},
    }
    (out / f"{mode}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def verify_runs(reference, clean, broken):
    expected = list(range(BOUNDARY + 1, STEPS + 1))
    for run in (reference, clean, broken):
        if run["settings"] != reference["settings"] or [s["step"] for s in run["steps"]] != expected:
            raise ValueError("incompatible photo trace")
        if run["cursor"] != BOUNDARY or run["initial"] != reference["initial"]:
            raise ValueError("sampler, model, optimizer, or global RNG did not match at the checkpoint")
        if [(s["sample"], s["label"]) for s in run["steps"]] != [(s["sample"], s["label"]) for s in reference["steps"]]:
            raise ValueError("resumed photo IDs or labels changed")
    if clean["initial_crop_rng"] != reference["initial_crop_rng"] or broken["initial_crop_rng"] == reference["initial_crop_rng"]:
        raise ValueError("crop RNG control did not apply")
    if first_mismatch(reference, clean) is not None or reference["final"] != clean["final"]:
        raise ValueError("clean resume did not reproduce the reference")
    first = first_mismatch(reference, broken)
    if (not first or (first["step"], first["stage"]) != (BOUNDARY + 1, "batch_data")
            or reference["steps"][0]["pixels"] == broken["steps"][0]["pixels"]):
        raise ValueError("missing crop RNG did not produce a pixel mismatch at the first resumed batch")
    return first


def report(reference, clean, broken) -> str:
    first = verify_runs(reference, clean, broken)
    a, b = reference["steps"][0], broken["steps"][0]
    device = reference["gpu"] or "CPU"
    ay, ax = a["crop_offset_yx"]
    by, bx = b["crop_offset_yx"]
    pretrained = reference["settings"]["pretrained"]
    return "\n".join([
        f"# Photo augmentation checkpoint resume: {device}", "",
        f"PyTorch {reference['settings']['torch']}, batch size 1, "
        f"[MobileViT-XXS](https://huggingface.co/{pretrained['repo']}/tree/{pretrained['revision']}) "
        "pretrained on ImageNet-1k. Its backbone stayed frozen and bitwise unchanged. "
        f"Only a new two-label classification head ({reference['trainable_parameters']:,} parameters) was trained "
        "to identify the source of crops from the two [scikit-learn sample photographs]"
        "(https://scikit-learn.org/stable/datasets/loading_other_datasets.html#sample-images).",
        "",
        "Each arm ran in a fresh process. Both resumes restored the same trainable head, optimizer, sampler position, "
        "and global RNG. The broken arm skipped restoring only the dedicated crop generator.",
        "",
        f"- **Clean resume:** all {len(clean['steps'])} resumed steps and final hashes matched.",
        f"- **Lost crop RNG:** step {first['step']} first differed at batch data, before the forward pass.",
        "- **Same photo data before augmentation:** sample IDs and source labels matched at every resumed step.",
        f"- **Different crop at step {first['step']}:** tile `{a['sample']}` in both runs. "
        f"Crop offset (y, x) was ({ay}, {ax}) in the reference and ({by}, {bx}) in the broken resume. Pixel hashes differed.",
        "",
        "This tests replay of a random transform, not photo classification accuracy.", "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            worker(args.worker, args.out, args.device)
            return
        text = report(*run_arms("rundelta.photo_resume", MODES, args.device, args.out))
        (args.out / "report.md").write_text(text, encoding="utf-8")
        if args.report:
            args.report.write_text(text, encoding="utf-8")
        print(text, end="")
    except (OSError, RuntimeError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"photo resume: {exc}\n")


if __name__ == "__main__":
    main()
