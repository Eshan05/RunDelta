"""Compare short Whisper fine-tunes on CPU and CUDA without injecting a fault."""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from .model_diff import BASE_FILES, fetch, weight_digest
from .resume import digest
from .trajectory import first_mismatch
from .worker import environment

MODEL = {
    "repo": "openai/whisper-tiny.en",
    "revision": "87c7102498dcde7456f24cfd30239ca606ed9063",
    "sha256": "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad",
}
DATASET = {
    "repo": "hf-internal-testing/librispeech_asr_dummy",
    "revision": "5be91486e11a2d616f4ec5db8d3fd248585ac07a",
    "sha256": "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603",
}
DATAFILE = "clean/validation-00000-of-00001.parquet"
TRAIN_COUNT = 4
EVAL_COUNT = 4
STAGES = (
    "batch_data", "features", "encoder", "decoder", "logits", "loss", "gradients", "update",
)


def select_clips(rows):
    chapters = sorted({row["chapter_id"] for row in rows})
    if len(chapters) < 2:
        raise ValueError("need at least two recorded chapters")
    sets = [
        sorted((row for row in rows if row["chapter_id"] == chapter), key=lambda row: row["id"])[:count]
        for chapter, count in zip(chapters[:2], (TRAIN_COUNT, EVAL_COUNT), strict=True)
    ]
    if [len(group) for group in sets] != [TRAIN_COUNT, EVAL_COUNT]:
        raise ValueError("not enough clips in the selected chapters")
    if len({row["id"] for group in sets for row in group}) != TRAIN_COUNT + EVAL_COUNT:
        raise ValueError("duplicate clip IDs")
    return sets


def run(device_name: str) -> dict:
    import jiwer
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)

    snapshot = fetch(MODEL, (*BASE_FILES, "added_tokens.json", "normalizer.json", "preprocessor_config.json"))
    if weight_digest(snapshot / "model.safetensors") != MODEL["sha256"]:
        raise ValueError("Whisper weights do not match the pinned artifact")
    path = Path(hf_hub_download(
        repo_id=DATASET["repo"], repo_type="dataset", filename=DATAFILE, revision=DATASET["revision"], token=False,
    ))
    if weight_digest(path) != DATASET["sha256"]:
        raise ValueError("LibriSpeech fixture does not match the pinned artifact")
    train, held_out = select_clips(pq.read_table(
        path, columns=["id", "chapter_id", "speaker_id", "audio", "text"],
    ).to_pylist())
    processor = WhisperProcessor.from_pretrained(snapshot, local_files_only=True)
    model, loading = WhisperForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.float32, use_safetensors=True, local_files_only=True,
        attn_implementation="eager", output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Whisper checkpoint did not load completely")
    model.config.apply_spec_augment = False
    model.requires_grad_(False).eval()
    # Train a pretrained block, not a newly initialized head.
    model.model.decoder.layers[-1].requires_grad_(True)
    model.to(device)
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, foreach=False, fused=False)

    def prepare(clip):
        samples, rate = sf.read(io.BytesIO(clip["audio"]["bytes"]), dtype="float32")
        if rate != 16_000 or samples.ndim != 1 or len(samples) > 30 * rate:
            raise ValueError(f"{clip['id']}: expected at most 30 seconds of 16-kHz mono audio")
        features = processor.feature_extractor(
            samples, sampling_rate=rate, return_attention_mask=True, return_tensors="pt",
        )
        return samples, {key: val.to(device) for key, val in features.items()}

    def state_hashes():
        return {"model": digest(parameters), "optimizer": digest(optimizer.state_dict())}

    initial = state_hashes()
    steps = []
    for step, clip in enumerate(train, start=1):
        audio, inputs = prepare(clip)
        ids = processor.tokenizer(clip["text"].lower()).input_ids
        if ids[0] == model.config.decoder_start_token_id:
            ids = ids[1:]
        labels = torch.tensor([ids], device=device)
        entry = {
            "step": step, "epoch": 1, "batch": step, "clip": clip["id"],
            "batch_data": digest({"audio": audio, "clip": clip["id"], "labels": labels}),
            "features": digest(inputs),
        }
        optimizer.zero_grad(set_to_none=True)
        output = model(**inputs, labels=labels, use_cache=False, output_hidden_states=True)
        entry.update(
            encoder=digest(output.encoder_last_hidden_state),
            decoder=digest(output.decoder_hidden_states[-1]),
            logits=digest(output.logits),
            loss=digest(output.loss),
            loss_value=output.loss.item(),
        )
        output.loss.backward()
        entry["gradients"] = digest({name: param.grad for name, param in parameters.items()})
        optimizer.step()
        entry["update"] = digest(state_hashes())
        steps.append(entry)
    final = state_hashes()

    predictions = []
    with torch.inference_mode():
        for clip in held_out:
            _, inputs = prepare(clip)
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=96)
            text = processor.tokenizer.decode(ids[0], skip_special_tokens=True)
            predictions.append({
                "clip": clip["id"], "text": text,
                "normalized": processor.tokenizer.normalize(text),
            })
    references = [processor.tokenizer.normalize(clip["text"]) for clip in held_out]
    metrics = jiwer.process_words(references, [prediction["normalized"] for prediction in predictions])
    return {
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "environment": environment(),
        "artifacts": {"model": MODEL, "dataset": DATASET},
        "trainable_parameters": sum(param.numel() for param in parameters.values()),
        "initial": initial, "steps": steps, "final": final,
        "predictions": predictions, "wer": metrics.wer,
        "word_edits": metrics.substitutions + metrics.insertions + metrics.deletions,
        "reference_words": sum(len(reference.split()) for reference in references),
    }


def compare(reference, candidate):
    if reference["artifacts"] != candidate["artifacts"]:
        raise ValueError("model or audio corpus differs between runs")
    expected_steps = list(range(1, TRAIN_COUNT + 1))
    if any([s["step"] for s in run["steps"]] != expected_steps for run in (reference, candidate)):
        raise ValueError("training trace is incomplete")
    if [s["clip"] for s in reference["steps"]] != [s["clip"] for s in candidate["steps"]]:
        raise ValueError("training clips do not align")
    a, b = reference["predictions"], candidate["predictions"]
    if len(a) != EVAL_COUNT or [p["clip"] for p in a] != [p["clip"] for p in b]:
        raise ValueError("held-out clips do not align")
    if reference["reference_words"] != candidate["reference_words"]:
        raise ValueError("held-out reference word counts differ")
    return {
        "first": first_mismatch(reference, candidate, stages=STAGES),
        "same_final": reference["final"] == candidate["final"],
        "raw_changes": sum(x["text"] != y["text"] for x, y in zip(a, b, strict=True)),
        "normalized_changes": sum(x["normalized"] != y["normalized"] for x, y in zip(a, b, strict=True)),
    }


def report(runs) -> str:
    reference = runs["cpu-reference"]
    lines = [
        "# Whisper speech training: CPU repeat and device comparison", "",
        f"FP32, {reference['trainable_parameters']:,} trainable parameters in the final pretrained decoder block; "
        "all other parameters frozen. Four fixed training clips, four held-out clips from a different chapter "
        "of the same speaker. Batch size 1, AdamW at 1e-5, no injected fault.",
        f"Model: [{MODEL['repo']}](https://huggingface.co/{MODEL['repo']}/tree/{MODEL['revision']}). "
        f"Audio: [LibriSpeech fixture](https://huggingface.co/datasets/{DATASET['repo']}/tree/{DATASET['revision']}).",
        f"PyTorch: {reference['environment']['packages']['torch']}. A fresh process ran each arm. "
        "Each arm trained and decoded on the same device.",
        "",
        "| Run vs CPU reference | First recorded difference | Final trainable state matches | Raw / normalized transcript changes | Held-out WER |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for name, run in runs.items():
        compared = compare(reference, run)
        first = compared["first"]
        where = "None" if first is None else (
            f"Step {first['step']}, `{first['stage']}`" if first["step"] else f"Initial `{first['stage']}`"
        )
        label = run["gpu"] or name
        same = "yes" if compared["same_final"] else "no"
        if name == "cpu-repeat" and (first is not None or not compared["same_final"] or compared["raw_changes"]):
            label += " (repeatability control did not match)"
        lines.append(
            f"| {label} | {where} | {same} | {compared['raw_changes']} / {compared['normalized_changes']} "
            f"| {run['wer']:.2%} ({run['word_edits']}/{run['reference_words']}) |"
        )
    lines.extend([
        "",
        "WER counts word edits per reference word after Whisper's English normalization. Lower is better. "
        "These are exact comparisons on a small fixed fixture, not a speech-quality or device-performance benchmark. "
        "A first differing stage does not identify a particular kernel or prove a fault.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--with-cuda", action="store_true")
    parser.add_argument("--worker", choices=("cpu-reference", "cpu-repeat", "cuda"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        result = run("cuda" if args.worker == "cuda" else "cpu")
        (args.out / f"{args.worker}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    arms = ["cpu-reference", "cpu-repeat", *(["cuda"] if args.with_cuda else [])]
    runs = {}
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for arm in arms:
        print(f"Training Whisper: {arm}", flush=True)
        subprocess.run([
            sys.executable, "-m", "rundelta.speech_validation", "--out", str(args.out), "--worker", arm,
        ], check=True, env=env)
        runs[arm] = json.loads((args.out / f"{arm}.json").read_text(encoding="utf-8"))
    text = report(runs)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
