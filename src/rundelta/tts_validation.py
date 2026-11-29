"""Trace SpeechT5 tuning and compare the resulting speech on a shared CPU."""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .model_diff import BASE_FILES, fetch, weight_digest
from .resume import digest
from .speech_validation import DATAFILE, DATASET, MODEL as WHISPER, select_clips
from .trajectory import first_mismatch
from .worker import environment

MODEL = {
    "repo": "microsoft/speecht5_tts",
    "revision": "30fcde30f19b87502b8435427b5f5068e401d5f6",
    "sha256": "d60d28067349ef66b50d8cd643ae56b6d6b8f27def929bc4ef6fcad907954190",
}
VOCODER = {
    "repo": "microsoft/speecht5_hifigan",
    "revision": "bb6f429406e86a9992357a972c0698b22043307d",
    "sha256": "b171e9bcd8a2b50dc9780040478dfa26783a9ee4be012cf5776914f091d6887b",
}
SPEAKER = {
    "repo": "Matthijs/cmu-arctic-xvectors",
    "revision": "5c1297a9eb6c91714ea77c0d4ac5aca9b6a952e5",
    "sha256": "28ea1b685a49fedce92d1af7e68b22bf511a23432bc7a13d621a4deeee9fe9a1",
}
MODEL_FILES = (
    "config.json", "pytorch_model.bin", "preprocessor_config.json", "spm_char.model",
    "added_tokens.json", "special_tokens_map.json", "tokenizer_config.json",
)
STAGES = (
    "batch_data", "processed_inputs", "text_encoder", "decoder", "mel_projection",
    "spectrogram", "loss", "gradients", "update",
)
PROBES = (
    "The coffee is cold, but the bread is warm.",
    "Please bring the blue notebook to the front desk.",
    "We took the last train home just before midnight.",
)
RATE = 16_000
INFERENCE_SEED = 555


def checked_dataset(artifact, filename):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(
        repo_id=artifact["repo"], filename=filename, repo_type="dataset",
        revision=artifact["revision"], token=False,
    ))
    if weight_digest(path) != artifact["sha256"]:
        raise ValueError(f"{artifact['repo']}: dataset does not match the pinned artifact")
    return path


def load_model(model_class, artifact, files, **kwargs):
    snapshot = fetch(artifact, files)
    if weight_digest(snapshot / "pytorch_model.bin") != artifact["sha256"]:
        raise ValueError(f"{artifact['repo']}: weights do not match the pinned artifact")
    model, loading = model_class.from_pretrained(
        snapshot, weights_only=True, use_safetensors=False, local_files_only=True,
        dtype="float32", output_loading_info=True, **kwargs,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"{artifact['repo']}: checkpoint did not load completely: {loading}")
    return model, snapshot


def run(device_name, out):
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this environment")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)

    model, snapshot = load_model(SpeechT5ForTextToSpeech, MODEL, MODEL_FILES, attn_implementation="eager")
    processor = SpeechT5Processor.from_pretrained(snapshot, local_files_only=True)
    rows = pq.read_table(
        checked_dataset(DATASET, DATAFILE), columns=["id", "chapter_id", "audio", "text"],
    ).to_pylist()
    train, _ = select_clips(rows)
    with ZipFile(checked_dataset(SPEAKER, "spkrec-xvect.zip")) as archive:
        member = sorted(name for name in archive.namelist() if name.endswith(".npy"))[7306]
        vector = np.load(io.BytesIO(archive.read(member)), allow_pickle=False).astype(np.float32)
    if vector.shape != (model.config.speaker_embedding_dim,) or not np.isfinite(vector).all():
        raise ValueError("Invalid conditioning vector")
    speaker = torch.from_numpy(vector).unsqueeze(0)
    conditioning = speaker.to(device)

    model.requires_grad_(False).eval().to(device)
    projection = model.speech_decoder_postnet.feat_out.requires_grad_(True)
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, foreach=False, fused=False)
    # SpeechT5 applies prenet dropout even in eval mode; avoid incomparable CPU/CUDA RNG masks.
    prenet = model.speecht5.decoder.prenet
    saved_dropout = prenet.config.speech_decoder_prenet_dropout
    prenet.config.speech_decoder_prenet_dropout = 0.0
    stages = {}

    def capture(_module, _inputs, output):
        stages["mel_projection"] = digest(output)

    def state_hashes():
        return {"model": digest(parameters), "optimizer": digest(optimizer.state_dict())}

    initial = state_hashes()
    steps = []
    handle = projection.register_forward_hook(capture)
    try:
        for step, row in enumerate(train, start=1):
            stages.clear()
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if audio.ndim != 1 or rate != RATE:
                raise ValueError(f"{row['id']}: expected mono audio at {RATE} Hz")
            inputs = processor(
                text=row["text"].lower(), audio_target=audio, sampling_rate=RATE, return_tensors="pt",
            )
            reduction = model.config.reduction_factor
            frames = (inputs.labels.shape[1] // reduction) * reduction
            batch = {
                "input_ids": inputs.input_ids.to(device),
                "attention_mask": inputs.attention_mask.to(device),
                "labels": inputs.labels[:, :frames].to(device),
                "speaker_embeddings": conditioning,
            }
            entry = {
                "step": step, "epoch": 1, "batch": step, "clip": row["id"],
                "batch_data": digest((row["id"], row["text"], audio, speaker)),
                "processed_inputs": digest(batch),
            }
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch, use_cache=False, output_hidden_states=True)
            entry.update(
                **stages, text_encoder=digest(output.encoder_last_hidden_state),
                decoder=digest(output.decoder_hidden_states[-1]), spectrogram=digest(output.spectrogram),
                loss=digest(output.loss), loss_value=output.loss.item(),
            )
            output.loss.backward()
            entry["gradients"] = digest({name: param.grad for name, param in parameters.items()})
            optimizer.step()
            entry["update"] = digest(state_hashes())
            steps.append(entry)
    finally:
        handle.remove()
        prenet.config.speech_decoder_prenet_dropout = saved_dropout
    final = state_hashes()
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None

    # Use the same inference backend and RNG for every trained checkpoint.
    model.cpu()
    vocoder, _ = load_model(SpeechT5HifiGan, VOCODER, ("config.json", "pytorch_model.bin"))
    vocoder.eval()
    if vocoder.config.sampling_rate != RATE:
        raise ValueError("Unexpected vocoder sample rate")
    clips = []
    with torch.inference_mode():
        for index, prompt in enumerate(PROBES, start=1):
            text = processor(text=prompt, return_tensors="pt")
            torch.manual_seed(INFERENCE_SEED)
            mel = model.generate(**text, speaker_embeddings=speaker, maxlenratio=10.0)
            wave = vocoder(mel)
            audio, spectrum = wave.numpy(), mel.numpy()
            if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all() or not np.isfinite(spectrum).all():
                raise ValueError(f"Nonfinite or empty synthesis for prompt {index}")
            np.save(out / f"probe-{index}-wave.npy", audio, allow_pickle=False)
            np.save(out / f"probe-{index}-mel.npy", spectrum, allow_pickle=False)
            sf.write(out / f"probe-{index}.wav", audio, RATE, subtype="PCM_16")
            clips.append({"prompt": prompt, "samples": len(audio), "mel_frames": len(spectrum)})
    return {
        "device": device.type, "gpu": gpu, "environment": environment(),
        "artifacts": {"model": MODEL, "vocoder": VOCODER, "training": DATASET, "speaker": SPEAKER, "xvector": member},
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in parameters.values()),
        "initial": initial, "steps": steps, "final": final, "clips": clips,
    }


def measure(left, right):
    """Compare a common sample grid; don't truncate or align mismatched durations."""
    if left.shape != right.shape:
        return {"exact": False, "rmse": None, "max_abs": None}
    delta = left.astype(np.float64) - right.astype(np.float64)
    return {
        "exact": digest(left) == digest(right),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "max_abs": float(np.abs(delta).max()),
    }


def compare(reference, candidate, root, name):
    if reference["artifacts"] != candidate["artifacts"]:
        raise ValueError("pretrained weights, training corpus or speaker conditioning differ")
    a, b = reference["steps"], candidate["steps"]
    if len(a) != 4 or [s["clip"] for s in a] != [s["clip"] for s in b]:
        raise ValueError("training clips do not align")
    clips = []
    for index, prompt in enumerate(PROBES, start=1):
        if any(run["clips"][index - 1]["prompt"] != prompt for run in (reference, candidate)):
            raise ValueError("synthesis prompts do not align")
        shapes = {}
        for kind in ("mel", "wave"):
            path = f"probe-{index}-{kind}.npy"
            left = np.load(root / "cpu-reference" / path, allow_pickle=False)
            right = np.load(root / name / path, allow_pickle=False)
            shapes[kind] = measure(left, right)
        clips.append(shapes)
    return {
        "first": first_mismatch(reference, candidate, stages=STAGES),
        "same_final": reference["final"] == candidate["final"],
        "clips": clips,
    }


def score(root, runs, with_phonon):
    import jiwer
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(2)
    snapshot = fetch(WHISPER, (*BASE_FILES, "added_tokens.json", "normalizer.json", "preprocessor_config.json"))
    if weight_digest(snapshot / "model.safetensors") != WHISPER["sha256"]:
        raise ValueError("Whisper weights do not match the pinned artifact")
    processor = WhisperProcessor.from_pretrained(snapshot, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        snapshot, dtype="float32", use_safetensors=True, local_files_only=True,
    ).eval()
    normalizer = processor.tokenizer.normalize
    phonon = shutil.which("fermion") if with_phonon else None
    if with_phonon and phonon is None:
        raise ValueError("--with-phonon requires the Fermion CLI on PATH")
    phonon_version = None
    if phonon:
        phonon_version = subprocess.run(
            [phonon, "--version"], check=True, capture_output=True, encoding="utf-8", timeout=30,
        ).stdout.strip()
    refs = [normalizer(prompt) for prompt in PROBES]
    reference_words = sum(len(line.split()) for line in refs)
    results = {}
    decoded_wavs = {}
    phonon_builds = set()
    for name in runs:
        transcripts = {"Whisper": []}
        if phonon:
            transcripts["Phonon-2"] = []
        for index in range(1, len(PROBES) + 1):
            path = root / name / f"probe-{index}.wav"
            key = weight_digest(path)
            if key not in decoded_wavs:
                audio, rate = sf.read(path, dtype="float32")
                inputs = processor.feature_extractor(
                    audio, sampling_rate=rate, return_attention_mask=True, return_tensors="pt",
                )
                with torch.inference_mode():
                    ids = model.generate(**inputs, do_sample=False, max_new_tokens=64)
                decoded_wavs[key] = {"Whisper": processor.tokenizer.decode(
                    ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )}
                if phonon:
                    decoded = subprocess.run(
                        [phonon, "transcribe", "phonon-2", str(path), "--json", "--threads", "2"],
                        check=True, capture_output=True, encoding="utf-8", timeout=120,
                    )
                    payload = json.loads(decoded.stdout)
                    if payload.get("truncated"):
                        raise ValueError(f"Phonon-2 truncated the transcription of {path.name}")
                    phonon_builds.add((payload.get("profile"), payload.get("engine")))
                    decoded_wavs[key]["Phonon-2"] = payload["text"]
            for engine, transcript in decoded_wavs[key].items():
                transcripts[engine].append(transcript)
        results[name] = {}
        for engine, raw in transcripts.items():
            normalized = [normalizer(text) for text in raw]
            metrics = jiwer.process_words(refs, normalized)
            results[name][engine] = {
                "raw": raw, "normalized": normalized,
                "edits": metrics.substitutions + metrics.insertions + metrics.deletions,
                "words": reference_words, "wer": metrics.wer,
            }
    if len(phonon_builds) > 1:
        raise ValueError("Phonon-2 changed profiles or engines during the comparison")
    if phonon_builds:
        profile, engine = phonon_builds.pop()
        phonon_version += f", {profile} profile, {engine} engine"
    return results, phonon_version


def report(root, runs, scores, phonon_version):
    reference = runs["cpu-reference"]
    engines = list(scores["cpu-reference"])
    lines = [
        "# Speech synthesis: compare CPU- and GPU-trained checkpoints", "",
        f"[SpeechT5](https://huggingface.co/{MODEL['repo']}/tree/{MODEL['revision']}) "
        f"({reference['parameters']:,} parameters) and "
        f"[HiFi-GAN](https://huggingface.co/{VOCODER['repo']}/tree/{VOCODER['revision']}). "
        f"Four FP32 AdamW steps at 1e-5 on real LibriSpeech text/audio. "
        f"Only the pretrained mel projection ({reference['trainable_parameters']:,} parameters) was updated. "
        "All runs used the same published CMU ARCTIC conditioning vector, not the LibriSpeech reader's voice. "
        "No fault was injected.", "",
        f"PyTorch {reference['environment']['packages']['torch']}. Prenet dropout was disabled during training. "
        "Each trained model synthesized the same three new prompts on CPU with the original prenet dropout "
        f"and seed {INFERENCE_SEED} reset per prompt. The vocoder stayed fixed. This changes the training backend, "
        "not the synthesis or transcription backend.", "",
        "| Training run | First recorded difference | Final trainable state matches | Exact float waveforms | "
        + " | ".join(f"{engine} WER" for engine in engines) + " |",
        "| --- | --- | --- | ---: |" + " ---: |" * len(engines),
    ]
    comparisons = {name: compare(reference, run, root, name) for name, run in runs.items()}
    for name, run in runs.items():
        compared = comparisons[name]
        first = compared["first"]
        where = "None" if first is None else (
            f"Step {first['step']}, `{first['stage']}`" if first["step"] else f"Initial `{first['stage']}`"
        )
        exact = sum(clip["wave"]["exact"] for clip in compared["clips"])
        label = run["gpu"] or name
        if name == "cpu-repeat" and (first is not None or not compared["same_final"] or exact != len(PROBES)):
            label += " (repeatability control did not match)"
        wer = " | ".join(f"{s['wer']:.2%} ({s['edits']}/{s['words']})" for s in scores[name].values())
        lines.append(f"| {label} | {where} | {'yes' if compared['same_final'] else 'no'} | {exact}/{len(PROBES)} | {wer} |")
    if phonon_version:
        lines.extend(["", f"Second speech recognizer: Phonon-2 via `{phonon_version}`."])
    lines.extend([
        "", "## Held-out synthesis", "",
        "Each number compares a candidate to the CPU reference on the same prompt. "
        "Lower error means closer signals, not better-sounding speech. Same-length comparisons use sample or frame "
        "positions as generated; unequal lengths are not truncated or aligned.",
        "",
        "| Training run | Prompt | Waveform duration | Waveform RMSE | Peak absolute difference | Log-mel RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])

    def number(value):
        return "different length" if value is None else f"{value:.3g}"

    for name in runs:
        if name == "cpu-reference":
            continue
        for index, clip in enumerate(comparisons[name]["clips"]):
            samples = runs[name]["clips"][index]["samples"]
            lines.append(
                f"| {name} | {index + 1} | {samples / RATE:.3f} s | {number(clip['wave']['rmse'])} "
                f"| {number(clip['wave']['max_abs'])} | {number(clip['mel']['rmse'])} |"
            )
    lines.extend(["", "## Transcription", ""])
    for index, prompt in enumerate(PROBES):
        lines.append(f"{index + 1}. {prompt}")
    lines.append("")
    for engine in engines:
        base = scores["cpu-reference"][engine]["normalized"]
        for name in runs:
            if name == "cpu-reference":
                continue
            changed = sum(a != b for a, b in zip(base, scores[name][engine]["normalized"], strict=True))
            lines.append(f"- {engine}, {name}: {changed}/{len(PROBES)} normalized transcripts changed.")
    lines.extend([
        "", "WER counts edits per reference word (lower is better). Both recognizers use the exported 16-bit WAV; "
        "the signal metrics use unquantized float arrays. ASR agreement is a check on which words came through, "
        "not a listening test or a measure of voice quality. The trace locates the first measured mismatch, not a specific kernel.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--with-cuda", action="store_true")
    parser.add_argument("--with-phonon", action="store_true")
    parser.add_argument("--score-existing", action="store_true", help="score saved WAV files without retraining")
    parser.add_argument("--worker", choices=("cpu-reference", "cpu-repeat", "cuda"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        out = args.out / args.worker
        out.mkdir(exist_ok=True)
        result = run("cuda" if args.worker == "cuda" else "cpu", out)
        (out / "trace.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    if args.with_phonon and shutil.which("fermion") is None:
        parser.error("--with-phonon requires the Fermion CLI on PATH")
    arms = ["cpu-reference", "cpu-repeat", *(["cuda"] if args.with_cuda else [])]
    env = dict(os.environ, PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    runs = {}
    for arm in arms:
        if not args.score_existing:
            print(f"Training SpeechT5: {arm}", flush=True)
            subprocess.run([
                sys.executable, "-m", "rundelta.tts_validation", "--out", str(args.out), "--worker", arm,
            ], check=True, env=env)
        runs[arm] = json.loads((args.out / arm / "trace.json").read_text(encoding="utf-8"))
    print("Scoring synthesized clips with Whisper" + (" and Phonon-2" if args.with_phonon else ""), flush=True)
    scores, phonon_version = score(args.out, runs, args.with_phonon)
    (args.out / "transcripts.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = report(args.out, runs, scores, phonon_version)
    (args.out / "report.md").write_text(text, encoding="utf-8")
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
