# Reproduce the experiments

Run these commands from the repository root. Use a fresh output path for every run. Generated traces, checkpoints, crops, and audio go under `results/raw/`. The reports linked below are the checked-in measurements.

## Tests and CPU controls

```sh
uv run --locked --extra dev --extra models pytest -q
uv run --locked python -m rundelta.experiment --out results/raw/cpu-baseline
uv run --locked python -m rundelta.experiment --sklearn-only --out results/raw/sklearn-state
```

Without `--out`, the CPU baseline writes `results/report.md` and `results/results.json`. The [report](../results/report.md) compares two thread counts across two widths and batch sizes, with depth, epochs, split, and seed held fixed within each comparison. Separate runs vary precision, determinism settings, and shuffle seeding. The [per-run data](../results/results.json) record package versions, CPU details, effective thread pools, and dataset fingerprints. The [scikit-learn rerun](../results/sklearn-state.md) compares fitted state separately from probabilities.

The Digits studies share a stratified 75/25 split: 1,347 training samples and 450 held out. The split seed (2026) is independent of the training and shuffle seeds. The dataset fingerprint includes the ordered training and evaluation rows.

The baseline reports bitwise identity, the largest absolute parameter difference, and changed held-out labels separately. The FP32 and FP64 runs start with the same numeric weights, but their native hashes must differ by dtype.

<details>
<summary>CPU trajectories and device comparisons</summary>

```sh
uv run --locked python -m rundelta.trajectory record results/raw/trajectory/reference.json --threads 1
uv run --locked python -m rundelta.trajectory record results/raw/trajectory/repeat.json --threads 1
uv run --locked python -m rundelta.trajectory record results/raw/trajectory/shuffle.json --threads 1 --shuffle-seed 1
uv run --locked python -m rundelta.trajectory record results/raw/trajectory/threads.json --threads 2
uv run --locked python -m rundelta.trajectory compare results/raw/trajectory/reference.json results/raw/trajectory/repeat.json
uv run --locked python -m rundelta.trajectory compare results/raw/trajectory/reference.json results/raw/trajectory/shuffle.json
uv run --locked python -m rundelta.trajectory compare results/raw/trajectory/reference.json results/raw/trajectory/threads.json
```

On the measured CPU, changing the shuffle seed first changed the batch and changed 45 of 450 held-out labels. Changing the thread count first changed the gradients and changed no labels. A fresh reference run matched all 44 steps and the final state hashes. Different hardware or builds may behave differently.

The [CUDA trajectory report](../results/cuda-trajectory.md) has commands for the same comparison on Windows. For the [original operation replay](../results/operation-replay.md) and [selective replay](../results/selective-replay.md), use this separate CUDA environment:

```powershell
pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda'
$env:OPENBLAS_NUM_THREADS = "1"
& ./.venv-cuda/Scripts/python.exe -m rundelta.operation_replay --out results/raw/operation-replay
& ./.venv-cuda/Scripts/python.exe -m rundelta.selective_replay --out results/raw/selective-replay
```

Operation replay saves the selected operands, not a dump of every training tensor. It reproduced the mismatch on the same inputs before the bias was added. CPU copies of the Linear calls are diagnostic controls, not a deployment strategy.

</details>

## Trainer and checkpoint replay

<details>
<summary>Trainer controls, loss normalization, and checkpoint resumption</summary>

```sh
uv run --locked --extra models python -m rundelta.trainer_validation --out results/raw/trainer-validation
uv run --locked --extra models python -m rundelta.trainer_validation --diagnose --out results/raw/trainer-diagnosis
uv run --locked --extra models python -m rundelta.resume examples/resume-text.json --out results/raw/smollm2-resume-cpu
```

- [Trainer controls](trainer-validation.md) cover data position, dropout RNG, Adam state, and scheduling. The [validation report](../results/trainer-validation.md) also compares traced and untraced runs across five seeds. The [diagnosis report](../results/trainer-diagnosis.md) checks cause and repair separately.
- [Trainer on BERT and SST-2](../results/trainer-replay-stress.md) includes the setup for fresh single-fault repairs on CPU and GPU, with a manual Adam-state restore.
- [The gradient accumulation incident](../results/gradient-accumulation-incident.md) has commands to compare probe-on and probe-off runs across three seeds.
- [Upstream GLUE](trainer-upstream.md) shows the adapter on an existing script and verifies a data-skip repair.
- The SmolLM2 runs on [CPU](../results/smollm2-resume-cpu.md) and [CUDA](../results/smollm2-resume-cuda.md) compare an exact resume with one that restarts the sampler. The runner writes a local checkpoint and traces, and fails if either control behaves unexpectedly.

```powershell
pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda --extra models'
& ./.venv-cuda/Scripts/python.exe -m rundelta.resume examples/resume-text.json --device cuda --out results/raw/smollm2-resume-cuda
& ./.venv-cuda/Scripts/python.exe -m rundelta.trainer_cost examples/resume-text.json --device cuda --out results/raw/trainer-cost
```

Run the [tracing benchmark](../results/trainer-cost.md) on CPU with:

```sh
uv run --locked --extra models python -m rundelta.trainer_cost examples/resume-text.json --out results/raw/trainer-cost-cpu
```

</details>

## Image and audio runs

<details>
<summary>Photo augmentation and visual question answering</summary>

MobileViT-XXS uses pinned, hash-checked weights and a frozen backbone. Skipping crop RNG restoration changes the pixels even though the source tile IDs and labels match. The runner saves the crop PNGs. See the [CPU](../results/photo-resume-cpu.md) and [CUDA](../results/photo-resume-cuda.md) reports.

The [GIT visual question answering run](../results/vision-language.md) updates only the final decoder block. The CPU repeat matched bit for bit; CUDA first differed at the frozen vision encoder. All runs answered four of four held-out questions correctly across two image swaps. This checks image dependence on two photos, not general VQA accuracy. The first run downloads about 709 MB of weights.

```sh
uv run --locked --extra photos python -m rundelta.photo_resume --out results/raw/photo-resume-cpu
uv run --locked --extra photos python -m rundelta.vision_language --out results/raw/vision-language-cpu
```

```powershell
pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda --extra photos'
& ./.venv-cuda/Scripts/python.exe -m rundelta.photo_resume --device cuda --out results/raw/photo-resume-cuda
& ./.venv-cuda/Scripts/python.exe -m rundelta.vision_language --with-cuda --out results/raw/vision-language
```

</details>

<details>
<summary>Speech recognition and synthesis</summary>

[Whisper](../results/speech-validation.md) fine-tunes only the final decoder block on LibriSpeech, without injected faults. The CPU repeat matched bit for bit; CUDA first differed at the encoder output. The same four transcripts came back across runs, with four edits per 100 reference words. The held-out clips come from a separate chapter by the same speaker.

[SpeechT5](../results/tts-validation.md) updates one mel projection. All checkpoints synthesize the same new prompts on CPU with the same voice conditioning, seed, and frozen vocoder. Output waveforms differ, even though both recognizers returned the same 27 prompt words. That checks what was said, not whether it sounded the same.

```sh
uv run --locked --extra models --extra speech python -m rundelta.speech_validation --out results/raw/speech-validation-cpu
uv run --locked --extra tts python -m rundelta.tts_validation --out results/raw/tts-cpu
```

```powershell
pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda --extra models --extra speech'
& ./.venv-cuda/Scripts/python.exe -m rundelta.speech_validation --with-cuda --out results/raw/speech-validation

pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda --extra tts'
& ./.venv-cuda/Scripts/python.exe -m rundelta.tts_validation --with-cuda --out results/raw/tts-validation
```

SpeechT5 writes WAVs and unquantized arrays. Whisper transcribes the WAVs by default. With the Fermion CLI installed, add `--with-phonon` to score the same WAVs with Phonon-2. Use `--score-existing` to score saved audio without retraining.

</details>

## Published adapters

<details>
<summary>Compare two public SmolLM2 adapters</summary>

```sh
uv run --locked --extra models python -m rundelta.model_diff examples/smollm2.json --out results/raw/model-diff
```

The [manifest](smollm2.json) pins a base model, two public adapters, and eight text probes. The [report](../results/model-diff.md) and [JSON](../results/model-diff.json) compare layer deltas and the scores for the same continuations on the base and both adapters. The runner uses CPU and downloads artifacts to the Hugging Face cache.

This mode supports plain and rank-stabilized Linear LoRA on an unquantized, single-file causal language model. It does not load custom model code, adapter tokenizers, or pickle weights. A shared base model ID does not prove the training revisions matched.

For an incomplete download, set `HF_HUB_DISABLE_XET=1` and point `HF_HUB_CACHE` to a fresh cache directory before retrying.

</details>
