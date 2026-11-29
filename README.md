# RunDelta

RunDelta compares training runs. Where did they first differ, and did the fix restore the run?

[Try it locally](#try-it-locally) | [What the studies found](#what-the-studies-found) | [Trace your Trainer](docs/guide.md#trace-your-trainer) | [Reproduce the experiments](examples/reproduce.md)

## Motivation

Two runs can give the same evaluation predictions and take different optimizer steps. That matters when reproducing a training failure or checking a resumed run, even if the final score is unchanged.

- [PyTorch documents](https://docs.pytorch.org/docs/2.15/notes/randomness.html) why identical seeds do not guarantee matching runs across CPU and GPU.
- [Hugging Face documented](https://huggingface.co/blog/gradient_accumulation) a case where averaging per-batch losses gave the wrong objective for gradient accumulation with uneven token counts.

RunDelta records what matched before the first difference and checks whether a fresh replay restores the training trace, final state, and held-out predictions.

## Try it locally

Install [uv](https://docs.astral.sh/uv/), then run the example from the repository root. It trains a small GPT-2 configuration on CPU, reproduces the historical loss-normalization error, and reruns from the same checkpoint with the stock loss. It does not download a model or dataset.

```sh
uv run --locked --extra models python examples/incident_gradient_accumulation.py --seed 9 --out results/raw/loss-demo --probe-loss
uv run --locked python -m rundelta.trainer_trace results/raw/loss-demo/reference.json results/raw/loss-demo/legacy-mean.json --repaired results/raw/loss-demo/token-normalized.json --intervention loss_normalization
```

```text
Fix verification: PASS
...
First difference in the captured window: step 3, microbatch 1, loss.
...
Cause assessment: confirmed on replay (loss normalization).
```

Use a new output path for another run. `results/raw/` is Git-ignored.

## What the studies found

- [Matching predictions hid an incomplete repair.](results/trainer-replay-stress.md) In one CPU BERT trial, a sampler-only repair kept all 32 held-out predictions but left a training-label change in the second microbatch of step 14. RunDelta rejected it.
- [A loss probe separated two normalization rules.](results/gradient-accumulation-incident.md) Inputs and logits matched, but the microbatch and accumulation-group divisors gave different losses. The probe identified the mismatch on all three seeds. Without it, the cause stayed `unknown`.
- [Thread count changed weights without changing labels.](results/report.md) One and two CPU threads gave different model and optimizer hashes at all four tested width and batch-size combinations. No held-out label changed in those comparisons.
- [Matching the forward pass was not enough.](results/selective-replay.md) Sharing all three Linear calls made the first forward pass match bit for bit on the GTX 1650. Gradients still diverged in step 1 for all three seeds.

### A different trace can give the same predictions

Each run is compared with the same [CUDA reference](results/cuda-trajectory.md). The bars count changed labels on the 450 held-out Digits samples. Lower means closer agreement with the reference, not higher accuracy.

```mermaid
xychart-beta horizontal
    title "Held-out predictions that changed"
    x-axis ["CUDA repeat (0)", "New shuffle seed (45)", "CPU, same batches (0)"]
    y-axis "Changed labels" 0 --> 50
    bar [0, 45, 0]
```

- **CUDA repeat.** All 44 steps and final hashes matched.
- **New shuffle seed on CUDA.** The first training batch differed.
- **CPU with the same initialization and batches.** The first forward logits differed, but none of the predicted labels changed.

### What RunDelta could diagnose and repair

The [BERT checkpoint study](results/trainer-replay-stress.md) used three seeds on each device. Every fix ran from a copy of the faulty setup and produced a new trace. These are controlled faults, not a diagnostic accuracy estimate for unseen bugs.

| Outcome | CPU | GTX 1650 |
| --- | ---: | ---: |
| Located the mismatch, confirmed the cause, and verified the fix | 15/15 | 15/15 |
| Correctly reported an unknown cause and verified the fix | 6/6 | 6/6 |
| Rejected a sampler-only fix when a label change remained | 3/3 | 3/3 |

- The confirmed causes covered sampling, labels, Torch RNG, Adam state, and the learning-rate scheduler.
- The unknown cases changed the dropout rate or mutated the model in a training-end callback. The fresh replays verified their fixes without establishing the cause from the traces.

### What changed in image and speech models

| Run | First recorded difference | What changed |
| --- | --- | --- |
| MobileViT without restored crop RNG ([CPU](results/photo-resume-cpu.md), [CUDA](results/photo-resume-cuda.md)) | Step 5, input batch | Crop pixels changed even though the source tile and label matched. Clean resumes matched all four resumed steps on each device. |
| [GIT visual question answering](results/vision-language.md), CPU vs. CUDA | Step 1, frozen vision encoder | All four held-out answers matched and were correct across two image swaps. |
| [Whisper speech recognition](results/speech-validation.md), CPU vs. CUDA | Step 1, encoder output | All four held-out transcripts matched. Both runs had four edits per 100 reference words. |
| [SpeechT5 speech synthesis](results/tts-validation.md), CPU vs. CUDA | Step 1, text encoder | None of the three float waveforms matched exactly, but both recognizers recovered all 27 prompt words. |

These small runs check replay and output agreement, not general model quality.

## Tracing cost

The [SmolLM2 benchmark](results/trainer-cost.md) used 32 optimizer steps on a GTX 1650, with three repeats per mode. The eight-step window matched the full trace at every captured step. Lower elapsed time is better.

```mermaid
xychart-beta
    title "Training time with and without tracing"
    x-axis ["Off (16.71 s)", "Window (35.73 s)", "Full (72.01 s)"]
    y-axis "Median seconds" 0 --> 80
    bar [16.71, 35.73, 72.01]
```

Full tracing took **4.31x** the untraced elapsed time; the eight-step window took **2.14x**. The full-trace median optimizer step took **4.41x** as long.

- **Why this run was expensive.** Full tracing hashes the entire 135M-parameter model after each captured update, even though LoRA trains only 230K parameters. On CUDA, those snapshots move to host memory before hashing. The benchmark does not isolate transfer time from hashing or show a general GPU slowdown.
- **How to limit the cost.** [Trace only the suspect steps](docs/guide.md#trace-a-step-range). The small CPU benchmark below had a different model and workload; its RunDelta timing range overlapped the untraced range.

## Compared with other debugging tools

On a small [CPU benchmark](results/debugger-baselines.md), RunDelta and PyTorch DebugMode found the same three fault locations. DebugMode named the dispatched operations; RunDelta distinguished a changed batch, optimizer state, and a change after the final update. Forward and backward hooks, TorchLens, and checkpoint bisection found different parts of the same failures.

### Exact fault locations

Higher is better. This counts the correct step or training-end boundary, not a proven cause. Bisection narrowed the other two faults to checkpoint intervals.

```mermaid
xychart-beta horizontal
    title "Faults localized to the right step or end boundary"
    x-axis ["RunDelta (3)", "DebugMode (3)", "Hooks (1)", "Checkpoints (1)", "TorchLens (1)"]
    y-axis "Exact locations out of 3" 0 --> 3
    bar [3, 3, 1, 1, 1]
```

### Time and memory

Lower is better. Each bar is the median of three clean CPU runs. Time includes training and writing artifacts, not how long a person takes to debug. Peak host memory includes process startup.

```mermaid
xychart-beta horizontal
    title "Training and artifact writing time"
    x-axis ["Off (244 ms)", "RunDelta (245 ms)", "DebugMode (538 ms)", "Hooks (272 ms)", "Checkpoints (288 ms)", "TorchLens (3585 ms)"]
    y-axis "Median milliseconds, lower is better" 0 --> 4000
    bar [244, 245, 538, 272, 288, 3585]
```

```mermaid
xychart-beta horizontal
    title "Peak host memory during clean runs"
    x-axis ["Off (357.1)", "RunDelta (357.1)", "DebugMode (403.9)", "Hooks (357.8)", "Checkpoints (357.0)", "TorchLens (414.9)"]
    y-axis "Median MiB, lower is better" 0 --> 450
    bar [357.1, 357.1, 403.9, 357.8, 357.0, 414.9]
```

## Outcome

- **Exact replay needs more than matching predictions.** The training trace and final state caught differences that evaluation labels missed.
- **Location is not cause.** The first differing stage narrows the search. Confirming a cause takes separate evidence, and verifying a fix takes a fresh replay.
- **A short trace costs less when the suspect interval is known.** It cannot locate changes that happened before the window opened.

Do note that other tools (In benchmarks) have finer, richer information as well

## Trainer coverage

- **Single process.** The main studies use ordinary PyTorch training. A separate CUDA FP16 smoke test verified checkpoint replay with unfused AdamW, detected a changed loss scaler, and recorded a skipped update after overflow.
- **Multiprocess.** A two-rank CPU DDP smoke test detected a batch change on the rank where it was introduced. Comparison is rank-local; it does not verify a repair across the whole run.
- **Not yet supported.** BF16 mixed precision, multi-GPU and distributed mixed precision, FSDP2, and DeepSpeed ZeRO. FSDP2 and DeepSpeed still need capture and replay tests for sharded training state.

See [execution modes and smoke commands](docs/guide.md#execution-modes).

## Guides

- [Trace training, diagnose changes, and verify fixes](docs/guide.md).
- [Reproduce the experiments](examples/reproduce.md).

