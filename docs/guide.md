# RunDelta guide

Run the commands from the repository root. For a runnable demo and study results, see the [README](../README.md).

## Trace your Trainer

RunDelta wraps your existing Hugging Face Trainer. It records fingerprints for model and optimizer state, prepared batches, logits, loss, gradients, learning rates, and updates.

```python
from rundelta.trainer_trace import capture_trainer

with capture_trainer(trainer, "results/raw/run-a.json") as trace:
    trainer.train()
    logits = trainer.predict(eval_dataset).predictions
    trace.record_predictions(stable_eval_ids, logits.argmax(axis=-1).tolist())
```

Use IDs from your evaluation dataset, not positions that could change between runs. Held-out predictions are optional for comparison. Run again in a fresh process, write `results/raw/run-b.json`, then compare:

```sh
uv run --locked python -m rundelta.trainer_trace results/raw/run-a.json results/raw/run-b.json
```

The comparison reports the first mismatch in the recorded steps and counts changed predictions separately. See the [upstream GLUE example](../examples/trainer-upstream.md) for a complete adapter on an existing training script.

### Verify a fix

Capture a known-good reference, a run that diverges, and a fresh run after the fix. Both candidate traces must cover every optimizer step from their training or resume boundary to the end. For a resume, capture the same suffix in the uninterrupted reference.

```sh
uv run --locked python -m rundelta.trainer_trace results/raw/reference.json results/raw/broken.json --repaired results/raw/repaired.json
```

The repaired run must match the reference on:

- Every captured training step.
- The final model, optimizer, and scheduler after `trainer.train()` returns.
- Held-out predictions for the same sample IDs.

Older traces still compare, but must be recaptured before they can certify a repair. The verifier exits with `1` for a failed check and `2` for insufficient or incompatible evidence.

### Diagnose a change

Set `diagnostics=True` when capturing both runs. Supply a `batch_ids` callback with stable sample IDs to distinguish reordering from changes to the same samples' prepared fields.

```sh
uv run --locked python -m rundelta.trainer_trace results/raw/reference.json results/raw/broken.json --diagnose
```

RunDelta reports a hypothesis or `unknown`. To check a hypothesis, change one component, capture a fresh replay, and name the change with `--intervention` and `--repaired`. A passing replay confirms the hypothesis only if it restores the evidence behind it. RunDelta cannot audit which components were changed. Use `--json` to inspect the recorded evidence.

<details>
<summary>Probing loss normalization</summary>

Pass a read-only `loss_probe(inputs, logits, num_items_in_batch)` to `capture_trainer`. Return the unreduced loss sum, valid microbatch target count, and valid accumulation-group target count. Return `None` when the probe does not apply. The group count must match the sum of the measured microbatch counts. At the mismatch, both runs must agree on the sum and counts, and the returned losses must fit different divisors. Otherwise the cause stays `unknown`.

The [causal-LM example](../examples/incident_gradient_accumulation.py) counts shifted targets and excludes padding. Use a probe that matches your own loss.

</details>

### Trace a step range

Pass `steps=(13, 20)` to both captures to record optimizer steps 13 through 20, inclusive. Step numbers stay absolute after a resume. If state already differs when the window opens, the trace cannot say when it first changed. The window-exit snapshot is separate from the post-callback final state, even when the window includes the last step.

## Compare published adapters

[Compare two LoRA adapters](../examples/reproduce.md#published-adapters) on the same base model to find where their effective weight updates differ and how they score the same continuations. This does not recover the training data, recipe, or trajectory from final weights. The [SmolLM2 example](../results/model-diff.md) pins the base used for comparison; neither adapter records which revision it trained on.

## Scope

- Trainer capture expects dense PyTorch state and named logits. It preserves native BF16 tensor bytes; that is separate from BF16 mixed-precision training.
- The first mismatch names the first recorded stage. It may not identify the exact operation or cause. An exact repair can pass even when the cause stays `unknown`.
- Fingerprints describe state and preserve dtype. They are not checkpoints or anonymization. Keep sensitive traces and sample IDs private.
- The lockfile pins software dependencies. It does not make CPUs, GPUs, or math libraries bitwise interchangeable.

## Execution modes

RunDelta reads the backend, precision, world size, and rank from the Trainer. Compare traces from the same configuration. Older traces without execution metadata are treated as single-process captures without mixed precision.

- **CUDA FP16.** Use `TrainingArguments(fp16=True, optim="adamw_torch", ...)` on one GPU. Capture records the loss scaler at the run boundaries and after each update attempt. A skipped optimizer update is still a recorded Trainer step. Fused AdamW and other AMP optimizers are not supported by this capture path.
- **CPU DDP.** Call `capture_trainer` on every rank with the same output path. It writes `run.rank0.json`, `run.rank1.json`, and so on. Compare each rank with the same rank in the other run. The recorded gradients are whatever Trainer exposes at the pre-optimizer hook, after DDP synchronization on an update step. Rank-local traces do not support whole-run repair verification or loss probes.
- **Not yet supported.** BF16 autocast, GPU DDP, DDP with mixed precision, FSDP, and DeepSpeed. FSDP2 and DeepSpeed need support for comparing sharded model and optimizer state and testing exact replay across ranks.

The [smoke script](../examples/trainer_modes_smoke.py) uses a tiny classifier and does not download model weights or data. Use a fresh output directory for each run:

```sh
uv run --locked --extra models python examples/trainer_modes_smoke.py ddp --out results/raw/trainer-ddp
```

From the [Windows CUDA environment](../results/cuda-trajectory.md#reproduce-on-windows), run:

```powershell
& ./.venv-cuda/Scripts/python.exe examples/trainer_modes_smoke.py fp16 --out results/raw/trainer-fp16
```

## Reproduce the experiments

The [command guide](../examples/reproduce.md) includes the test suite, CPU and CUDA trajectories, checkpoint repairs, tracing overhead, image and audio runs, and the published-adapter comparison. The [results folder](../results/) contains the measured reports and summaries.

<details>
<summary>Run the tests</summary>

```sh
uv run --locked --extra dev --extra models pytest -q
```

</details>
