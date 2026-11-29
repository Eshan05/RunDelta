# Trainer replay on BERT and SST-2

This test fine-tunes pretrained two-layer BERT on 96 SST-2 sentences and checks hard predictions on 32 held-out sentences. Each trial uses an uninterrupted reference, a Trainer checkpoint at step 8, and 12 recorded optimizer steps with two microbatches per step. Each fault has its own saved checkpoint and run settings. Repairs start by copying the faulty setup, not by substituting a clean-resume trace. The diagnosis receives only the traces; the test declares the intervention separately.

Seeds 13, 29, and 47 ran on CPU and on an NVIDIA GeForce GTX 1650. Both used FP32, PyTorch 2.12.1+cu126, and Transformers 5.24.1. Each comparison stays on one device; CPU/GPU bitwise agreement is not expected or tested.

| Check | CPU | GTX 1650 |
| --- | ---: | ---: |
| Correct first location, cause and exact repair: sampling, labels, Torch RNG, Adam state, scheduler | 15/15 | 15/15 |
| Correctly `unknown`: unrecorded dropout rate or end-of-training callback | 6/6 | 6/6 |
| Clean resume matches uninterrupted reference | 3/3 | 3/3 |
| Traced and untraced resumes finish with identical state and held-out predictions | 3/3 | 3/3 |
| Sampler-only repair rejected when a second change remains | 3/3 | 3/3 |
| Removing both changes restores the run without confirming a single cause | 3/3 | 3/3 |
| Declaring the wrong intervention does not confirm it | 3/3 | 3/3 |

## Repairs actually applied

| Faulty setup | Action in the copied setup |
| --- | --- |
| Sampler starts at the wrong batch | Set `ignore_data_skip` to `false` in `run.json`. |
| Labels flipped in step 14 | Set `flip_labels` to `false` in `run.json`. |
| Saved RNG state was replaced | Restore `checkpoint-8/rng_state.pth` from the matching backup. |
| Adam's saved moments are empty | Restore `checkpoint-8/optimizer.pt` from the matching backup. |
| Scheduler epoch was rewound | Restore `checkpoint-8/scheduler.pt` from the matching backup. |
| Unrecorded dropout override | Set `dropout_rate` to `null` in `run.json`; the diagnosis remains `unknown`. |
| Callback changes the final model | Disable `mutate_on_end` in `run.json`; the diagnosis remains `unknown`. |

All 42 single-fault repairs passed with a fresh Trainer run and a separate `repair-*.json` trace. The harness checks that only the named file changed, and that a settings repair changes only the named key. `result.json` records the input setup, the before/after file SHA-256 values, and the repair trace filename. The checkpoint-file repairs require a trusted backup from the same training step and run; replacing missing Adam moments with zeros does not restore them.

## What the controls caught

- **A plausible repair that still fails.** The compound run skips sampler restoration and flips the labels in step 14's second microbatch. Restoring the sampler matches the first five optimizer steps, then fails on that microbatch despite matching its sample IDs. CPU seed 13's partial repair preserved all 32 predicted labels; the CUDA run changed four. Both repairs were rejected. Removing both changes restored all 12 captured steps, final state, and held-out predictions.
- **A difference after the last recorded update.** A Trainer callback changes the classifier bias on train end. All 12 updates still match. Before the fix, two-trace diagnosis called this `no_difference`; it now shows a final model mismatch, with the cause `unknown`. CUDA seed 13 changed seven of 32 predictions despite the matching steps.
- **An exact result is not proof of the declared cause.** A clean replay fixes a sampler problem, but claiming a scheduler intervention leaves the diagnosis at `suspected`.

The harness checks 27 assertions per seed/device pair. It does not measure diagnostic accuracy on naturally occurring incidents or on distributed or mixed-precision training. The [separate gradient accumulation incident](gradient-accumulation-incident.md) tests a historical bug outside these fault categories.

## Reproduce on Windows

Run from the repository root. [Dataset preparation](../examples/prepare_trainer_demo.py) checks source files against pinned checksums. Use fresh output folders and allow about 1 GiB per seed/device pair for the checkpoint copies.

```powershell
$env:PYTHONHASHSEED = "0"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$Work = Join-Path $HOME "Dump/Scratch/rundelta-replay-stress"
$Deps = @("--locked", "--no-group", "cpu", "--extra", "cuda", "--extra", "models", "--extra", "speech")
uv run @Deps python examples/prepare_trainer_demo.py "$Work/data"
if ($LASTEXITCODE -ne 0) { throw "Dataset preparation failed" }
foreach ($Device in "cpu", "cuda") {
    foreach ($Seed in 13, 29, 47) {
        uv run @Deps python examples/trainer_replay_stress.py --data "$Work/data" `
            --out "$Work/$Device-$Seed" --device $Device --seed $Seed
        if ($LASTEXITCODE -ne 0) { throw "Replay failed on $Device, seed $Seed" }
    }
}
```

For CPU-only runs, omit `--no-group cpu --extra cuda`, use only `cpu` in the loop, and expect the selected CPU build to differ from the measured build. The [harness](../examples/trainer_replay_stress.py) writes per-case evidence, pass/fail verdicts, and traces to the output directory.

To apply the Adam repair manually, keep the faulty setup intact, use a fresh destination, and replay from the edited copy:

```powershell
$Trial = "$Work/cpu-13"
$Manual = "$Work/manual-adam"
uv run @Deps python -m rundelta.trainer_trace "$Trial/reference.json" "$Trial/adam.json" --diagnose
Copy-Item -LiteralPath "$Trial/setups/adam" -Destination $Manual -Recurse
Copy-Item -LiteralPath "$Trial/reference/checkpoint-8/optimizer.pt" `
    -Destination "$Manual/checkpoint-8/optimizer.pt" -Force
uv run @Deps python examples/trainer_replay_stress.py --data "$Work/data" --device cpu --seed 13 `
    --from-setup $Manual --out "$Work/manual-adam-output"
uv run @Deps python -m rundelta.trainer_trace "$Trial/reference.json" "$Trial/adam.json" `
    --repaired "$Work/manual-adam-output/replay.json" --intervention optimizer_state
```
