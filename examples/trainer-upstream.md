# Trace an existing training script

RunDelta was tested on Hugging Face's [upstream GLUE script](https://github.com/huggingface/transformers/blob/47b0e478f324b54f177ea7998a0791870fdd0324/examples/pytorch/text-classification/run_glue.py). The [adapter patch](run_glue_rundelta.patch) wraps its existing training call and records held-out labels. Trainer still owns sampling, forward and backward passes, optimization, and model saves.

The fixture uses a [pretrained two-layer BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f) and a deterministic class-balanced slice of [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb): 96 training sentences and 32 held out. The upstream script initializes the classifier head. Each run takes 12 optimizer steps with two microbatches per step. The reference and repeat use seed 13 for both initialization and data ordering. The reordered run changes only `data_seed` to 29; the untraced control keeps both seeds at 13 and does not attach RunDelta.

The expected result is a bitwise match for the repeat and a first training mismatch at step 1, microbatch 1, in the reordered batch. Prediction changes are measured independently; none are assumed.

## Observed

CPU, PyTorch 2.12.1+cu126, Transformers 5.24.1. Each traced run recorded 12 optimizer steps and 24 microbatches.

| Run vs reference | First recorded difference | Final model matches | Changed held-out labels | Accuracy |
| --- | --- | --- | ---: | ---: |
| Same-seed repeat | None | Yes | 0/32 | 19/32 |
| Changed data-order seed | Step 1, microbatch 1, batch | No | 2/32 | 19/32 |

In the reordered run, the initial weights, initial optimizer state, and final scheduler still matched. Overall accuracy stayed at 19/32 even though two individual predictions changed. The same-seed untraced run saved bit-identical model tensors to the traced reference. That is a control on this setup, not a guarantee that capture is free or neutral for every configuration.

## Reproduce on Windows

From RunDelta's repository, use PowerShell. The CUDA-enabled PyTorch build is selected to match the measured environment; the script still runs on **CPU**.

```powershell
$Work = Join-Path $HOME "Dump/Scratch/rundelta-trainer-repro"
New-Item -ItemType Directory -Path $Work -Force | Out-Null
$env:UV_PROJECT_ENVIRONMENT = Join-Path $Work ".venv"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:PYTHONHASHSEED = "0"
$env:HF_HUB_DISABLE_XET = "1"
uv sync --locked --no-group cpu --extra cuda --extra models --extra speech

$Url = "https://raw.githubusercontent.com/huggingface/transformers/47b0e478f324b54f177ea7998a0791870fdd0324/examples/pytorch/text-classification/run_glue.py"
curl.exe -fsSL -o "$Work/run_glue.py" $Url
if ((Get-FileHash "$Work/run_glue.py").Hash -ne "b1f04117b14bf71efa10721feca3bedef9e2f5dc7d026b3a9054e4d386d1d483") {
    throw "Upstream script checksum changed"
}
git -C $Work apply (Resolve-Path examples/run_glue_rundelta.patch).Path
if ($LASTEXITCODE -ne 0) { throw "Could not apply the RunDelta adapter" }
uv run --no-sync python examples/prepare_trainer_demo.py $Work

$DataSeeds = @{ reference = 13; repeat = 13; reordered = 29; untraced = 13 }
foreach ($Run in "reference", "repeat", "reordered", "untraced") {
    $env:RUNDELTA_TRACE = if ($Run -eq "untraced") { $null } else { "$Work/$Run.json" }
    uv run --no-sync --with datasets==5.2.0 --with evaluate==0.4.6 python "$Work/run_glue.py" `
        --model_name_or_path google/bert_uncased_L-2_H-128_A-2 `
        --model_revision 30b0a37ccaaa32f332884b96992754e246e48c5f `
        --train_file "$Work/train.csv" --validation_file "$Work/validation.csv" --output_dir "$Work/$Run" `
        --do_train --do_eval --use_cpu --full_determinism --seed 13 --data_seed $DataSeeds[$Run] `
        --max_seq_length 64 --max_steps 12 --gradient_accumulation_steps 2 `
        --per_device_train_batch_size 4 --per_device_eval_batch_size 8 --learning_rate 0.0005 `
        --save_strategy no --logging_strategy no --disable_tqdm true --dataloader_pin_memory false --report_to none
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $Run" }
}
uv run --no-sync python -m rundelta.trainer_trace "$Work/reference.json" "$Work/repeat.json"
uv run --no-sync python -m rundelta.trainer_trace "$Work/reference.json" "$Work/reordered.json"
```

Use a fresh output directory for another trial. The comparison reports a first recorded difference, not proof of the cause or a model-quality benchmark.

## Verify a checkpoint repair

Use the same setup through the `prepare_trainer_demo.py` command above. You do not need to run the data-seed experiment first.

The reference saves Trainer's checkpoint at step 6 and continues to 12. Both independent resumes load that same checkpoint. The broken resume sets `ignore_data_skip=True`; the repaired resume leaves it false so Trainer fast-forwards past already-consumed batches. Everything else in the two resume commands is held fixed apart from output paths. All three traces capture steps 7 through 12 with two microbatches per step. The reported sample IDs are prefixes of hashes of the tokenized, unpadded input and its label; full training-batch hashes drive the comparison.

```powershell
$env:RUNDELTA_STEPS = "7:12"
$Checkpoint = "$Work/repair-reference/checkpoint-6"
foreach ($Run in "reference", "broken", "repaired") {
    $env:RUNDELTA_TRACE = "$Work/repair-$Run.json"
    $Resume = @()
    if ($Run -ne "reference") { $Resume = @("--resume_from_checkpoint", $Checkpoint) }
    if ($Run -eq "broken") { $Resume += @("--ignore_data_skip", "true") }
    uv run --no-sync --with datasets==5.2.0 --with evaluate==0.4.6 python "$Work/run_glue.py" `
        --model_name_or_path google/bert_uncased_L-2_H-128_A-2 `
        --model_revision 30b0a37ccaaa32f332884b96992754e246e48c5f `
        --train_file "$Work/train.csv" --validation_file "$Work/validation.csv" --output_dir "$Work/repair-$Run" `
        --do_train --do_eval --use_cpu --full_determinism --seed 13 --data_seed 13 `
        --max_seq_length 64 --max_steps 12 --gradient_accumulation_steps 2 `
        --per_device_train_batch_size 4 --per_device_eval_batch_size 8 --learning_rate 0.0005 `
        --save_strategy steps --save_steps 6 --logging_strategy no --disable_tqdm true `
        --dataloader_pin_memory false --report_to none @Resume
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $Run" }
}
$env:RUNDELTA_TRACE = $null
$env:RUNDELTA_STEPS = $null
uv run --no-sync python -m rundelta.trainer_trace "$Work/repair-reference.json" "$Work/repair-broken.json" `
    --repaired "$Work/repair-repaired.json"
```

See the [measured verdict](../results/trainer-repair.md) for the positive run and the negative control.
