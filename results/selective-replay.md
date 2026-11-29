# Selective CPU reference calls on CUDA

The original [operation replay](operation-replay.md) swapped the first differing `Linear` call on one seed. This follow-up runs 44 updates per arm on the same FP32 Digits MLP for three new seeds (17, 31, 73) on CPU and a GTX 1650. Initialization and batch order are paired. Each arm starts in a fresh process with deterministic algorithms enabled.

The GPU arms route zero, one, or all three `Linear` modules through the same CPU operation, including autograd for those modules. All other operations stay on the original device. The first-layer policy selects the first mismatching call with identical operands in the native trace. The off-target control routes only the final `Linear`. A CPU-side control applies the same wrapper to all three modules and must exactly reproduce the CPU reference.

| CUDA policy | CPU-routed Linear modules | First-forward calls matching in order (of 5) | First remaining training mismatch | Exact final model and optimizer |
| --- | ---: | ---: | --- | ---: |
| Native | 0 | 0 | Step 1 forward, all seeds | 0/3 |
| Final Linear only | 1 | 0 | Step 1 forward, all seeds | 0/3 |
| First differing Linear only | 1 | 2 | Step 1 forward, all seeds | 0/3 |
| All Linear modules | 3 | 5 | Step 1 gradients, all seeds | 0/3 |

The targeted single swap matched the first `Linear` and `ReLU`, while the equally sized off-target intervention did not advance agreement. Sharing all three matched the complete first forward pass, but training still diverged in the first update. The CPU-side control matched in all three trials. None of the GPU arms changed the argmax on any of the 450 held-out samples in the [stratified split](report.md).

This isolates which forward replacements are sufficient for first-forward agreement on one MLP. It does not identify the exact kernel responsible for the remaining mismatch, make training bitwise deterministic across devices, or establish a speed improvement. Moving activations and parameters between devices is a diagnostic control, not a deployment strategy.

With the same CUDA environment as the [original replay](operation-replay.md), run:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
& ./.venv-cuda/Scripts/python.exe -m rundelta.selective_replay --out results/raw/selective-replay
```

Use a new output directory. The command writes each trace and a combined `summary.json`.
