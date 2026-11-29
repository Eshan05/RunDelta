# CUDA trajectory check

Windows, NVIDIA GeForce GTX 1650 (4 GiB, compute capability 7.5), driver 621.24. All four runs used Python 3.12.13 and the same locked PyTorch 2.12.1+cu126 environment, including the CPU run. Each fresh process trained for two epochs (44 steps). Initial weights and batch permutations were generated on CPU; only the shuffle control used a different permutation seed. PyTorch deterministic algorithms were enabled, with `CUBLAS_WORKSPACE_CONFIG=:4096:8` on CUDA.

All runs used the [fixed, stratified Digits split](report.md), with 1,347 training samples and 450 held out. The trace fingerprint includes the split and row order, so traces from the previous split cannot be compared with these.

| Compared with the CUDA reference | First recorded mismatch | Held-out labels changed |
| --- | --- | ---: |
| Identical CUDA settings, fresh process | None; all 44 steps and final hashes matched | 0 / 450 |
| CUDA, only shuffle seed changed | Step 1, batch data | 45 / 450 |
| CPU, same initialization and batches | Step 1, forward logits | 0 / 450 |

The CPU and CUDA runs agreed on all held-out labels, not on the training trajectory. The comparison skips final RNG identity across devices because the CUDA fingerprint includes an extra RNG state. This checks one instrumented workload on one GPU, not determinism for other workloads or a performance comparison.

## Reproduce on Windows

Use the separate environment so the default CPU setup stays unchanged.

```powershell
pwsh -NoProfile -Command '$env:UV_PROJECT_ENVIRONMENT = ".venv-cuda"; uv sync --locked --no-group cpu --extra cuda'
$python = ".\.venv-cuda\Scripts\python.exe"
$out = "results/raw/trajectory-cuda"
& $python -m rundelta.trajectory record "$out/reference.json" --device cuda --threads 1 --deterministic
& $python -m rundelta.trajectory record "$out/repeat.json" --device cuda --threads 1 --deterministic
& $python -m rundelta.trajectory record "$out/shuffle.json" --device cuda --threads 1 --deterministic --shuffle-seed 1
& $python -m rundelta.trajectory record "$out/cpu.json" --device cpu --threads 1 --deterministic
foreach ($arm in "repeat", "shuffle", "cpu") {
    & $python -m rundelta.trajectory compare "$out/reference.json" "$out/$arm.json"
}
```
