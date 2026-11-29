# Replay the first CPU/GPU training difference

Digits MLP, FP32, NVIDIA GeForce GTX 1650; seed 0 and one CPU thread. All arms used deterministic PyTorch algorithms and the same CPU-generated initial weights and batch order. No training fault was injected. Each arm trained for 44 updates in a fresh process.

| CPU vs GPU | First different call in step 1 | Inputs to that call | First training-stage difference | Final model matches | Held-out labels changed |
| --- | --- | --- | --- | --- | ---: |
| Native | `0` (Linear) | match | Step 1, `forward` | no | 0/450 |
| One shared Linear | `2` (Linear) | match | Step 1, `forward` | no | 0/450 |

The intervention routes only layer `0` through the same CPU linear operation in both runs, including autograd for that layer. The CPU-only repeat with this substitution matched the native CPU trace, final model and optimizer, and held-out labels. Other layers still ran on the original device.

## Replay on identical operands

The isolated biased linear replay reproduced both recorded output fingerprints for inputs `[64, 64]` and weights `[128, 64]`.

| Comparison | Different FP32 entries | Maximum absolute difference |
| --- | ---: | ---: |
| Native linear | 5761/8192 | 2.38e-07 |
| Matrix product without bias | 6276/8192 | 2.38e-07 |

Adding the bias separately reproduced the native linear fingerprints on both backends. The disagreement was already present in the matrix product.

## Accumulation-order control

Keep the real matrix shapes but use exact products comprising only 2^24, 1 and -2^24. The exact sum is one for every placement. Bias is zero, so the test isolates the sum of products.

| Nonzero product indices | Native CPU | Native CUDA | FP32 reference order(s) matching CPU / CUDA |
| --- | --- | --- | --- |
| 0, 1, 2 | 0 | 0 | forward, pairwise / forward, pairwise |
| 0, 1, 8 | 0 | 0 | forward, pairwise / forward, pairwise |
| 0, 8, 32 | 0 | 1 | forward, pairwise / reverse |
| 1, 2, 3 | 0 | 0 | forward / forward |
| 0, 32, 63 | 0 | 0 | forward / forward |
| 0, 7, 47 | 0 | 0 | forward, pairwise / forward, pairwise |

On the original training operands, separately rounded FP32 dot products produced the following mismatch counts. Lower means a closer bitwise match to that native result, not more accurate predictions.

| Reference order | CPU mismatches | CUDA mismatches |
| --- | ---: | ---: |
| forward | 3433 | 6274 |
| reverse | 6715 | 6372 |
| pairwise | 6295 | 5539 |

A different grouping or order of additions is sufficient to reproduce the cancellation behavior in the controlled probe. This does not recover the native kernels' full accumulation trees or establish their exact rounding choices on the training operands. The shared CPU call is a diagnostic intervention, not a fast or general cross-device determinism mode.

Related work: [Taming Bitwise Behavior in GPU Kernels with Tensor Core](https://arxiv.org/abs/2609.11356) uses controlled arithmetic probes and additionally reconstructs and verifies supported GPU kernels. This study does not reproduce the paper's Tensor Core or compiler results.
