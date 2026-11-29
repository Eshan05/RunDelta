# External Trainer resume validation

PyTorch 2.15.0+cpu; Transformers 5.24.1; CPU, FP32. Tiny random GPT-2; batch 1, 32 tokens, AdamW, linear decay, dropout enabled. Hugging Face Trainer owned the training loop and native checkpoint. Each seed ran in a fresh process; each arm within a seed constructed a fresh Trainer and model.

Expected locations were declared in advance. The comparator received only the traces, not the fault name. Step 5 is the first step after the checkpoint.

| Case | Expected first recorded difference | Correct / tested |
| --- | --- | ---: |
| clean | None | 5 / 5 |
| skip-sampler-restore | Step 5, `batch_data` | 5 / 5 |
| reset-dropout-rng | Step 5, `forward` | 5 / 5 |
| forget-adam-moments | Step 5, `optimizer_state` | 5 / 5 |
| rewind-scheduler | Step 6, `learning_rate` | 5 / 5 |

Misses: **0**. Wrong locations: **0**. False flags on clean resumes: **0**.
Tracing changed final state in **0 / 5** healthy paired runs.

## Tracing cost

Paired medians across four warmed steps per arm. The timer covers the training step and callbacks, not loading, checkpoint I/O, or input retrieval. This is a small CPU workload, not an overhead bound.

| Seed | Without fingerprints (ms/step) | With fingerprints (ms/step) | Ratio |
| ---: | ---: | ---: | ---: |
| 13 | 16.70 | 24.54 | 1.47x |
| 29 | 13.95 | 22.75 | 1.63x |
| 47 | 61.75 | 70.23 | 1.14x |
| 61 | 16.09 | 25.23 | 1.57x |
| 83 | 18.10 | 27.99 | 1.55x |

This is evidence for four injected faults on one external trainer and one small model, not evidence about natural incidents, other trainers, or distributed training.
