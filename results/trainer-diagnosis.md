# Trainer diagnosis and controlled replay

CPU, PyTorch 2.15.0+cpu, Transformers 5.24.1. Pinned tiny GPT-2 and a fixed token fixture per seed; four observed steps after checkpoint 4. Broken and repaired resumes use the same checkpoint; the reference runs uninterrupted. Each broken run modifies one component. Held-out next-token choices are checked on six separate examples.

The initial hypothesis sees only the public trace pair, not the injection name. The single intervention is declared separately for verification.

| Injected change | Expected inference | Correct hypothesis | Confirmed on replay | Exact repair |
| --- | --- | ---: | ---: | ---: |
| skip-sampler-restore | sampling | 5/5 | 5/5 | 5/5 |
| mask-training-label | input_preparation | 5/5 | 5/5 | 5/5 |
| reset-dropout-rng | forward_rng | 5/5 | 5/5 | 5/5 |
| forget-adam-moments | optimizer_state | 5/5 | 5/5 | 5/5 |
| rewind-scheduler | scheduler | 5/5 | 5/5 | 5/5 |
| change-dropout-rate | unknown | 5/5 | n/a | 5/5 |

Clean control: no cause reported on 5/5 seeds.

The dropout-rate control is deliberately unrecorded by the diagnostics. Matching pre-forward Torch RNG with different logits does not identify the cause. A run can pass exact repair verification without enough evidence to classify what was repaired.

These are injected changes on one small Trainer setup, not accuracy estimates for arbitrary incidents.
