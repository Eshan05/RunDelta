# Historical gradient accumulation incident

In October 2024, [the Transformers team documented a causal language model training bug](https://huggingface.co/blog/gradient_accumulation): averaging microbatch losses weights short and long microbatches equally. The correct objective divides the total token loss by the total number of valid targets in the accumulation group.

A [separate training script](../examples/incident_gradient_accumulation.py) reproduces that computation with a local GPT-2 configuration, padded sequences of unequal length, and two microbatches per update. It resumes from step 2 and runs through step 6. The faulty recipe installs a custom mean loss; the repair removes it and uses the stock causal LM loss. This recreates the reported mechanism on Transformers 5.24.1, not the old library release.

## What RunDelta saw

All three CPU trials matched on inputs and logits, then first diverged at **step 3, microbatch 1, loss**. The original independent reproduction preceded the normalization rule. Without the new probe, all three trials still return `unknown`. With it, RunDelta distinguished a per-microbatch mean from the correct token-weighted loss in all three trials. Removing the custom loss restored all four captured steps, the final model, optimizer and scheduler, and held-out predictions in both modes. Every existing trace field matched between the two capture modes; only the additional evidence changed the diagnosis.

The probe also exposed an error in the older fixture: a locally constructed GPT-2 did not advertise the causal loss type, so Trainer could count position zero as a target despite the shift. For seed 9 that gave 33 instead of 31 targets. The fixture now declares the causal loss type before constructing Trainer and asserts that the denominator equals the sum of the measured shifted targets. RunDelta rejects the old overcounted trace as insufficient evidence rather than confirming faulty arithmetic.

The losses below use the same first-group logits; the difference comes only from how the two microbatch means are combined. The token-weighted mean is the reference objective, not a lower-is-better score.

| Seed | Valid targets per microbatch | Equal microbatch mean | Token-weighted mean |
| ---: | --- | ---: | ---: |
| 9 | 10, 21 | 4.597555 | 4.610644 |
| 31 | 4, 20 | 4.608401 | 4.628629 |
| 73 | 12, 4 | 4.543620 | 4.525830 |

## Reproduce

```sh
uv run --locked --extra models python examples/incident_gradient_accumulation.py --seed 9 --out results/raw/gradient-incident-9
uv run --locked python -m rundelta.trainer_trace results/raw/gradient-incident-9/reference.json results/raw/gradient-incident-9/legacy-mean.json --repaired results/raw/gradient-incident-9/token-normalized.json
```

For the evidence mode, use a fresh output folder and add `--probe-loss` to training and `--intervention loss_normalization` to verification. Repeat both modes for seeds 31 and 73. The measured runs used CPU with PyTorch 2.12.1+cu126 and Transformers 5.24.1.
