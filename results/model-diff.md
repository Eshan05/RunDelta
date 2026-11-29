# Model diff

- **Base:** [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
- **Left:** [lhoestq/finetune_smollm2_python](https://huggingface.co/lhoestq/finetune_smollm2_python/tree/471b2334cda1ec95dce1340b3388b9ab1a0a2016)
- **Right:** [hfm8tr/smollm2-135m-smoltalk-lora](https://huggingface.co/hfm8tr/smollm2-135m-smoltalk-lora/tree/fb39c7012c3b125f94d2bb1a093254994053f4ca)
- The left adapter does not record the commit it was trained on. It was applied to the base linked above.
- The right adapter does not record the commit it was trained on. It was applied to the base linked above.

## Where the weights changed

| Target | Left | Right | Shared |
| --- | ---: | ---: | ---: |
| `q_proj` | 30 | 30 | 30 |
| `v_proj` | 30 | 30 | 30 |

Largest differences between effective LoRA deltas (Frobenius norm). An untargeted layer has zero delta. Cosine compares direction only when both deltas are nonzero; a large difference is not a measure of importance.

| Layer | Left norm | Right norm | Difference norm | Cosine |
| --- | ---: | ---: | ---: | ---: |
| `model.layers.14.self_attn.q_proj` | 0.001 | 0.365 | 0.365 | -0.012 |
| `model.layers.1.self_attn.q_proj` | 0.001 | 0.364 | 0.364 | 0.006 |
| `model.layers.28.self_attn.q_proj` | 0.001 | 0.349 | 0.349 | 0.001 |
| `model.layers.13.self_attn.q_proj` | 0.001 | 0.349 | 0.349 | 0.006 |
| `model.layers.12.self_attn.q_proj` | 0.001 | 0.348 | 0.348 | 0.003 |
| `model.layers.0.self_attn.q_proj` | 0.001 | 0.348 | 0.348 | -0.005 |

## What changed on shared inputs

All arms use the base tokenizer and exactly the same prefix tokens. Preferences are based on mean log probability per continuation token. JS measures next-token distribution disagreement in bits (zero means identical), not correctness. These are hand-written probes, not a quality benchmark.

| Probe | Base prefers | Left prefers | Right prefers | Left vs right JS (bits) |
| --- | --- | --- | --- | ---: |
| Python: sorted copy | `sorted(items)` | `sorted(items)` | `sorted(items)` | 0.0015 |
| Python: count items | `len(items)` | `len(items)` | `len(items)` | 0.0029 |
| Python: strip whitespace | `text.strip()` | `text.strip()` | `text.strip()` | 0.0026 |
| Python: absolute value | `abs(x)` | `abs(x)` | `abs(x)` | 0.0034 |
| Chat: polite reminder | `Just a friendly reminder` | `Just a friendly reminder` | `Just a friendly reminder` | 0.0200 |
| Chat: condensation | `Water vapor turns into liquid.` | `Water vapor turns into liquid.` | `Water vapor turns into liquid.` | 0.0615 |
| Chat: day and night | `Earth rotates.` | `Earth rotates.` | `Earth rotates.` | 0.0108 |
| Chat: thank-you note | `Thank you so much for helping.` | `Thank you so much for helping.` | `Thank you so much for helping.` | 0.0063 |
