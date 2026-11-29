# Trainer resume validation plan

Test Hugging Face Trainer's own CPU training loop and checkpoint format on a pinned tiny GPT-2. Five independent seeds (13, 29, 47, 61, 83) each get a fixed token fixture. Save after step 4 of an eight-step run and compare steps 5 through 8. This is a correctness test, not a language model benchmark.

| Change at resume | Expected first recorded mismatch |
| --- | --- |
| None | No mismatch and identical final state |
| Let Trainer skip restoring the data position | Step 5, batch data |
| Replace only the restored Torch CPU RNG, with dropout active | Step 5, forward output |
| Clear Adam's per-parameter moments and step counters without changing its parameter groups | Step 5, optimizer state before the update |
| Rewind the linear scheduler cursor by one, leaving the optimizer's current LR intact | Step 6, learning rate used for the update |

Score the first recorded mismatch without passing a fault label to the comparator. An injected fault counts as localized only if step and stage both agree. Record misses, wrong locations, and false flags separately. Each seed also trains without fingerprinting; compare final model, optimizer, scheduler, and Torch RNG hashes against the traced reference to check for observer effects. Alternate run order across seeds and record warmed step timings with the same lightweight timer in both arms. These timings exclude startup, data retrieval, and checkpoint writes.

The optimizer extras are observed at the callback immediately before the update; update hashes are taken before the scheduler advances. This distinction makes a scheduler cursor bug detectable without mistaking it for a change to Adam's moments. This is deliberately single-device, single-worker coverage with no claims about natural incidents or distributed training.

```sh
uv run --locked --extra models python -m rundelta.trainer_validation --out results/raw/trainer-validation
```
