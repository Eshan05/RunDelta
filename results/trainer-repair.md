# Find and verify a broken Trainer resume

Hugging Face's upstream GLUE script trained a pretrained two-layer BERT on a fixed slice of SST-2. All runs used CPU, FP32, PyTorch 2.12.1+cu126, Transformers 5.24.1, initialization and data seed 13, and two microbatches per optimizer step. See the [reproduction steps](../examples/trainer-upstream.md#verify-a-checkpoint-repair).

The uninterrupted reference saved a checkpoint at step 6 and trained through step 12. Two fresh processes resumed from that checkpoint. The broken one set `ignore_data_skip=True`; the repaired one used `False`. All three recorded steps 7-12. The starting model and optimizer moments matched across the three traces.

| Resume vs. reference | First recorded difference | Matching steps from resume | End-of-training state | Held-out labels changed |
| --- | --- | ---: | --- | ---: |
| Broken | Step 7, microbatch 1, batch data | 0/6 | Model and optimizer differ; scheduler matches | 1/32 |
| Repaired | None | 6/6 | Model, optimizer and scheduler match | 0/32 |

## Evidence at the first mismatching batch

```text
reference  837446a419df  e3881e132598  54e52bd46770  a6332c71070b
broken     5ce28fb54e64  fab0e950a027  5b9bea4ca5b4  86ede3fb84eb
repaired   837446a419df  e3881e132598  54e52bd46770  a6332c71070b
```

These IDs are prefixes of hashes of the prepared tokens and their labels. The full batch fingerprint changed before logits, loss or an optimizer update was compared. Both resumed runs used the same checkpoint and seeds. The controlled flag change, the observed batch difference, and its reversal together implicate skipping the dataloader fast-forward, not a change in the checkpoint weights. This does not establish a cause for arbitrary batch mismatches.

## Verification and negative control

The public CLI returned `PASS` (exit 0) for the repaired run. Reusing the broken trace as the repair returned `FAIL` (exit 1), including failures for observed training, end-of-training state, batch identifiers, and held-out predictions. Independently reloading the saved step-12 tensors confirmed that the repaired model matched the reference exactly, while the broken model did not.

This verifies exact reproduction for the recorded resume and held-out set. It neither diagnoses unrelated failures automatically nor treats reference agreement as a claim that the repaired model is more accurate.
