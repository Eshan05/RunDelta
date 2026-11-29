# Debugger baselines

This benchmark compares five ways to inspect the same 12-step Hugging Face Trainer run. It uses a small CPU classifier, one thread, fixed inputs and seeds, and no model or dataset downloads.

## What each method recorded

- **RunDelta** used full Trainer capture, including batches, logits, gradients, optimizer state, and the model after training-end callbacks.
- **[PyTorch DebugMode](https://docs.pytorch.org/tutorials/recipes/debug_mode_tutorial.html)** recorded dispatched operations with input and output tensor hashes across the whole Trainer call. Trainer step boundaries grouped the log for comparison.
- **Ordinary hooks** fingerprinted each leaf module's forward outputs and backward output gradients. These hooks did not observe the optimizer or end-of-training callbacks.
- **Checkpoint bisection** saved standard Trainer checkpoints after steps 4, 8, and 12. A script binary-searched the paired model, optimizer, and scheduler snapshots. It also checked the final in-memory state. This measures what the snapshots show before replaying the narrowed interval, and assumes the state stays different once it diverges.
- **[TorchLens](https://johnmarktaylor91.github.io/torchlens/backward/)** captured each network forward pass and its operation gradients. The adapter saved their fingerprints and released each capture after that step. This does not measure TorchLens's sparse recording, monitoring, or intervention modes.

## Where each method found the difference

| Method | Labels changed before step 3 forward | Adam moment changed before step 6 update | Bias changed after the last update |
| --- | --- | --- | --- |
| RunDelta | Step 3, batch data | Step 6, optimizer state | Training end, final model |
| PyTorch DebugMode | Step 3, `aten::remainder.Scalar` | Step 6, `aten::add_.Tensor` | Training end, `aten::add_.Tensor` |
| Ordinary hooks | Step 3, last layer backward | Step 7, first layer forward (one step late) | Not visible |
| Checkpoint bisection | Between entry and step 4 | After step 4, by step 8 | After the step 12 checkpoint |
| TorchLens | Step 3, linear operation gradient | Step 7, linear operation output (one step late) | Not visible |

The exact count credits the correct training step or end boundary, not a correct diagnosis of the cause. Higher means more exact locations on these three fixtures. The two checkpoint intervals and the later gradient or activation changes are still evidence, just less precise.

```mermaid
xychart-beta horizontal
    title "Faults localized to the right step or end boundary"
    x-axis ["RunDelta (3)", "DebugMode (3)", "Hooks (1)", "Checkpoints (1)", "TorchLens (1)"]
    y-axis "Exact locations out of 3" 0 --> 3
    bar [3, 3, 1, 1, 1]
```

DebugMode reached the same three boundaries and supplied finer-grained operator evidence. RunDelta labeled the differences in Trainer terms. The two network-level captures did not observe changes outside their instrumented forward and backward passes. Checkpoints narrowed the search without an operator trace. None of the five flagged the clean repeat.

## Time and memory

Medians with observed ranges in parentheses. Lower is better on these cost metrics. The run used Windows on an AMD Ryzen 5 5600H, PyTorch 2.15.0+cpu, Transformers 5.24.1, and TorchLens 3.0.3.

| Method | Train and write artifacts, ms | Peak host RSS, MiB | Saved artifacts, KiB |
| --- | ---: | ---: | ---: |
| No capture | 244 (230 to 305) | 357.1 (356.4 to 357.7) | 0 |
| RunDelta | 245 (233 to 250) | 357.1 (357.0 to 357.2) | 9.7 |
| PyTorch DebugMode | 538 (506 to 611) | 403.9 (403.3 to 416.9) | 530.8 |
| Ordinary hooks | 272 (251 to 315) | 357.8 (357.3 to 358.1) | 6.2 |
| Checkpoint bisection | 288 (262 to 419) | 357.0 (356.7 to 357.4) | 160.2 |
| TorchLens | 3,585 (2,865 to 3,787) | 414.9 (414.9 to 415.3) | 10.2 |

```mermaid
xychart-beta horizontal
    title "Training and artifact writing time"
    x-axis ["Off (244 ms)", "RunDelta (245 ms)", "DebugMode (538 ms)", "Hooks (272 ms)", "Checkpoints (288 ms)", "TorchLens (3585 ms)"]
    y-axis "Median milliseconds, lower is better" 0 --> 4000
    bar [244, 245, 538, 272, 288, 3585]
```

```mermaid
xychart-beta horizontal
    title "Peak host memory during clean runs"
    x-axis ["Off (357.1)", "RunDelta (357.1)", "DebugMode (403.9)", "Hooks (357.8)", "Checkpoints (357.0)", "TorchLens (414.9)"]
    y-axis "Median MiB, lower is better" 0 --> 450
    bar [357.1, 357.1, 403.9, 357.8, 357.0, 414.9]
```

RunDelta matched DebugMode's step-level coverage on these faults with lower elapsed time and a lower process peak. It did not produce an operator trace, so those costs buy different information. RunDelta, hooks, and checkpointing had similar peak host memory here. The three repeats are too few to rank small timing differences. Checkpointing may also have little extra setup cost if a training job already saves those snapshots.

## Measurement

- **Elapsed time:** from before training to when the trace or checkpoints were written. It excludes imports, model and Trainer construction, and later comparison. Lower means less time for this workflow.
- **Memory:** peak host resident memory for the entire process through the end of the clean run, including framework startup. Lower means a smaller measured process peak. This is not GPU memory or incremental trace allocation.
- **Localization:** the first visible difference across three injected faults, checked against the known step or training-end boundary. A correct checkpoint interval is useful but not an exact step. A later consequence is not the fault location. No real-world detection rate or human debugging time is measured.

Three clean runs per method ran in fresh processes, with the order rotated. Each timing includes any initialization triggered by the first Trainer call or capture. The first repeat also ran the three faults and one clean comparison. The harness checks that no instrumentation changes the final model, optimizer, or scheduler fingerprints for either the clean or the faulted cases. The [per-run data](debugger-baselines.json) include scripted comparison time, but those reads were not standardized across methods: bisection opened checkpoint files; other methods matched evidence already in memory.

## Reproduce

From the repository root, use a new output directory:

```sh
uv run --locked --extra models --with torchlens==3.0.3 python examples/compare_debuggers.py --out results/raw/debugger-baselines
```

The command writes individual captures and a `summary.json`. The [benchmark source](../examples/compare_debuggers.py) defines the fixtures and measurement boundaries.
