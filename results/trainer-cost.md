# Trainer tracing overhead

FP32 SmolLM2-135M, 134,745,408 total parameters; 230,400 trainable LoRA parameters. 32 optimizer steps per run, batch size 1, at most 32 tokens. NVIDIA GeForce GTX 1650, PyTorch 2.12.1+cu126, Transformers 5.24.1. All final model, optimizer and scheduler fingerprints matched.

| Mode | Repeats | Step median | Total time (range) | Peak host RSS (range) | Peak CUDA allocation | Trace size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 3 | 442.4 ms | 16.71 s (16.32-17.87) | 1715 MiB (1526-1904) | 551 MiB | 0.0 KiB |
| Full | 3 | 1952.2 ms | 72.01 s (71.43-75.22) | 1881 MiB (1579-2072) | 551 MiB | 23.1 KiB |
| Window (13-20) | 3 | 476.2 ms | 35.73 s (34.95-39.50) | 1431 MiB (1292-2009) | 551 MiB | 6.3 KiB |

Full trace took **4.31x** the untraced time; the window took **2.14x**. Median time per step inside the window was 2224.2 ms.
Every window recorded exactly the same step fingerprints as the corresponding full trace.

Capture fingerprints the whole model after each recorded update, including the frozen base weights. The CUDA path copies tensors to host memory before hashing them. This experiment measures the combined cost of capture, not how much of it comes from device transfers versus hashing, or how the same run would behave on CPU.

Lower time, memory and trace size mean less overhead. Each arm ran in a fresh process; arm order rotated across repeats. Step time is the median of per-run medians after the first four steps. A window's step median includes both recorded and unrecorded steps. Total time includes the capture context, the window-exit snapshot, trace serialization and the Trainer call, but not model loading or the final verification hash. Step timings bracket batch execution, not the window-exit snapshot. Host RSS is the process high-water mark (including startup); check the range before interpreting a median. CUDA allocation is the peak managed by PyTorch after resetting the counter just before training, not total GPU memory. Timing synchronizes CUDA at step boundaries in every arm. The small text fixture is a performance workload, not a quality benchmark.
