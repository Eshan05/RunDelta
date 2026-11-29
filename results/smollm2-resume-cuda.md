# SmolLM2 checkpoint resume: NVIDIA GeForce GTX 1650

PyTorch 2.12.1+cu126, FP32, 230,400 trainable LoRA parameters, batch size 1, up to 32 tokens. A fresh process ran each arm.
Base: [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2).

The reference saved a checkpoint after step 4 and continued. Both resumes restored its LoRA weights, AdamW state, RNG state, and sample permutation. Only the broken resume restarted the sampler cursor at zero.

- **Clean resume:** all 4 resumed steps and all final hashes matched the reference.
- **Lost sampler position:** first mismatch at step 5, batch data. Expected sample 11, got sample 1 (zero-based IDs).
- **Held-out effect:** 1/50 top-token predictions changed. Mean next-token NLL (lower is better): 3.805056 reference, 3.791245 broken resume.
- **Peak PyTorch CUDA allocation:** 615.6 MiB, excluding context and non-PyTorch allocations.

This is a resume-correctness check on a small authored corpus, not a language-quality benchmark.
