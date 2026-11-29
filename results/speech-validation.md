# Whisper speech training: CPU repeat and device comparison

FP32, 2,365,824 trainable parameters in the final pretrained decoder block; all other parameters frozen. Four fixed training clips, four held-out clips from a different chapter of the same speaker. Batch size 1, AdamW at 1e-5, no injected fault.
Model: [openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063). Audio: [LibriSpeech fixture](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a).
PyTorch: 2.12.1+cu126. A fresh process ran each arm. Each arm trained and decoded on the same device.

| Run vs CPU reference | First recorded difference | Final trainable state matches | Raw / normalized transcript changes | Held-out WER |
| --- | --- | --- | ---: | ---: |
| cpu-reference | None | yes | 0 / 0 | 4.00% (4/100) |
| cpu-repeat | None | yes | 0 / 0 | 4.00% (4/100) |
| NVIDIA GeForce GTX 1650 | Step 1, `encoder` | no | 0 / 0 | 4.00% (4/100) |

WER counts word edits per reference word after Whisper's English normalization. Lower is better. These are exact comparisons on a small fixed fixture, not a speech-quality or device-performance benchmark. A first differing stage does not identify a particular kernel or prove a fault.
