# Speech synthesis: compare CPU- and GPU-trained checkpoints

[SpeechT5](https://huggingface.co/microsoft/speecht5_tts/tree/30fcde30f19b87502b8435427b5f5068e401d5f6) (144,431,684 parameters) and [HiFi-GAN](https://huggingface.co/microsoft/speecht5_hifigan/tree/bb6f429406e86a9992357a972c0698b22043307d). Four FP32 AdamW steps at 1e-5 on real LibriSpeech text/audio. Only the pretrained mel projection (123,040 parameters) was updated. All runs used the same published CMU ARCTIC conditioning vector, not the LibriSpeech reader's voice. No fault was injected.

PyTorch 2.12.1+cu126. Prenet dropout was disabled during training. Each trained model synthesized the same three new prompts on CPU with the original prenet dropout and seed 555 reset per prompt. The vocoder stayed fixed. This changes the training backend, not the synthesis or transcription backend.

| Training run | First recorded difference | Final trainable state matches | Exact float waveforms | Whisper WER | Phonon-2 WER |
| --- | --- | --- | ---: | ---: | ---: |
| cpu-reference | None | yes | 3/3 | 0.00% (0/27) | 0.00% (0/27) |
| cpu-repeat | None | yes | 3/3 | 0.00% (0/27) | 0.00% (0/27) |
| NVIDIA GeForce GTX 1650 | Step 1, `text_encoder` | no | 0/3 | 0.00% (0/27) | 0.00% (0/27) |

Second speech recognizer: Phonon-2 via `fermion 0.2.15, five-value profile, cpu engine`.

## Held-out synthesis

Each number compares a candidate to the CPU reference on the same prompt. Lower error means closer signals, not better-sounding speech. Same-length comparisons use sample or frame positions as generated; unequal lengths are not truncated or aligned.

| Training run | Prompt | Waveform duration | Waveform RMSE | Peak absolute difference | Log-mel RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu-repeat | 1 | 2.400 s | 0 | 0 | 0 |
| cpu-repeat | 2 | 2.464 s | 0 | 0 | 0 |
| cpu-repeat | 3 | 2.912 s | 0 | 0 | 0 |
| cuda | 1 | 2.400 s | 2.05e-06 | 5.24e-05 | 2.36e-06 |
| cuda | 2 | 2.464 s | 1.01e-05 | 0.000868 | 3.68e-06 |
| cuda | 3 | 2.912 s | 1.95e-05 | 0.00088 | 6.34e-06 |

## Transcription

1. The coffee is cold, but the bread is warm.
2. Please bring the blue notebook to the front desk.
3. We took the last train home just before midnight.

- Whisper, cpu-repeat: 0/3 normalized transcripts changed.
- Whisper, cuda: 0/3 normalized transcripts changed.
- Phonon-2, cpu-repeat: 0/3 normalized transcripts changed.
- Phonon-2, cuda: 0/3 normalized transcripts changed.

WER counts edits per reference word (lower is better). Both recognizers use the exported 16-bit WAV; the signal metrics use unquantized float arrays. ASR agreement is a check on which words came through, not a listening test or a measure of voice quality. The trace locates the first measured mismatch, not a specific kernel.
