# Visual question answering: CPU repeat and device comparison

Pretrained [GIT-base VQAv2](https://huggingface.co/microsoft/git-base-vqav2/tree/a1847946b7f6bd5aa92d1326714d50dd7b11aad0), 177,159,738 parameters. FP32 throughout. Four answer-only updates at batch size one (AdamW, learning rate 1e-5); only the final decoder block (7,087,872 parameters) was trainable. The vision encoder, image projection and remaining decoder weights were frozen.
Photos: [scikit-image examples](https://github.com/scikit-image/scikit-image/tree/e8a42ba85aaf5fd9322ef9ca51bc21063b22fcae/skimage/data). Train on the cat and rocket; evaluate on the astronaut and coffee photos. Held-out prompts are repeated verbatim on both photos.
PyTorch 2.12.1+cu126; Transformers 5.24.1. A fresh process per run. Each run trained and decoded on the same device, with no injected fault.

| Run vs CPU reference | First difference | Final trainable state matches | Raw / normalized answer changes | Correct answers | Correct image swaps |
| --- | --- | --- | ---: | ---: | ---: |
| cpu-reference | None | yes | 0 / 0 | 4/4 | 2/2 |
| cpu-repeat | None | yes | 0 / 0 | 4/4 | 2/2 |
| NVIDIA GeForce GTX 1650 | Step 1, `vision_encoder` | no | 0 / 0 | 4/4 | 2/2 |

## Held-out answers

| Photo | Question | Expected | cpu-reference | cpu-repeat | cuda |
| --- | --- | --- | --- | --- | --- |
| `astronaut.png` | Is there a person in the photo? | yes | yes | yes | yes |
| `coffee.png` | Is there a person in the photo? | no | no | no | no |
| `astronaut.png` | Is there a cup in the photo? | no | no | no | no |
| `coffee.png` | Is there a cup in the photo? | yes | yes | yes | yes |

An image swap is correct only if the same question gets both opposite answers right. Raw comparisons use the decoded answers unchanged; scoring ignores casing, surrounding whitespace and terminal punctuation. Higher correctness is better. This is a grounding check on two held-out photos, not a VQA benchmark or evidence that the photos were absent from pretraining. A first differing stage identifies where to look, not the exact operation or a fault.
