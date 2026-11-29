# Photo augmentation checkpoint resume: NVIDIA GeForce GTX 1650

PyTorch 2.12.1+cu126, batch size 1, [MobileViT-XXS](https://huggingface.co/apple/mobilevit-xx-small/tree/e8752773142588ffa0580c4b0445b1dfb15cb162) pretrained on ImageNet-1k. Its backbone stayed frozen and bitwise unchanged. Only a new two-label classification head (642 parameters) was trained to identify the source of crops from the two [scikit-learn sample photographs](https://scikit-learn.org/stable/datasets/loading_other_datasets.html#sample-images).

Each arm ran in a fresh process. Both resumes restored the same trainable head, optimizer, sampler position, and global RNG. The broken arm skipped restoring only the dedicated crop generator.

- **Clean resume:** all 4 resumed steps and final hashes matched.
- **Lost crop RNG:** step 5 first differed at batch data, before the forward pass.
- **Same photo data before augmentation:** sample IDs and source labels matched at every resumed step.
- **Different crop at step 5:** tile `flower.jpg:184,420` in both runs. Crop offset (y, x) was (23, 6) in the reference and (3, 30) in the broken resume. Pixel hashes differed.

This tests replay of a random transform, not photo classification accuracy.
