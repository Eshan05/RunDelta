from copy import deepcopy

import pytest

from rundelta.photo_resume import BOUNDARY, STEPS, TILE, digest, random_crop, verify_runs
from rundelta.resume import restore_checkpoint, save_checkpoint
from rundelta.trajectory import STAGES


def test_local_checkpoint_replays_the_crop_generator(tmp_path):
    import torch

    device = torch.device("cpu")
    model = torch.nn.Linear(2, 1)
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW(model.parameters())
    tile = torch.arange(TILE * TILE).reshape(TILE, TILE)
    generator = torch.Generator().manual_seed(2)
    for _ in range(BOUNDARY):
        random_crop(torch, tile, generator)

    path = tmp_path / "photo.pt"
    order = list(range(STEPS))
    save_checkpoint(
        torch, path, {}, BOUNDARY, order, BOUNDARY, params, opt, device,
        generators={"crop": generator},
    )
    original, offset = random_crop(torch, tile, generator)
    clean = torch.Generator().manual_seed(2)
    assert restore_checkpoint(torch, path, {}, params, opt, device, generators={"crop": clean}) == (order, BOUNDARY)
    pixels, replayed_offset = random_crop(torch, tile, clean)
    assert replayed_offset == offset
    assert digest(pixels) == digest(original)

    reset = torch.Generator().manual_seed(2)
    assert restore_checkpoint(torch, path, {}, params, opt, device) == (order, BOUNDARY)
    pixels, _ = random_crop(torch, tile, reset)
    assert digest(pixels) != digest(original)


def test_photo_control_requires_matching_ids_and_a_pixel_mismatch():
    reference = {
        "settings": {"device": "cpu"}, "cursor": BOUNDARY,
        "initial": {"model": "weights", "optimizer": "optimizer", "rng": "global"},
        "initial_crop_rng": "saved",
        "steps": [
            dict.fromkeys(STAGES, "match") |
            {"step": step, "epoch": 1, "batch": step, "sample": str(step), "label": 0, "pixels": "crop"}
            for step in range(BOUNDARY + 1, STEPS + 1)
        ],
        "final": {"model": "trained"},
    }
    clean, broken = deepcopy(reference), deepcopy(reference)
    broken["initial_crop_rng"] = "reset"
    broken["steps"][0]["batch_data"] = "batch mismatch"
    with pytest.raises(ValueError, match="pixel mismatch"):
        verify_runs(reference, clean, broken)
    broken["steps"][0]["pixels"] = "different crop"
    assert verify_runs(reference, clean, broken)["step"] == BOUNDARY + 1
    broken["steps"][1]["sample"] = "wrong photo"
    with pytest.raises(ValueError, match="photo IDs or labels changed"):
        verify_runs(reference, clean, broken)
