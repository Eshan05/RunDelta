from copy import deepcopy

import pytest

from rundelta.resume import BOUNDARY, STEPS, digest, restore_checkpoint, rng_snapshot, verify_runs
from rundelta.trajectory import STAGES


def test_checkpoint_restores_parameters_optimizer_rng_and_sampler(tmp_path):
    import torch

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    state = dict(model.named_parameters())
    before = (digest(state), digest(optimizer.state_dict()))
    device = torch.device("cpu")
    settings = {"device": "cpu"}
    path = tmp_path / "checkpoint.pt"
    order = list(reversed(range(STEPS)))
    torch.save({
        "settings": settings, "step": BOUNDARY, "cursor": BOUNDARY, "order": order,
        "adapter": {name: parameter.detach() for name, parameter in state.items()},
        "optimizer": optimizer.state_dict(), "rng": rng_snapshot(torch, device),
    }, path)
    expected_random = torch.rand(5)
    target = torch.nn.Linear(2, 1)
    target_state = dict(target.named_parameters())
    target_opt = torch.optim.AdamW(target.parameters())
    assert restore_checkpoint(torch, path, settings, target_state, target_opt, device) == (order, BOUNDARY)
    assert (digest(target_state), digest(target_opt.state_dict())) == before
    torch.testing.assert_close(torch.rand(5), expected_random, rtol=0, atol=0)
    assert restore_checkpoint(
        torch, path, settings, target_state, target_opt, device, reset_sampler=True,
    ) == (order, 0)
    torch.testing.assert_close(torch.rand(5), expected_random, rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match"):
        restore_checkpoint(torch, path, {"device": "cuda"}, target_state, target_opt, device)


def test_resumed_trace_checks_absolute_step_and_refuses_incomplete_controls():
    reference = {
        "settings": {"device": "cpu"}, "cursor": BOUNDARY,
        "initial": {"model": "weights", "optimizer": "state", "rng": "random"},
        "steps": [
            dict.fromkeys(STAGES, "match") | {"step": step, "epoch": 1, "batch": step}
            for step in range(BOUNDARY + 1, STEPS + 1)
        ],
        "final": {"model": "trained", "optimizer": "state", "rng": "random"},
        "held_out": {"mean_nll": 0.5, "predictions": [0, 1]},
    }
    clean, broken = deepcopy(reference), deepcopy(reference)
    broken["cursor"] = 0
    broken["steps"][0]["batch_data"] = "wrong batch"
    result = verify_runs(reference, clean, broken)
    assert result["step"] == BOUNDARY + 1
    assert result["stage"] == "batch_data"
    clean["steps"].pop()
    with pytest.raises(ValueError, match="does not cover"):
        verify_runs(reference, clean, broken)
