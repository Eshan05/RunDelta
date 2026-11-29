from copy import deepcopy

import pytest

from rundelta.trainer_cost import summarize


def measurement(mode, steps, wall_time):
    return {
        "mode": mode, "device": "CPU", "parameters": 100, "trainable_parameters": 10,
        "environment": {"packages": {"torch": "test"}}, "transformers": "test",
        "step_seconds": steps, "elapsed_seconds": wall_time, "peak_rss_bytes": 2**20,
        "peak_cuda_bytes": None, "trace_bytes": 0, "final": {"model": "same"},
    }


def test_summary_skips_warmup_and_reports_captured_steps_separately():
    runs = [
        measurement("off", [10] * 4 + [1, 1, 1, 1], 10),
        measurement("full", [10] * 4 + [3, 3, 3, 3], 30),
        measurement("window", [10] * 4 + [1, 3, 1, 1], 15),
    ]
    report, stats = summarize(runs, 8, (6, 6))
    assert stats["off"]["step_ms"] == stats["window"]["step_ms"] == 1000
    assert stats["window"]["captured_step_ms"] == 3000
    assert "3.00x" in report and "1.50x" in report


def test_summary_rejects_changed_final_state():
    off = measurement("off", [1] * 8, 8)
    traced = deepcopy(off)
    traced["mode"], traced["final"] = "full", {"model": "different"}
    with pytest.raises(ValueError, match="identical final state"):
        summarize([off, traced], 8, (6, 6))
