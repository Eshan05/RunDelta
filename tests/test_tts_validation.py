import numpy as np
import pytest

from rundelta.tts_validation import measure


def test_measure_exact_and_changed_waveforms():
    reference = np.array([0.0, 0.5], dtype=np.float32)
    np.testing.assert_equal(measure(reference, reference.copy()), {"exact": True, "rmse": 0.0, "max_abs": 0.0})
    result = measure(reference, np.array([0.0, 0.25], dtype=np.float32))
    assert not result["exact"]
    assert result["max_abs"] == 0.25
    assert result["rmse"] == pytest.approx(0.25 / 2**0.5)


def test_unequal_duration_is_not_silently_aligned():
    assert measure(np.ones(3), np.ones(4)) == {"exact": False, "rmse": None, "max_abs": None}


def test_exact_comparison_does_not_discard_native_dtype_or_signed_zero():
    left = np.array([-0.0], dtype=np.float32)
    for right in (np.array([0.0], dtype=np.float32), left.astype(np.float64)):
        assert measure(left, right) == {"exact": False, "rmse": 0.0, "max_abs": 0.0}
