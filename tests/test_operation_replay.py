import numpy as np
import pytest

from rundelta.operation_replay import bit_difference, first_operation, rounded_dot


def test_fixed_orders_separate_rounding_from_products():
    inputs = np.ones((1, 3), dtype=np.float32)
    weight = np.array([[2**24, 1, -(2**24)]], dtype=np.float32)
    assert rounded_dot(inputs, weight, "forward").item() == 0.0
    assert rounded_dot(inputs, weight, "reverse").item() == 1.0
    assert rounded_dot(inputs, weight, "pairwise").item() == 0.0


def test_bitwise_metric_does_not_hide_signed_zeros():
    left = np.array([-0.0, 1.0], dtype=np.float32)
    right = np.array([0.0, 1.0], dtype=np.float32)
    assert bit_difference(left, right) == {"different": 1, "total": 2, "max_abs": 0.0}


def test_localization_distinguishes_matching_from_changed_operands():
    left = [
        {"name": "0", "operator": "Linear", "operands": "a", "output": "b"},
        {"name": "1", "operator": "ReLU", "operands": "b", "output": "c"},
    ]
    right = [left[0], left[1] | {"output": "d"}]
    assert first_operation(left, right) == {"name": "1", "operator": "ReLU", "same_operands": True}
    right[1]["operands"] = "other"
    assert not first_operation(left, right)["same_operands"]
    with pytest.raises(ValueError, match="do not align"):
        first_operation(left, right[::-1])
