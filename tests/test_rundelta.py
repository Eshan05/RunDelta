import numpy as np
import pytest

from rundelta.digits import load_split, split_fingerprint
from rundelta.experiment import BASE, thread_cases
from rundelta.fingerprint import fingerprint
from rundelta.runner import run_once, summarize
from rundelta.resume import digest
from rundelta.sklearn_state import fitted_fingerprint

QUICK = dict(BASE, epochs=2)


def test_digits_split_is_fixed_disjoint_and_stratified():
    inputs, labels, train, held_out = load_split()
    _, _, repeat_train, repeat_held_out = load_split()
    np.testing.assert_array_equal(train, repeat_train)
    np.testing.assert_array_equal(held_out, repeat_held_out)
    assert (len(train), len(held_out)) == (1347, 450)
    np.testing.assert_array_equal(np.sort(np.r_[train, held_out]), np.arange(len(labels)))
    for rows in (train, held_out):
        expected = np.bincount(labels) * len(rows) / len(labels)
        np.testing.assert_allclose(np.bincount(labels[rows]), expected, atol=1)
    assert split_fingerprint(inputs, labels, train, held_out) != split_fingerprint(
        inputs, labels, train, held_out[::-1],
    )


def test_bfloat16_hash_keeps_dtype_shape_and_bit_pattern():
    torch = pytest.importorskip("torch")
    data = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.bfloat16)
    assert digest(data.T) == digest(data.T.contiguous())
    assert digest(data) != digest(data.float())
    assert digest(data) != digest(data.view(torch.int16))
    assert digest(data) != digest(data.reshape(-1))
    assert digest(data[0, 0]) != digest(data[0, :1])
    assert digest(torch.tensor(0.0, dtype=torch.bfloat16)) != digest(torch.tensor(-0.0, dtype=torch.bfloat16))


def test_fitted_fingerprint_detects_tree_change_separately_from_predictions():
    from sklearn.datasets import load_iris
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from threadpoolctl import threadpool_limits

    inputs, labels = load_iris(return_X_y=True)
    with threadpool_limits(limits=1):
        rf = RandomForestClassifier(n_estimators=3, random_state=4).fit(inputs, labels)
        hgb = HistGradientBoostingClassifier(max_iter=3, random_state=4).fit(inputs, labels)
        for model, field, at, replacement in (
            (rf, rf.estimators_[0].tree_.value, (0, 0, 0), 0.875),
            (hgb, hgb._predictors[0][0].nodes["gain"], 0, 12345),
        ):
            saved, predictions = fitted_fingerprint(model), model.predict_proba(inputs)
            assert fitted_fingerprint(model) == saved
            field[at] = replacement
            assert fitted_fingerprint(model) != saved
            np.testing.assert_array_equal(model.predict_proba(inputs), predictions)


def test_hash_uses_native_bytes_names_shapes_and_dtype():
    value = np.array([0.0, 1.0], dtype=np.float32)
    expected = fingerprint({"weight": value, "epoch": 1})
    assert len(expected) == 64
    assert fingerprint({"epoch": 1, "weight": value.copy()}) == expected
    assert fingerprint({"weight": value.astype(np.float64), "epoch": 1}) != expected
    assert fingerprint({"weight": value.reshape(1, 2), "epoch": 1}) != expected
    assert fingerprint({"bias": value, "epoch": 1}) != expected
    signed_zero = np.array([-0.0, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(value, signed_zero)
    assert fingerprint({"weight": signed_zero, "epoch": 1}) != expected


def test_thread_cases_only_change_threads_within_each_cell():
    cells = set()
    for _, arms in thread_cases():
        assert [cfg["threads"] for cfg, _ in arms] == [1, 1, 1, 2, 2, 2]
        first = arms[0][0]
        cells.add((first["hidden"], first["batch"]))
        for cfg, env in arms:
            assert cfg == dict(BASE, threads=cfg["threads"], hidden=first["hidden"], batch=first["batch"])
            assert env == {}
    assert cells == {(128, 64), (128, 512), (1024, 64), (1024, 512)}


def test_summarize_hand_computation():
    a = dict(state={"weight": np.array([1., 2.])}, hashes={"model": "x"},
             predictions=np.array([1, 2]), acc=0.9, dataset_hash="data")
    b = dict(a, state={"weight": np.array([1., 2.5])}, hashes={"model": "y"},
             predictions=np.array([1, 3]), acc=0.8)
    assert summarize([a, b, a]) == {
        "n": 3, "distinct_hashes": {"model": 2}, "max_abs_diff_vs_first": 0.5,
        "max_prediction_changes_vs_first": 1, "acc_min": 0.8, "acc_max": 0.9,
    }


def test_different_seeds_really_give_different_weights():
    a, b = run_once(QUICK), run_once(dict(QUICK, seed=1))
    assert a["dataset_hash"] == b["dataset_hash"]
    assert a["hashes"]["model"] != b["hashes"]["model"]
    assert a["hashes"]["optimizer"] != b["hashes"]["optimizer"]
    assert a["hashes"]["rng"] != b["hashes"]["rng"]


def test_dtype_changes_the_result_so_the_harness_can_see_differences():
    a, b = run_once(QUICK), run_once(dict(QUICK, dtype="float64"))
    assert {tensor.dtype for tensor in a["state"].values()} == {np.dtype("float32")}
    assert {tensor.dtype for tensor in b["state"].values()} == {np.dtype("float64")}
    assert fingerprint(a["state"]) == a["hashes"]["model"]
    assert fingerprint(b["state"]) == b["hashes"]["model"]
    assert a["hashes"]["model"] != b["hashes"]["model"]


def test_unseeded_numpy_shuffle_is_detected_as_nondeterministic():
    runs = [run_once(dict(QUICK, shuffle="numpy_unseeded")) for _ in range(3)]
    assert summarize(runs)["distinct_hashes"]["rng"] == 3


def test_same_everything_twice_is_recorded_not_assumed():
    # this test records the observation instead of asserting bitwise equality is guaranteed
    a, b = run_once(QUICK), run_once(QUICK, trace=True)
    s = summarize([a, b])
    assert a["torch_threads"] == QUICK["threads"]
    assert a["environment"]["thread_settings"]["OMP_NUM_THREADS"] == "2"
    assert s["distinct_hashes"]["model"] in (1, 2)
    assert s["distinct_hashes"]["rng"] == 1
    assert s["max_abs_diff_vs_first"] < 1e-3
    assert "trace" not in a
    assert len(b["trace"]["steps"]) == 44
    assert (b["trace"]["steps"][-1]["epoch"], b["trace"]["steps"][-1]["batch"]) == (2, 22)
    assert len(b["trace"]["steps"][-1]["update"]) == 64
