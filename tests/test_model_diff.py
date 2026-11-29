import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rundelta.model_diff import check_adapter, check_adapter_keys, delta_metrics, js_bits, score_probes, validate_manifest


def test_example_uses_pinned_artifacts_and_unique_probes():
    path = Path(__file__).resolve().parents[1] / "examples/smollm2.json"
    example = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(example)
    example["base"]["revision"] = "main"
    with pytest.raises(ValueError, match="full commit SHA"):
        validate_manifest(example)


def test_declared_base_revision_is_distinguished_from_a_missing_one():
    base = {"repo": "org/model", "revision": "5" * 40}
    adapter = {"base_model_name_or_path": "org/model", "peft_type": "LORA", "task_type": "CAUSAL_LM"}
    assert check_adapter(adapter, base) is False
    assert check_adapter(dict(adapter, revision=base["revision"]), base) is True
    with pytest.raises(ValueError, match="different or unpinned"):
        check_adapter(dict(adapter, revision="9" * 40), base)
    with pytest.raises(ValueError, match="different base model"):
        check_adapter(dict(adapter, base_model_name_or_path="org/other"), base)
    with pytest.raises(ValueError, match="extra saved parameters"):
        check_adapter(dict(adapter, modules_to_save=["lm_head"]), base)


def test_adapter_must_contain_only_paired_linear_deltas():
    keys = ["model.proj.lora_A.weight", "model.proj.lora_B.weight"]
    check_adapter_keys(keys)
    with pytest.raises(ValueError, match="non-LoRA tensors"):
        check_adapter_keys(keys + ["model.embed_tokens.weight"])
    with pytest.raises(ValueError, match="paired LoRA"):
        check_adapter_keys(keys[:1])


def test_delta_metrics_report_no_overlap_and_opposite_directions():
    a = np.array([[3.0, 4.0]])
    assert delta_metrics(a, None) == {"left_norm": 5, "right_norm": 0, "difference_norm": 5, "cosine": None}
    assert delta_metrics(a, -a) == {"left_norm": 5, "right_norm": 5, "difference_norm": 10, "cosine": -1}
    assert delta_metrics(a, a)["difference_norm"] == 0
    with pytest.raises(ValueError, match="incompatible"):
        delta_metrics(a, a.T)


def test_js_bits_matches_a_known_distribution():
    a, b = np.log([0.9, 0.1]), np.log([0.1, 0.9])
    assert js_bits(a, a) == 0
    assert js_bits(a, b) == pytest.approx(0.5310044064)
    assert js_bits(a, b) == pytest.approx(js_bits(b, a))


def test_continuation_probabilities_use_the_previous_token():
    import torch

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [int(token) for token in text.split()]

        def decode(self, tokens):
            return " ".join(map(str, tokens))

    class Model:
        @contextmanager
        def disable_adapter(self):
            self.arm = "base"
            yield

        def set_adapter(self, name):
            self.arm = name

        def __call__(self, *, input_ids, use_cache):
            assert not use_cache
            logits = torch.zeros((1, input_ids.shape[1], 4))
            for index, token in enumerate(input_ids[0].tolist()):
                best = 1 if token == 0 else (3 if self.arm == "right" else 2)
                logits[0, index, best] = 4
            return SimpleNamespace(logits=logits)

    row, = score_probes(Model(), Tokenizer(), [{"name": "Example", "prefix": "0", "choices": ["1 2", "1 3"]}])
    assert [row["scores"][arm]["preferred_choice"] for arm in ("base", "left", "right")] == [0, 0, 1]
    assert row["js_bits"]["left_vs_right"] == 0
