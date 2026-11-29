from contextlib import nullcontext

import pytest

from rundelta.resume import digest
from rundelta.trainer_trace import capture_trainer, compare


def capture_tiny(tmp_path, *, window=None, callback=False, bf16=False, interrupt=False, steps=1):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2, dtype=torch.bfloat16 if bf16 else torch.float32)

        def forward(self, x, labels):
            logits = self.linear(x.to(self.linear.weight.dtype))
            return {"loss": torch.nn.functional.cross_entropy(logits.float(), labels), "logits": logits}

    class LateChange(TrainerCallback):
        def on_train_end(self, args, state, control, model, **kwargs):
            if interrupt:
                raise RuntimeError("callback interrupted training")
            with torch.no_grad():
                model.linear.bias.add_(1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        trainer = Trainer(model=Tiny(), train_dataset=[{"x": [0.2, 0.3], "labels": 1}], args=TrainingArguments(
            str(tmp_path / "model"), use_cpu=True, seed=23, max_steps=steps, save_strategy="no",
            logging_strategy="no", report_to="none", disable_tqdm=True,
        ))
        path = tmp_path / "trace.json"
        train, compute_loss = trainer.train, trainer.compute_loss
        context = pytest.raises(RuntimeError, match="callback interrupted training") if interrupt else nullcontext()
        with context:
            with capture_trainer(trainer, path, steps=window) as trace:
                if callback:
                    trainer.add_callback(LateChange())
                trainer.train()
                trace.record_predictions([1], [1])
        assert trainer.train == train
        assert trainer.compute_loss == compute_loss
        if interrupt:
            assert not path.exists()
            return None
        return trace.data, digest(trainer.model.state_dict())


@pytest.mark.parametrize("window", [None, (1, 1)])
def test_trainer_capture_observes_late_training_end_callbacks(tmp_path, window):
    reference, ref_model = capture_tiny(tmp_path / "reference", window=window)
    changed, changed_model = capture_tiny(tmp_path / "changed", window=window, callback=True)
    assert ref_model != changed_model
    assert changed["training_final"]["model"] == changed_model
    assert compare(reference, changed)["training_final_matches"]["model"] is False
    if window:
        assert changed["final"]["model"] == reference["final"]["model"]


def test_failed_training_does_not_write_a_trace(tmp_path):
    capture_tiny(tmp_path, callback=True, interrupt=True)


def test_early_window_does_not_claim_to_capture_training_end(tmp_path):
    trace, actual = capture_tiny(tmp_path, window=(1, 1), callback=True, steps=2)
    assert trace["training_end_step"] == 2
    assert "training_final" not in trace
    assert trace["final"]["model"] != actual
    assert trace["predictions"]


def test_trainer_capture_accepts_bfloat16_parameters_without_mixed_precision(tmp_path):
    reference, model = capture_tiny(tmp_path / "reference", bf16=True)
    repeat, _ = capture_tiny(tmp_path / "repeat", bf16=True)
    assert reference["training_final"]["model"] == model
    assert compare(reference, repeat)["first"] is None
