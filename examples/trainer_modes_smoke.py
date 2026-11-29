"""Exercise CUDA FP16 replay or CPU DDP rank-local Trainer capture."""
from __future__ import annotations

import argparse
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

from rundelta.trainer_trace import capture_trainer, compare, verify_fix


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, x, labels):
        logits = self.linear(x)
        return {"loss": torch.nn.functional.cross_entropy(logits.float(), labels), "logits": logits}


class OverflowTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        if model.training and self.state.global_step == 1:
            loss = loss * float("inf")
        return (loss, outputs) if return_outputs else loss


class ChangeScale(TrainerCallback):
    def __init__(self, scaler):
        self.scaler = scaler

    def on_train_begin(self, args, state, control, **kwargs):
        saved = self.scaler.state_dict()
        self.scaler.load_state_dict(dict(saved, scale=saved["scale"] * 2))


def run(out, name, *, fp16=False, checkpoint=None, change=False):
    rank = int(os.environ.get("RANK", 0))
    torch.manual_seed(23)
    rows = [{"x": [i / 40, 0.25], "labels": i % 2} for i in range(16)]
    eval_rows = rows[-4:]
    rows = rows[:-4]
    if not fp16 and change and rank == 1:
        rows = [dict(row, labels=1 - row["labels"]) for row in rows]
    trainer = (OverflowTrainer if fp16 else Trainer)(
        model=TinyClassifier(), train_dataset=rows, args=TrainingArguments(
            str(out / name), use_cpu=not fp16, fp16=fp16, ddp_backend=None if fp16 else "gloo",
            seed=23, per_device_train_batch_size=2, max_steps=3,
            optim="adamw_torch",
            save_strategy="steps" if fp16 and checkpoint is None else "no",
            save_steps=1, logging_strategy="no", report_to="none", disable_tqdm=True,
        ),
    )
    if fp16:
        scaler = trainer.accelerator.scaler
        scaler.load_state_dict(dict(scaler.state_dict(), scale=128.0))
        if change:
            trainer.add_callback(ChangeScale(scaler))
    with capture_trainer(trainer, out / f"{name}.json", steps=(2, 3) if fp16 else None) as trace:
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        if fp16:
            predictions = trainer.predict(eval_rows).predictions.argmax(axis=-1).tolist()
            trace.record_predictions(range(len(eval_rows)), predictions)
    return trace.data


def ddp_worker(rank, out, rendezvous):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2")
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60),
    )
    try:
        reference = run(out, "reference")
        changed = run(out, "changed", change=True)
        repeat = run(out, "repeat")
        assert reference["execution"]["rank"] == rank
        assert compare(reference, repeat)["first"] is None
        difference = compare(reference, changed)["first"]
        assert difference == (
            {"step": 1, "microbatch": 1, "stage": "batch_data"} if rank == 1
            else {"step": 1, "stage": "gradients"}
        ), difference
        assert (out / f"reference.rank{rank}.json").is_file()
        print(f"CPU DDP rank {rank}: repeat matched; first difference was {difference['stage']}.", flush=True)
    finally:
        torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fp16", "ddp"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "fp16":
        reference = run(args.out, "reference", fp16=True)
        checkpoint = args.out / "reference/checkpoint-1"
        changed = run(args.out, "changed", fp16=True, checkpoint=checkpoint, change=True)
        repaired = run(args.out, "repaired", fp16=True, checkpoint=checkpoint)
        result = verify_fix(reference, changed, repaired)
        assert result["passed"], result["checks"]
        assert result["changed"]["first"]["stage"] == "initial_scaler"
        assert [step["optimizer_step_skipped"] for step in reference["steps"]] == [True, False]
        assert reference["steps"][0]["learning_rate"] == reference["steps"][1]["learning_rate"]
        print("CUDA FP16: scaler mismatch detected, overflow skipped, checkpoint replay verified.", flush=True)
    else:
        with TemporaryDirectory() as tmp:
            rendezvous = (Path(tmp) / "rendezvous").resolve().as_uri()
            torch.multiprocessing.spawn(ddp_worker, args=(args.out, rendezvous), nprocs=2)


if __name__ == "__main__":
    main()
