"""Reproduce Transformers' October 2024 token-loss normalization incident.

The legacy objective is a custom loss on the pinned current Trainer, not a run
of the historical Transformers release. The stock current loss is the repair.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, set_seed

from rundelta.trainer_diagnosis import infer_cause
from rundelta.trainer_trace import capture_trainer, compare, verify_fix

SOURCE = "https://huggingface.co/blog/gradient_accumulation"
BOUNDARY, END, WIDTH, VOCAB = 2, 6, 32, 97


def data(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for length in lengths:
        tokens = torch.randint(1, VOCAB, (length,), generator=generator).tolist()
        rows.append({"input_ids": tokens + [0] * (WIDTH - length),
                     "attention_mask": [1] * length + [0] * (WIDTH - length),
                     "labels": tokens + [-100] * (WIDTH - length)})
    return rows


def causal_loss_terms(inputs, logits, group_count):
    if group_count is None:
        return None
    targets = inputs["labels"][:, 1:].reshape(-1)
    scores = logits[:, :-1].reshape(-1, logits.size(-1)).float()
    total = cross_entropy(scores, targets, ignore_index=-100, reduction="sum")
    return float(total), int((targets != -100).sum()), int(group_count)


def run(out, seed, probe_loss=False):
    out.mkdir(parents=True, exist_ok=False)
    train_rows = data(range(5, 29), seed)
    held_out = data([7, 10, 14, 18, 22, 28], seed + 1000)
    checkpoint = str(out / "reference" / f"checkpoint-{BOUNDARY}")

    def train(arm, *, resume, use_legacy_loss):
        set_seed(seed)
        model = GPT2LMHeadModel(GPT2Config(n_embd=48, n_layer=2, n_head=3, n_positions=WIDTH,
                                          vocab_size=VOCAB, pad_token_id=0, bos_token_id=0,
                                          eos_token_id=0, use_cache=False))
        # A locally constructed model does not otherwise advertise the shifted objective to Trainer.
        model.loss_type = "ForCausalLM"
        samples = []

        def old_loss(outputs, labels, num_items_in_batch=None):
            next_token = labels[:, 1:].reshape(-1)
            raw_logits = outputs.logits[:, :-1].reshape(-1, VOCAB)
            loss = cross_entropy(raw_logits, next_token, ignore_index=-100, reduction="mean")
            if num_items_in_batch is not None:
                samples.append({"microbatch_targets": int((next_token != -100).sum()),
                                "accumulation_targets": int(num_items_in_batch), "old_loss": float(loss.detach())})
            return loss

        args = TrainingArguments(
            output_dir=str(out / arm), use_cpu=True, full_determinism=True,
            seed=seed, data_seed=seed, max_steps=END, gradient_accumulation_steps=2,
            per_device_train_batch_size=1, per_device_eval_batch_size=2,
            optim="adamw_torch", learning_rate=1e-3, dataloader_pin_memory=False,
            save_strategy="no" if resume else "steps", save_steps=BOUNDARY,
            logging_strategy="no", disable_tqdm=True, report_to="none",
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_rows,
                          compute_loss_func=old_loss if use_legacy_loss else None)
        if use_legacy_loss:
            trainer.loss_is_scaled_for_ga = False  # Trainer averages the per-microbatch means.
        with capture_trainer(trainer, out / f"{arm}.json", steps=(BOUNDARY + 1, END), diagnostics=True,
                             loss_probe=causal_loss_terms if probe_loss else None) as trace:
            trainer.train(resume_from_checkpoint=checkpoint if resume else None)
            logits = trainer.predict(held_out).predictions
            trace.record_predictions(range(len(held_out)), [
                int(logits[i, sum(row["attention_mask"]) - 2].argmax()) for i, row in enumerate(held_out)
            ])
        return trace.data, samples

    reference, _ = train("reference", resume=False, use_legacy_loss=False)
    broken, samples = train("legacy-mean", resume=True, use_legacy_loss=True)
    comparison = compare(reference, broken)
    diagnosis = infer_cause(reference, broken, comparison)
    repaired, _ = train("token-normalized", resume=True, use_legacy_loss=False)
    repair = verify_fix(reference, broken, repaired, intervention="loss_normalization" if probe_loss else None)

    first_group = samples[:2]
    a, b = first_group
    counts = [a["microbatch_targets"], b["microbatch_targets"]]
    loss_legacy = (a["old_loss"] + b["old_loss"]) / 2
    loss_normalized = (a["old_loss"] * counts[0] + b["old_loss"] * counts[1]) / sum(counts)
    checks = {
        "unequal token counts in the first accumulation group": counts[0] != counts[1],
        "Trainer denominator equals the total shifted target count": all(
            sample["accumulation_targets"] == sum(counts) for sample in first_group
        ),
        "historical and token-normalized objectives differ": abs(loss_legacy - loss_normalized) > 1e-6,
        "first recorded mismatch is loss, not inputs or logits": (
            comparison["first"] == {"step": BOUNDARY + 1, "microbatch": 1, "stage": "loss"}
            and comparison["matched_before_difference"] == ["microbatch 1 batch_data", "microbatch 1 logits"]
        ),
        "loss hypothesis matches the available evidence": (
            (diagnosis["status"], diagnosis["cause"]) == (("suspected", "loss_normalization") if probe_loss
                                                           else ("unknown", None))
        ),
        "replay confirmation does not exceed the available evidence": (
            repair["diagnosis"]["status"] == ("confirmed_on_replay" if probe_loss else "unknown")
        ),
        "restoring the stock token-normalized loss restores the trace": repair["passed"],
    }
    result = {"source": SOURCE, "seed": seed, "checks": checks, "diagnosis": diagnosis, "verification": repair,
              "first_accumulation_group": {"targets": counts, "legacy_mean": loss_legacy,
                                           "token_weighted_mean_from_legacy_logits": loss_normalized}}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    return all(checks.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--probe-loss", action="store_true", help="collect target counts and unreduced loss")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    raise SystemExit(0 if run(args.out, args.seed, args.probe_loss) else 1)
