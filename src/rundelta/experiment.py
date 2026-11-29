"""Reproduce the locked CPU experiment and write the evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .digits import HOLDOUT_FRACTION, SPLIT_SEED, load_split
from .runner import run_once, summarize

BASE = dict(
    lib="torch", seed=0, threads=2, dtype="float32", epochs=8,
    shuffle="torch", deterministic=False, hidden=128, batch=64,
)


def repeats(n, **changes):
    return [(dict(BASE, **changes), {}) for _ in range(n)]


def thread_cases():
    for hidden in (128, 1024):
        for batch in (64, 512):
            yield (
                f"Threads 1 vs 2, width {hidden}, batch {batch}",
                repeats(3, threads=1, hidden=hidden, batch=batch)
                + repeats(3, threads=2, hidden=hidden, batch=batch),
            )


def cases():
    yield "Fixed settings", repeats(5)
    yield from thread_cases()
    yield "Fixed settings, width 1024, batch 512", repeats(4, hidden=1024, batch=512)
    yield "OMP 1 vs 2, Torch threads fixed at 2", [
        (BASE, {"OMP_NUM_THREADS": str(omp)}) for omp in (1, 2) for _ in range(3)
    ]
    yield "FP32 vs FP64, same initial numeric weights", repeats(1) + repeats(1, dtype="float64")
    yield "Deterministic algorithms on vs off", repeats(3, deterministic=True) + repeats(3)
    yield "Seeded NumPy shuffle", repeats(3, shuffle="numpy_seeded")
    yield "Unseeded NumPy shuffle", repeats(6, shuffle="numpy_unseeded")
    yield "Different seeds (0 through 9)", [item for seed in range(10) for item in repeats(1, seed=seed)]
    yield from sklearn_cases()


def sklearn_cases():
    sk = dict(lib="sklearn", seed=0)
    yield "Random forest workers 1, 2, -1, 1", [
        (dict(sk, model="rf", n_jobs=jobs), {}) for jobs in (1, 2, -1, 1)
    ]
    yield "HistGradientBoosting OMP 1 vs 2", [
        (dict(sk, model="hgb"), {"OMP_NUM_THREADS": str(omp)})
        for omp in (1, 2) for _ in range(3)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--sklearn-only", action="store_true", help="run the two fitted-state controls")
    args = parser.parse_args()
    out = args.out
    _, _, train, held_out = load_split()
    split = (
        f"Digits dataset, stratified {1 - HOLDOUT_FRACTION:.0%}/{HOLDOUT_FRACTION:.0%} split "
        f"(seed {SPLIT_SEED}), {len(train):,} training examples and {len(held_out):,} held out."
    )
    report = [
        "# RunDelta CPU baseline",
        "",
        f"{split} "
        "All MLP runs use two hidden layers, eight epochs, and Adam. "
        "In each thread comparison only the Torch thread count changes. "
        "The width and batch grid tests where the effect appears without identifying a specific kernel.",
        "",
        "Hash counts are distinct model / optimizer / RNG fingerprints, or fitted state / probabilities "
        "for scikit-learn. Delta and label changes are the largest observed against "
        "the first run in that row. Accuracy is a range across runs.",
        "",
        "| Experiment | Runs | Distinct hashes | Max absolute delta | Changed labels | Accuracy |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    if args.sklearn_only:
        report[0] = "# Fitted scikit-learn state"
        report[2] = (f"{split} The fitted-state fingerprint "
                     "covers the numeric estimators used here, not arbitrary scikit-learn objects or pickle files. "
                     "Delta compares probabilities, not tree fields.")
    results = {}
    for label, arms in (sklearn_cases() if args.sklearn_only else cases()):
        print(label, flush=True)
        runs = [run_once(cfg, env) for cfg, env in arms]
        summary = summarize(runs)
        results[label] = {
            "summary": summary,
            "runs": [{k: v for k, v in run.items() if k not in ("state", "predictions")} for run in runs],
        }
        hashes = " / ".join(str(n) for n in summary["distinct_hashes"].values())
        report.append(
            f"| {label} | {summary['n']} | {hashes} | {summary['max_abs_diff_vs_first']:.2e} | "
            f"{summary['max_prediction_changes_vs_first']} | {summary['acc_min']:.3f}-{summary['acc_max']:.3f} |"
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
