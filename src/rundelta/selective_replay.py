"""Try selective CPU reference calls in paired CPU/CUDA digits training runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .operation_replay import compare_runs, record

SEEDS = (17, 31, 73)
TREATMENTS = ("cpu-native", "cpu-all", "cuda-native", "cuda-off-target", "cuda-first", "cuda-all")


def evaluate(out, seeds):
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="0",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    trials = []
    for seed in seeds:
        folder = out / str(seed)
        folder.mkdir()

        def train(arm, layers=()):
            print(f"Seed {seed}: {arm} {', '.join(layers)}", flush=True)
            subprocess.run([
                sys.executable, "-m", "rundelta.selective_replay", "--out", str(folder),
                "--seed", str(seed), "--worker", arm, *(arg for layer in layers for arg in ("--layer", layer)),
            ], env=env, check=True)
            return json.loads((folder / f"{arm}.json").read_text(encoding="utf-8"))

        cpu, gpu = train("cpu-native"), train("cuda-native")
        baseline = compare_runs(cpu, gpu)
        first = baseline["operator"]
        layers = tuple(row["name"] for row in cpu["operators"] if row["operator"] == "Linear")
        if len(layers) < 2 or not first or first["name"] not in layers or not first["same_operands"]:
            raise ValueError(f"No isolated Linear mismatch for seed {seed}: {first}")
        selected = first["name"]
        other = next(name for name in reversed(layers) if name != selected)

        def measure(arm, value, shared=()):
            compared = compare_runs(cpu, value)
            earliest_op = compared["operator"]
            names = [row["name"] for row in cpu["operators"]]
            prefix = names.index(earliest_op["name"]) if earliest_op else len(names)
            return {"arm": arm, "shared_layers": list(shared), "matching_first_forward_calls": prefix, **compared}

        control = measure("cpu-all", train("cpu-all", layers), layers)
        if (control["training"] or control["operator"] or control["labels_changed"]
                or not control["final_optimizer_matches"] or not control["final_model_matches"]):
            raise ValueError("Replacing the CPU calls changed the CPU reference")
        rows = [measure("cuda-native", gpu)]
        for arm, shared in (("cuda-off-target", (other,)), ("cuda-first", (selected,)), ("cuda-all", layers)):
            rows.append(measure(arm, train(arm, shared), shared))
        trials.append({"seed": seed, "gpu": gpu["device"]["name"], "steps": len(cpu["steps"]),
                       "first_forward_calls": len(cpu["operators"]), "cpu_control": control, "cuda": rows})

    (out / "summary.json").write_text(json.dumps(trials, indent=2) + "\n", encoding="utf-8")
    for trial in trials:
        for row in trial["cuda"]:
            print(trial["seed"], row["arm"], row["matching_first_forward_calls"], row["training"],
                  row["final_model_matches"], row["labels_changed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--worker", choices=TREATMENTS, help=argparse.SUPPRESS)
    parser.add_argument("--layer", action="append", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        record(args.worker, args.out, args.layer, seed=args.seed[0])
    else:
        evaluate(args.out, args.seed or SEEDS)


if __name__ == "__main__":
    main()
